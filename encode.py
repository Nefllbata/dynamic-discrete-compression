"""Encode local images into standalone CA-CFRVQ discrete NPZ packets."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
from typing import Any

from PIL import Image
import torch

from compression.bitrate import packet_bitrate
from compression.format import model_hash_for_adaptive, save_packet
from compression.provenance import TokenRecord, file_sha256, packet_semantic_hash, token_set_manifest_hash
from datasets.transforms import build_eval_transform
from models.adaptive_cfrvq import AdaptiveCFRVQ
from inference.canonical import canonical_encode_batch
from inference.profile import canonical_profile, profile_from_config, validate_inference_config
from train import build_model
from utils.checkpoint import load_checkpoint, validate_checkpoint_compatibility
from utils.checkpoint_contract import validate_checkpoint_contract
from utils.config import load_config
from utils.logging import configure_console_logger


_IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
)
_SUMMARY_FIELDS = (
    "id",
    "source_path",
    "token_file",
    "selected_groups",
    "token_count",
    "token_bits",
    "mask_bits",
    "core_bits",
    "core_bpp",
    "serialized_bytes",
    "packet_semantic_hash",
    "input_tensor_hash",
    "inference_profile",
    "threshold_file_hash",
    "git_commit",
    "canonical",
)


@dataclass(frozen=True)
class EncodeResult:
    """Artifacts produced by :func:`encode_input`."""

    output_dir: Path
    summary_path: Path
    image_count: int


def encode_input(
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
    *,
    input_path: str | Path,
    output_dir: str | Path,
    threshold: float = 0.5,
    device: torch.device | str | None = None,
    batch_size: int | None = None,
    inference_profile: str | None = None,
    official: bool = False,
    threshold_file: str | Path | None = None,
    logger: logging.Logger | None = None,
) -> EncodeResult:
    """Encode one image or a directory of images into one NPZ packet each.

    The deterministic validation transform is shared with the existing data
    pipeline.  Output folders must be new or empty so existing token artifacts
    are never silently overwritten.
    """
    validate_inference_config(config)
    runtime_device = _resolve_device(device)
    configured_profile = profile_from_config(config)
    profile_name = configured_profile.name if inference_profile is None else inference_profile
    if profile_name not in {"canonical", "fast"}:
        raise ValueError("inference_profile must be 'canonical' or 'fast'")
    if official and profile_name != "canonical":
        raise ValueError("--official encoding requires --inference-profile canonical")
    model = _load_adaptive_model(
        config,
        checkpoint_path,
        runtime_device,
        require_current_contract=official,
    )
    if threshold_file is not None:
        from evaluate import _load_threshold_file, _validate_threshold_payload

        payload = _load_threshold_file(threshold_file)
        threshold = _validate_threshold_payload(
            payload,
            expected_model_hash=model_hash_for_adaptive(model),
            expected_checkpoint_sha256=file_sha256(checkpoint_path),
            expected_manifest_bundle_hash=None,
            allow_legacy=bool(
                isinstance(config.get("inference"), Mapping)
                and config["inference"].get("allow_legacy_threshold_file", False)
            ),
        )
        if payload.get("schema_version") != 2:
            active_logger = logger or configure_console_logger("dynamic_discrete_compression.encode")
            active_logger.warning("LEGACY threshold file accepted: resulting packets are non-official")
            if official:
                raise ValueError("official encoding cannot use a legacy threshold file")
    source_images = _collect_images(input_path)
    destination = _prepare_empty_directory(output_dir, "encode output_dir")
    if profile_name == "fast" and not any(marker in destination.name.lower() for marker in ("fast", "noncanonical")):
        raise ValueError("fast encoding output_dir must include 'fast' or 'noncanonical'")
    summary_path = destination / "encode_summary.csv"
    image_size = _image_size(config)
    inference_batch_size = _inference_batch_size(config, batch_size)
    transform = build_eval_transform(image_size)
    active_logger = logger or configure_console_logger("dynamic_discrete_compression.encode")
    filenames: set[str] = set()
    token_records: list[TokenRecord] = []
    threshold_hash = "" if threshold_file is None else file_sha256(threshold_file)
    git_commit = _git_commit() or ""

    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        for start in range(0, len(source_images), inference_batch_size):
            sources = source_images[start : start + inference_batch_size]
            images = torch.stack([_load_image_tensor(source, transform) for source in sources]).to(runtime_device)
            source_ids = [_stable_id(source) for source in sources]
            if profile_name == "canonical":
                packets = canonical_encode_batch(model, images, threshold=threshold, sample_ids=source_ids)
            else:
                active_logger.warning("FAST/NONCANONICAL encoding selected; artifacts are not official")
                packets = model.encode_to_tokens(images, threshold=threshold)
            if len(packets) != len(sources):  # Defensive against a malformed codec implementation.
                raise RuntimeError(
                    "encode_to_tokens returned a packet count that does not match the input batch "
                    f"({len(packets)} packets for {len(sources)} images)"
                )
            for source, image_id, packet, image in zip(sources, source_ids, packets, images, strict=True):
                token_name = _unique_name(image_id, ".npz", filenames)
                token_path = save_packet(destination / token_name, packet)
                rate = packet_bitrate(packet)
                token_records.append(TokenRecord(image_id, packet))
                writer.writerow(
                    {
                        "id": image_id,
                        "source_path": str(source),
                        "token_file": str(token_path),
                        "selected_groups": rate.selected_groups,
                        "token_count": rate.token_count,
                        "token_bits": rate.token_bits,
                        "mask_bits": rate.mask_bits,
                        "core_bits": rate.core_bits,
                        "core_bpp": repr(rate.bpp),
                        "serialized_bytes": token_path.stat().st_size,
                        "packet_semantic_hash": packet_semantic_hash(packet),
                        "input_tensor_hash": _input_tensor_hash(image),
                        "inference_profile": profile_name,
                        "threshold_file_hash": threshold_hash,
                        "git_commit": git_commit,
                        "canonical": str(profile_name == "canonical").lower(),
                    }
                )
    if not token_records:  # pragma: no cover - input collection is nonempty
        raise RuntimeError("encoding produced no token packets")
    # ``_load_adaptive_model`` rejects a missing checkpoint in the production
    # CLI.  Keeping the direct library entry point usable with an injected
    # model (for example, a focused codec test) must not turn that provenance
    # placeholder into an accidental file read.
    checkpoint_file = Path(checkpoint_path)
    checkpoint_sha256 = (
        file_sha256(checkpoint_file) if checkpoint_file.is_file() else "unavailable_for_injected_model"
    )
    _write_encode_manifest(
        destination / "encode_manifest.json",
        model_hash=token_records[0].packet.model_hash,
        checkpoint_sha256=checkpoint_sha256,
        threshold_file_hash=threshold_hash or None,
        inference_profile=profile_name,
        canonical=profile_name == "canonical",
        token_records=token_records,
    )
    active_logger.info(
        "Encoded %d image(s) to %s; summary: %s",
        len(source_images),
        destination,
        summary_path,
    )
    return EncodeResult(destination, summary_path, len(source_images))


def _input_tensor_hash(image: torch.Tensor) -> str:
    """Hash the deterministic float32 transform result, not its source pathname."""
    value = image.detach().to(device="cpu", dtype=torch.float32).contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _git_commit() -> str | None:
    """Read source revision only; a missing repository remains representable."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_dirty() -> bool:
    """Report source modifications without leaking local file system paths."""
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        return True


def _write_encode_manifest(
    path: Path,
    *,
    model_hash: str,
    checkpoint_sha256: str,
    threshold_file_hash: str | None,
    inference_profile: str,
    canonical: bool,
    token_records: Sequence[TokenRecord],
) -> None:
    """Write packet-set provenance without embedding continuous model features."""
    payload = {
        "schema_version": 1,
        "model_hash": model_hash,
        "checkpoint_sha256": checkpoint_sha256,
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "manifest_hash": None,
        "threshold_file_hash": threshold_file_hash,
        "inference_profile": (
            canonical_profile().__dict__ if canonical else {"name": "fast", "canonical_microbatch_size": None}
        ),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "token_set_manifest_hash": token_set_manifest_hash(token_records),
        "sample_count": len(token_records),
        "canonical": canonical,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_adaptive_model(
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
    device: torch.device,
    *,
    require_current_contract: bool = False,
) -> AdaptiveCFRVQ:
    """Restore only compatible adaptive model weights for codec inference."""
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    checkpoint_config = checkpoint["config"]
    if not isinstance(checkpoint_config, Mapping):  # Defensive after checkpoint validation.
        raise ValueError("checkpoint config must be a mapping")
    validate_checkpoint_compatibility(checkpoint_config, config)
    if require_current_contract:
        validate_checkpoint_contract(
            checkpoint,
            expected_config=config,
            require_current_schema=True,
        )
    model = build_model(config)
    if not isinstance(model, AdaptiveCFRVQ):
        raise ValueError("encode.py requires model.name='adaptive_cfrvq'")
    model = model.to(device)
    model_state = checkpoint["model"]
    if not isinstance(model_state, Mapping):  # Defensive after checkpoint validation.
        raise ValueError("checkpoint model state must be a mapping")
    try:
        model.load_state_dict(model_state, strict=True)
    except Exception as error:
        raise ValueError(
            "checkpoint model state is incompatible with the configured adaptive model: "
            f"{error}"
        ) from error
    model.eval()
    return model


def _collect_images(input_path: str | Path) -> list[Path]:
    """Return sorted supported image files from one image path or directory."""
    if not isinstance(input_path, (str, Path)) or (isinstance(input_path, str) and not input_path):
        raise ValueError("input must be a non-empty image path or directory")
    source = Path(input_path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"input path does not exist: '{source}'")
    if source.is_file():
        if source.suffix.lower() not in _IMAGE_EXTENSIONS:
            raise ValueError(f"input file is not a supported image: '{source}'")
        return [source]
    if not source.is_dir():
        raise ValueError(f"input must be an image file or directory, got '{source}'")
    images = sorted(
        (path.resolve() for path in source.rglob("*") if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS),
        key=lambda path: str(path),
    )
    if not images:
        raise ValueError(f"input directory contains no supported images: '{source}'")
    return images


def _load_image_tensor(path: Path, transform: Any) -> torch.Tensor:
    """Open one source image as RGB and apply the shared deterministic transform."""
    try:
        with Image.open(path) as image:
            return transform(image.convert("RGB"))
    except (OSError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"could not load input image '{path}': {error}") from error


def _stable_id(path: Path) -> str:
    """Derive a stable image identifier from the normalized source path."""
    return hashlib.sha256(str(path).encode("utf-8")).hexdigest()


def _unique_name(image_id: str, suffix: str, used_names: set[str]) -> str:
    """Reserve a deterministic name and append a numeric suffix only on collision."""
    candidate = f"{image_id}{suffix}"
    counter = 1
    while candidate in used_names:
        candidate = f"{image_id}__{counter}{suffix}"
        counter += 1
    used_names.add(candidate)
    return candidate


def _image_size(config: Mapping[str, Any]) -> int:
    """Read the strict 128px adaptive codec geometry from data configuration."""
    data = config.get("data") if isinstance(config, Mapping) else None
    if not isinstance(data, Mapping) or type(data.get("image_size")) is not int:
        raise ValueError("Configuration field 'data.image_size' must be an integer")
    image_size = data["image_size"]
    if image_size != 128:
        raise ValueError("adaptive token codec requires data.image_size=128")
    return image_size


def _inference_batch_size(config: Mapping[str, Any], requested: int | None) -> int:
    """Use an explicit codec batch size or the configured evaluation batch size."""
    if requested is None:
        data = config.get("data") if isinstance(config, Mapping) else None
        requested = data.get("batch_size") if isinstance(data, Mapping) else None
    if type(requested) is not int or requested <= 0:
        raise ValueError("codec inference batch_size must be a positive integer")
    return requested


def _prepare_empty_directory(path: str | Path, name: str) -> Path:
    """Create a new/empty output directory without deleting existing files."""
    if not isinstance(path, (str, Path)) or (isinstance(path, str) and not path):
        raise ValueError(f"{name} must be a non-empty str or pathlib.Path")
    destination = Path(path).expanduser().resolve()
    if destination.exists():
        if not destination.is_dir():
            raise ValueError(f"{name} must be a directory, got file '{destination}'")
        if any(destination.iterdir()):
            raise FileExistsError(
                f"{name} already exists and is not empty: '{destination}'. Refusing to overwrite it."
            )
    else:
        destination.mkdir(parents=True, exist_ok=False)
    return destination


def _resolve_device(device: torch.device | str | None) -> torch.device:
    """Select CUDA when available unless a valid explicit device is supplied."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        resolved = torch.device(device)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"device must be a valid torch device, got {device!r}") from error
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA encoding was requested but CUDA is not available")
    return resolved


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the standalone token-encoding command line."""
    parser = argparse.ArgumentParser(description="Encode images into CA-CFRVQ NPZ token packets.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration")
    parser.add_argument("--checkpoint", required=True, help="Compatible model checkpoint")
    parser.add_argument("--input", required=True, help="One image or a directory of images")
    parser.add_argument("--output", required=True, help="New or empty token output directory")
    parser.add_argument("--threshold", type=float, default=None, help="Hard gate threshold in [0, 1]")
    parser.add_argument("--threshold-file", help="Optional canonical validation threshold provenance JSON")
    parser.add_argument("--inference-profile", choices=("canonical", "fast"), help="Canonical is official; fast is exploratory")
    parser.add_argument("--official", action="store_true", help="Require canonical official token generation")
    parser.add_argument("--device", help="Optional torch device such as cpu or cuda")
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Optional codec inference batch size; defaults to data.batch_size for evaluator parity",
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run token encoding and log its artifact summary."""
    args = _parse_args(argv)
    logger = configure_console_logger("dynamic_discrete_compression.encode")
    config = load_config(args.config, overrides=args.overrides)
    encode_input(
        config,
        args.checkpoint,
        input_path=args.input,
        output_dir=args.output,
        threshold=0.5 if args.threshold is None else args.threshold,
        device=args.device,
        batch_size=args.batch_size,
        inference_profile=args.inference_profile,
        official=args.official,
        threshold_file=args.threshold_file,
        logger=logger,
    )
    return 0


__all__ = ["EncodeResult", "encode_input"]


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
