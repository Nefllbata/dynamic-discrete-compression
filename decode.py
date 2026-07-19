"""Decode standalone CA-CFRVQ NPZ packets without accessing source images."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, replace
import logging
from pathlib import Path
from typing import Any

import torch
from torchvision.utils import save_image

from compression.bitrate import packet_bitrate, serialized_bits
from compression.format import TokenFormatError, load_packet, model_hash_for_adaptive
from encode import _load_adaptive_model, _prepare_empty_directory, _resolve_device, _unique_name
from models.adaptive_cfrvq import AdaptiveCFRVQ
from utils.config import load_config
from utils.logging import configure_console_logger


_SUMMARY_FIELDS = (
    "id",
    "token_file",
    "output_image",
    "selected_groups",
    "token_count",
    "token_bits",
    "mask_bits",
    "core_bits",
    "core_bpp",
    "serialized_bytes",
)


@dataclass(frozen=True)
class DecodeResult:
    """Artifacts produced by :func:`decode_input`."""

    output_dir: Path
    summary_path: Path
    reconstruction_dir: Path
    image_count: int


def decode_input(
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
    *,
    tokens: str | Path,
    output_dir: str | Path,
    allow_model_hash_mismatch: bool = False,
    device: torch.device | str | None = None,
    logger: logging.Logger | None = None,
) -> DecodeResult:
    """Decode one NPZ packet or a directory of packets into PNG reconstructions.

    No source-image path is requested or opened.  A packet hash mismatch is
    rejected by default; the explicit opt-out logs a warning and is intended
    only for deliberate compatibility investigations.
    """
    runtime_device = _resolve_device(device)
    model = _load_adaptive_model(config, checkpoint_path, runtime_device)
    token_paths = _collect_token_files(tokens)
    destination = _prepare_empty_directory(output_dir, "decode output_dir")
    reconstruction_dir = destination / "reconstructions"
    reconstruction_dir.mkdir(parents=False, exist_ok=False)
    summary_path = destination / "decode_summary.csv"
    active_logger = logger or configure_console_logger("dynamic_discrete_compression.decode")
    expected_hash = model_hash_for_adaptive(model)
    filenames: set[str] = set()

    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_SUMMARY_FIELDS)
        writer.writeheader()
        for token_path in token_paths:
            packet = load_packet(token_path)
            if packet.model_hash != expected_hash:
                if not allow_model_hash_mismatch:
                    raise TokenFormatError(
                        "packet model_hash does not match the loaded model: "
                        f"'{token_path}'. Pass --allow-model-hash-mismatch only for a "
                        "deliberate compatibility investigation."
                    )
                active_logger.warning(
                    "ALLOWING MODEL HASH MISMATCH for token file %s; reconstructed pixels "
                    "may not correspond to the encoder model.",
                    token_path,
                )
                packet = replace(packet, model_hash=expected_hash)
            reconstruction = model.decode_tokens([packet])[0]
            image_id = token_path.stem
            output_name = _unique_name(image_id, ".png", filenames)
            output_path = reconstruction_dir / output_name
            try:
                save_image(reconstruction.detach().to(device="cpu", dtype=torch.float32), output_path)
            except (OSError, RuntimeError, ValueError) as error:
                raise RuntimeError(f"could not save decoded image '{output_path}': {error}") from error
            rate = packet_bitrate(packet)
            writer.writerow(
                {
                    "id": image_id,
                    "token_file": str(token_path),
                    "output_image": str(output_path),
                    "selected_groups": rate.selected_groups,
                    "token_count": rate.token_count,
                    "token_bits": rate.token_bits,
                    "mask_bits": rate.mask_bits,
                    "core_bits": rate.core_bits,
                    "core_bpp": repr(rate.bpp),
                    "serialized_bytes": serialized_bits(token_path) // 8,
                }
            )
    active_logger.info(
        "Decoded %d packet(s) to %s; summary: %s",
        len(token_paths),
        reconstruction_dir,
        summary_path,
    )
    return DecodeResult(destination, summary_path, reconstruction_dir, len(token_paths))


def _collect_token_files(tokens: str | Path) -> list[Path]:
    """Return sorted NPZ packet files from one path or recursively from a directory."""
    if not isinstance(tokens, (str, Path)) or (isinstance(tokens, str) and not tokens):
        raise ValueError("tokens must be a non-empty NPZ path or directory")
    source = Path(tokens).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"token path does not exist: '{source}'")
    if source.is_file():
        if source.suffix.lower() != ".npz":
            raise ValueError(f"token file must end in '.npz': '{source}'")
        return [source]
    if not source.is_dir():
        raise ValueError(f"tokens must be an NPZ file or directory, got '{source}'")
    files = sorted(
        (path.resolve() for path in source.rglob("*.npz") if path.is_file()),
        key=lambda path: str(path),
    )
    if not files:
        raise ValueError(f"token directory contains no .npz files: '{source}'")
    return files


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the standalone independent-decode command line."""
    parser = argparse.ArgumentParser(description="Decode CA-CFRVQ NPZ token packets into PNG files.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration")
    parser.add_argument("--checkpoint", required=True, help="Compatible model checkpoint")
    parser.add_argument("--tokens", required=True, help="One .npz packet or a directory of packets")
    parser.add_argument("--output", required=True, help="New or empty decode output directory")
    parser.add_argument("--device", help="Optional torch device such as cpu or cuda")
    parser.add_argument(
        "--allow-model-hash-mismatch",
        action="store_true",
        help="Decode foreign packet hashes after an explicit warning",
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run independent token decoding and log artifact locations."""
    args = _parse_args(argv)
    logger = configure_console_logger("dynamic_discrete_compression.decode")
    config = load_config(args.config, overrides=args.overrides)
    decode_input(
        config,
        args.checkpoint,
        tokens=args.tokens,
        output_dir=args.output,
        allow_model_hash_mismatch=args.allow_model_hash_mismatch,
        device=args.device,
        logger=logger,
    )
    return 0


__all__ = ["DecodeResult", "decode_input"]


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
