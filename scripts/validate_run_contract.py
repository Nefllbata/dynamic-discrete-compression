"""Validate frozen experiment interfaces without starting training or evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.checkpoint import load_checkpoint, validate_checkpoint_compatibility
from utils.checkpoint_contract import validate_checkpoint_contract
from utils.config import load_config


_MODES = frozenset({"train", "calibrate", "official-eval", "encode", "decode"})


def validate_run_contract(
    config: Mapping[str, Any],
    *,
    mode: str,
    checkpoint_path: str | Path | None = None,
) -> None:
    """Reject an unsafe frozen-pipeline operation before it writes artifacts."""
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {', '.join(sorted(_MODES))}")
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    model = _mapping(config, "model")
    inference = _mapping(config, "inference")
    model_name = model.get("name")
    if not isinstance(model_name, str):
        raise ValueError("config.model.name must be a string")
    adaptive = model_name == "adaptive_cfrvq"
    if adaptive:
        _validate_selected_fine_codebook(config)
    if mode in {"calibrate", "official-eval", "encode", "decode"}:
        # Compare individual fields to keep diagnostics readable while not
        # accepting a noncanonical near-match.
        if inference.get("profile") != "canonical":
            raise ValueError(f"{mode} requires inference.profile=canonical")
        if inference.get("canonical_microbatch_size") != 1:
            raise ValueError(f"{mode} requires canonical_microbatch_size=1")
        if inference.get("allow_legacy_threshold_file") is not False:
            raise ValueError(f"{mode} forbids legacy threshold files")
        if inference.get("official_metrics_from_packets") is not True:
            raise ValueError(f"{mode} requires TokenPacket-decoded official metrics")
        if inference.get("require_float32_model") is not True:
            raise ValueError(f"{mode} requires a float32 model")
    if mode == "train":
        return
    if checkpoint_path is None:
        raise ValueError(f"{mode} requires --checkpoint for provenance validation")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, Mapping):
        raise ValueError("checkpoint config must be a mapping")
    validate_checkpoint_compatibility(checkpoint_config, config)
    validate_checkpoint_contract(
        checkpoint,
        expected_config=config,
        require_current_schema=True,
    )


def _validate_selected_fine_codebook(config: Mapping[str, Any]) -> None:
    quantizer = _mapping(config, "quantizer")
    fine = _mapping(quantizer, "fine")
    initialization = _mapping(fine, "initialization")
    recycling = _mapping(fine, "recycling")
    expected = {
        "mode": "kmeans",
        "sample_count": 32768,
        "max_images": 512,
        "kmeans_iterations": 10,
        "kmeans_chunk_size": 4096,
        "seed": 42,
        "deterministic": True,
    }
    for key, value in expected.items():
        if initialization.get(key) != value:
            raise ValueError(
                "formal adaptive config must use selected K-means-only fine initialization "
                f"at quantizer.fine.initialization.{key}={value!r}"
            )
    if recycling.get("enabled") is not False:
        raise ValueError("formal adaptive config requires quantizer.fine.recycling.enabled=false")


def _mapping(mapping: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = mapping.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"config.{name} must be a mapping")
    return value


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", required=True, choices=sorted(_MODES))
    parser.add_argument("--checkpoint")
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        config = load_config(args.config, overrides=args.overrides)
        validate_run_contract(config, mode=args.mode, checkpoint_path=args.checkpoint)
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"run contract rejected: {error}", file=sys.stderr)
        return 2
    print(f"run contract valid: mode={args.mode}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by subprocess tests
    raise SystemExit(main())
