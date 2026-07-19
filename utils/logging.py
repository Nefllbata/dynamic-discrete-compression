"""Structured training logs and reconstruction artifact helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import logging
import math
from numbers import Real
import os
from pathlib import Path
from typing import Any

import torch


class JsonlLogger:
    """Durably append JSON-compatible records to one JSONL file.

    The logger is deliberately small and file-backed so JSONL remains available
    even when TensorBoard is not installed or desired.
    """

    def __init__(self, path: str | Path) -> None:
        """Create a logger without deleting an existing log file or directory."""
        if not isinstance(path, (str, Path)):
            raise ValueError("JSONL log path must be a str or pathlib.Path")
        if isinstance(path, str) and not path:
            raise ValueError("JSONL log path must not be empty")
        self.path = Path(path)
        if self.path.name in {"", "."}:
            raise ValueError("JSONL log path must name a file")
        if self.path.exists() and self.path.is_dir():
            raise ValueError(f"JSONL log path must be a file, got directory '{self.path}'")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: Mapping[str, Any]) -> None:
        """Append one durable JSON object line.

        Tensors, paths, and nonfinite floating-point values are converted to
        JSON-safe representations. ``NaN`` and infinities remain explicit strings
        rather than being replaced by fabricated numeric metrics.
        """
        if not isinstance(record, Mapping):
            raise ValueError("JSONL record must be a mapping")
        json_record = _json_safe(record)
        if not isinstance(json_record, dict):  # pragma: no cover - mapping guarantee
            raise ValueError("JSONL record must serialize to a JSON object")
        serialized = json.dumps(
            json_record,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as error:
            raise OSError(f"Could not append JSONL log '{self.path}': {error}") from error


def configure_console_logger(name: str = "dynamic_discrete_compression") -> logging.Logger:
    """Return an INFO console logger without adding duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not any(
        getattr(handler, "_dynamic_discrete_compression_console", False)
        for handler in logger.handlers
    ):
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        handler._dynamic_discrete_compression_console = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    return logger


def save_reconstruction_grid(
    path: str | Path,
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    max_images: int,
) -> Path:
    """Save up to ``max_images`` original/reconstruction pairs as a PNG grid.

    Each grid row contains one original followed by its reconstruction. Inputs are
    checked rather than clamped so callers cannot silently persist invalid image
    data as a seemingly valid artifact.
    """
    output_path = _validate_output_path(path)
    _validate_image_batch(originals, "originals")
    _validate_image_batch(reconstructions, "reconstructions")
    if originals.shape != reconstructions.shape:
        raise ValueError(
            "originals and reconstructions must have matching shapes; "
            f"got {tuple(originals.shape)} and {tuple(reconstructions.shape)}"
        )
    if isinstance(max_images, bool) or not isinstance(max_images, int) or max_images <= 0:
        raise ValueError("max_images must be a positive integer")

    count = min(max_images, originals.shape[0])
    original_images = originals[:count].detach().to(device="cpu", dtype=torch.float32)
    reconstructed_images = (
        reconstructions[:count].detach().to(device="cpu", dtype=torch.float32)
    )
    pairs = torch.stack((original_images, reconstructed_images), dim=1).flatten(0, 1)

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise OSError(
            f"Could not create reconstruction directory '{output_path.parent}': {error}"
        ) from error
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"Reconstruction path must be a file, got directory '{output_path}'")

    from torchvision.utils import save_image

    try:
        save_image(pairs, output_path, nrow=2, padding=2)
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            f"Could not save reconstruction grid '{output_path}': {error}"
        ) from error
    return output_path


def _json_safe(value: Any) -> Any:
    """Recursively convert common training values to strict JSON-compatible data."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        if tensor.numel() == 1:
            return _json_safe(tensor.item())
        return _json_safe(tensor.tolist())
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, Real):
        numeric_value = float(value)
        if math.isnan(numeric_value):
            return "nan"
        if math.isinf(numeric_value):
            return "inf" if numeric_value > 0 else "-inf"
        return numeric_value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return [_json_safe(item) for item in sorted(value, key=repr)]
    return str(value)


def _validate_output_path(path: str | Path) -> Path:
    """Convert an artifact path to ``Path`` with a readable validation error."""
    if not isinstance(path, (str, Path)):
        raise ValueError("reconstruction path must be a str or pathlib.Path")
    if isinstance(path, str) and not path:
        raise ValueError("reconstruction path must not be empty")
    output_path = Path(path)
    if output_path.name in {"", "."}:
        raise ValueError("reconstruction path must name a file")
    return output_path


def _validate_image_batch(images: torch.Tensor, name: str) -> None:
    """Validate a finite bounded nonempty RGB NCHW image batch."""
    if not isinstance(images, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"{name} must have shape [B, 3, H, W]")
    if images.shape[0] == 0 or images.shape[2] == 0 or images.shape[3] == 0:
        raise ValueError(f"{name} must not be empty")
    if not images.is_floating_point():
        raise ValueError(f"{name} must have a floating-point dtype")
    if not torch.isfinite(images).all():
        raise ValueError(f"{name} must contain only finite values")
    if images.amin().item() < 0.0 or images.amax().item() > 1.0:
        raise ValueError(f"{name} values must lie in the [0, 1] range")


__all__ = ["JsonlLogger", "configure_console_logger", "save_reconstruction_grid"]
