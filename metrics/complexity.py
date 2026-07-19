"""Read-only luminance-domain image-complexity measurements for analysis.

This module is deliberately independent from model and training code.  Its
values describe a supplied image collection only and must not be used as a
training loss or passed into a model forward call.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from PIL import Image
import torch
import torch.nn.functional as functional
from torchvision.transforms.functional import pil_to_tensor


ImageInput: TypeAlias = torch.Tensor | str | Path


@dataclass(frozen=True)
class RawComplexityMetrics:
    """Per-image raw Sobel and high-frequency energy measurements."""

    edge_energy: torch.Tensor
    high_frequency_energy: torch.Tensor


@dataclass(frozen=True)
class NormalizedComplexityMetrics:
    """Raw measurements, robust normalized components, and final complexity."""

    edge_energy: torch.Tensor
    high_frequency_energy: torch.Tensor
    normalized_edge: torch.Tensor
    normalized_high_frequency: torch.Tensor
    complexity: torch.Tensor


def compute_complexity_metrics(images: ImageInput) -> RawComplexityMetrics:
    """Measure Sobel and Gaussian-residual energies for RGB tensors or one path.

    Args:
        images: A finite RGB tensor shaped ``[3,H,W]`` or ``[B,3,H,W]`` with
            values in ``[0,1]``, or a path to one local image.  Path inputs are
            decoded as RGB and converted to the same range.

    Returns:
        Per-image raw edge and high-frequency energies shaped ``[B]``.

    Raises:
        ValueError: If a tensor is not a nonempty bounded RGB image batch.
        RuntimeError: If an image path cannot be decoded.
    """
    rgb = _as_rgb_batch(images)
    luminance = rgb_to_luminance(rgb)
    return RawComplexityMetrics(
        edge_energy=sobel_edge_energy(luminance),
        high_frequency_energy=high_frequency_energy(luminance),
    )


def normalize_complexity_metrics(
    metrics: RawComplexityMetrics,
) -> NormalizedComplexityMetrics:
    """Apply collection-level P5/P95 normalization and combine the components.

    A constant component has no reliable percentile spread, so it contributes
    zeros rather than causing a division by zero or a NaN.  Outputs are always
    finite and clamped to the requested robust ``[0,1]`` range before the
    weighted sum.
    """
    _validate_raw_metrics(metrics)
    normalized_edge = robust_normalize(metrics.edge_energy)
    normalized_high = robust_normalize(metrics.high_frequency_energy)
    return NormalizedComplexityMetrics(
        edge_energy=metrics.edge_energy,
        high_frequency_energy=metrics.high_frequency_energy,
        normalized_edge=normalized_edge,
        normalized_high_frequency=normalized_high,
        complexity=0.6 * normalized_edge + 0.4 * normalized_high,
    )


def rgb_to_luminance(rgb: torch.Tensor) -> torch.Tensor:
    """Convert a validated RGB NCHW batch to Rec. 709 luminance ``[B,1,H,W]``."""
    validated = _validate_rgb_batch(rgb)
    weights = torch.tensor(
        (0.2126, 0.7152, 0.0722),
        dtype=validated.dtype,
        device=validated.device,
    ).view(1, 3, 1, 1)
    return (validated * weights).sum(dim=1, keepdim=True)


def sobel_edge_energy(luminance: torch.Tensor) -> torch.Tensor:
    """Return ``mean(sqrt(gx**2 + gy**2))`` for each luminance image."""
    values = _validate_luminance_batch(luminance)
    kernels = torch.tensor(
        (
            ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0)),
            ((-1.0, -2.0, -1.0), (0.0, 0.0, 0.0), (1.0, 2.0, 1.0)),
        ),
        dtype=values.dtype,
        device=values.device,
    ).unsqueeze(1)
    gradients = functional.conv2d(values, kernels, padding=1)
    magnitude = torch.sqrt(gradients.square().sum(dim=1).clamp_min(0.0))
    return magnitude.mean(dim=(1, 2))


def high_frequency_energy(luminance: torch.Tensor) -> torch.Tensor:
    """Return ``mean((Y - GaussianBlur(Y))**2)`` for each luminance image."""
    values = _validate_luminance_batch(luminance)
    kernel_1d = torch.tensor(
        (1.0, 4.0, 6.0, 4.0, 1.0),
        dtype=values.dtype,
        device=values.device,
    ) / 16.0
    kernel_2d = torch.outer(kernel_1d, kernel_1d).view(1, 1, 5, 5)
    blurred = functional.conv2d(values, kernel_2d, padding=2)
    return (values - blurred).square().mean(dim=(1, 2, 3))


def robust_normalize(values: torch.Tensor) -> torch.Tensor:
    """Normalize a finite vector using its P5/P95 interval and clamp to [0,1]."""
    if not isinstance(values, torch.Tensor) or values.ndim != 1 or values.numel() == 0:
        raise ValueError("complexity values must be a nonempty one-dimensional tensor")
    if not values.is_floating_point() or not bool(torch.isfinite(values).all()):
        raise ValueError("complexity values must be finite floating-point values")
    lower, upper = torch.quantile(values, torch.tensor((0.05, 0.95), device=values.device, dtype=values.dtype))
    spread = upper - lower
    if not bool(torch.isfinite(spread)) or float(spread.detach().cpu()) <= torch.finfo(values.dtype).eps:
        return torch.zeros_like(values)
    return ((values - lower) / spread).clamp(0.0, 1.0)


def _as_rgb_batch(images: ImageInput) -> torch.Tensor:
    """Decode a path or normalize a tensor input to a validated NCHW batch."""
    if isinstance(images, (str, Path)):
        path = Path(images).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"image path does not exist or is not a file: '{path}'")
        try:
            with Image.open(path) as source:
                source.load()
                tensor = pil_to_tensor(source.convert("RGB")).to(dtype=torch.float32) / 255.0
        except Exception as error:
            raise RuntimeError(f"failed to decode RGB image '{path}'") from error
        return _validate_rgb_batch(tensor.unsqueeze(0))
    if not isinstance(images, torch.Tensor):
        raise ValueError("images must be an RGB torch.Tensor or a local image path")
    if images.ndim == 3:
        images = images.unsqueeze(0)
    return _validate_rgb_batch(images)


def _validate_rgb_batch(images: torch.Tensor) -> torch.Tensor:
    """Validate and promote a bounded RGB NCHW batch for numeric convolution."""
    if images.ndim != 4 or images.shape[1] != 3 or images.shape[0] == 0:
        raise ValueError("images must have shape [B, 3, H, W] with a nonempty batch")
    if images.shape[2] == 0 or images.shape[3] == 0:
        raise ValueError("images must have positive spatial dimensions")
    if not images.is_floating_point() or not bool(torch.isfinite(images).all()):
        raise ValueError("images must contain finite floating-point values")
    if float(images.amin().detach().cpu()) < 0.0 or float(images.amax().detach().cpu()) > 1.0:
        raise ValueError("images must have values in the [0, 1] range")
    return images.to(dtype=torch.float32) if images.dtype not in (torch.float32, torch.float64) else images


def _validate_luminance_batch(luminance: torch.Tensor) -> torch.Tensor:
    """Validate a finite single-channel NCHW luminance batch."""
    if not isinstance(luminance, torch.Tensor) or luminance.ndim != 4 or luminance.shape[1] != 1:
        raise ValueError("luminance must have shape [B, 1, H, W]")
    if luminance.shape[0] == 0 or luminance.shape[2] == 0 or luminance.shape[3] == 0:
        raise ValueError("luminance must have nonempty batch and spatial dimensions")
    if not luminance.is_floating_point() or not bool(torch.isfinite(luminance).all()):
        raise ValueError("luminance must contain finite floating-point values")
    return luminance


def _validate_raw_metrics(metrics: RawComplexityMetrics) -> None:
    """Validate matching finite raw metric vectors before robust normalization."""
    if not isinstance(metrics, RawComplexityMetrics):
        raise ValueError("metrics must be a RawComplexityMetrics instance")
    for name, value in (("edge_energy", metrics.edge_energy), ("high_frequency_energy", metrics.high_frequency_energy)):
        if not isinstance(value, torch.Tensor) or value.ndim != 1 or value.numel() == 0:
            raise ValueError(f"{name} must be a nonempty one-dimensional tensor")
        if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must contain finite floating-point values")
    if metrics.edge_energy.shape != metrics.high_frequency_energy.shape:
        raise ValueError("edge_energy and high_frequency_energy must have matching shapes")


__all__ = [
    "NormalizedComplexityMetrics",
    "RawComplexityMetrics",
    "compute_complexity_metrics",
    "high_frequency_energy",
    "normalize_complexity_metrics",
    "rgb_to_luminance",
    "robust_normalize",
    "sobel_edge_energy",
]
