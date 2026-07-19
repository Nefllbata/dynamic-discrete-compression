"""Per-image reconstruction and codebook-usage metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import torch


_FIXED_TOKEN_COUNT = 256


@dataclass(frozen=True)
class ImageMetricOutput:
    """Per-image metrics for a fixed 16-by-16 VQ token grid.

    Every field has shape ``[B]``.  ``token_count`` is a ``torch.long`` tensor
    filled with 256, rather than an embedding tensor or a variable-rate count.
    """

    mse: torch.Tensor
    psnr: torch.Tensor
    ssim: torch.Tensor
    token_count: torch.Tensor


def _validate_image_pair(reconstruction: torch.Tensor, target: torch.Tensor) -> None:
    """Validate two matching bounded floating RGB NCHW tensors."""
    for name, value in (("reconstruction", reconstruction), ("target", target)):
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor")
        if value.ndim != 4:
            raise ValueError(f"{name} must be a rank-4 NCHW tensor")
        if value.shape[1] != 3:
            raise ValueError(f"{name} must have 3 RGB channels")
        if not value.is_floating_point():
            raise ValueError(f"{name} must have a floating-point dtype")
        if value.numel() == 0:
            raise ValueError(f"{name} must not be empty")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values")
        if value.amin().item() < 0.0 or value.amax().item() > 1.0:
            raise ValueError(f"{name} values must lie in the [0, 1] range")

    if reconstruction.shape != target.shape:
        raise ValueError(
            "reconstruction and target must have matching shapes; "
            f"got {tuple(reconstruction.shape)} and {tuple(target.shape)}"
        )
    if reconstruction.device != target.device:
        raise ValueError("reconstruction and target must be on the same device")


def _metric_inputs(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Promote images to a shared stable dtype for MSE, PSNR, and SSIM."""
    computation_dtype = torch.promote_types(reconstruction.dtype, target.dtype)
    if computation_dtype != torch.float64:
        computation_dtype = torch.float32
    return (
        reconstruction.to(dtype=computation_dtype),
        target.to(dtype=computation_dtype),
    )


def image_metrics(reconstruction: torch.Tensor, target: torch.Tensor) -> ImageMetricOutput:
    """Return per-image MSE, range-one PSNR, SSIM, and fixed token counts.

    Args:
        reconstruction: Floating RGB NCHW reconstruction in the ``[0, 1]`` range.
        target: Matching floating RGB NCHW target in the ``[0, 1]`` range.

    Returns:
        Per-image tensors with one row per input image.  A perfect reconstruction
        has MSE zero and therefore PSNR ``+inf`` by the specified formula.

    Raises:
        ValueError: If the image pair does not match the bounded RGB contract.
    """
    _validate_image_pair(reconstruction, target)
    batch_size = reconstruction.shape[0]
    with torch.autocast(device_type=reconstruction.device.type, enabled=False):
        reconstruction_for_metrics, target_for_metrics = _metric_inputs(
            reconstruction,
            target,
        )
        mse = (
            (reconstruction_for_metrics - target_for_metrics)
            .square()
            .flatten(start_dim=1)
            .mean(dim=1)
        )
        psnr = 10.0 * torch.log10(torch.reciprocal(mse))

        from pytorch_msssim import ssim

        ssim_value: torch.Tensor = ssim(
            reconstruction_for_metrics,
            target_for_metrics,
            data_range=1.0,
            size_average=False,
            nonnegative_ssim=True,
        )
    token_count = torch.full(
        (batch_size,),
        _FIXED_TOKEN_COUNT,
        dtype=torch.long,
        device=reconstruction.device,
    )
    return ImageMetricOutput(
        mse=mse,
        psnr=psnr,
        ssim=ssim_value,
        token_count=token_count,
    )


def dead_code_fraction(usage: torch.Tensor, threshold: float) -> torch.Tensor:
    """Return the fraction of normalized usage entries strictly below a threshold.

    Args:
        usage: Nonempty one-dimensional finite, nonnegative usage tensor.
        threshold: Finite, nonnegative dead-code usage threshold.

    Returns:
        A scalar float tensor containing the dead-code fraction.

    Raises:
        ValueError: If ``usage`` or ``threshold`` violates the reporting contract.
    """
    if not isinstance(usage, torch.Tensor):
        raise ValueError("usage must be a one-dimensional torch.Tensor")
    if usage.ndim != 1:
        raise ValueError("usage must be one-dimensional")
    if not usage.is_floating_point():
        raise ValueError("usage must have a floating-point dtype")
    if usage.numel() == 0:
        raise ValueError("usage must not be empty")
    if not torch.isfinite(usage).all():
        raise ValueError("usage must contain only finite values")
    if usage.amin().item() < 0.0:
        raise ValueError("usage entries must be nonnegative")
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise ValueError("threshold must be a finite nonnegative float")
    threshold_value = float(threshold)
    if not math.isfinite(threshold_value) or threshold_value < 0.0:
        raise ValueError("threshold must be a finite nonnegative float")
    return (usage < threshold_value).to(dtype=torch.float32).mean()


__all__ = ["ImageMetricOutput", "dead_code_fraction", "image_metrics"]
