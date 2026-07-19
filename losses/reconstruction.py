"""Reconstruction objective for bounded RGB images."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import torch
from torch.nn import functional as functional


@dataclass(frozen=True)
class ReconstructionLossOutput:
    """Scalar terms produced by :func:`reconstruction_loss`.

    Attributes:
        total: Weighted reconstruction objective excluding VQ commitment and
            CA-CFRVQ phase-budget terms.  The trainer composes those terms so
            fixed and adaptive models share this stable reconstruction contract.
        l1: Mean absolute pixel error.
        mse: Mean squared pixel error.
        ssim: Batch SSIM when enabled, otherwise ``None``.
    """

    total: torch.Tensor
    l1: torch.Tensor
    mse: torch.Tensor
    ssim: torch.Tensor | None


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


def _validate_ssim_weight(ssim_weight: float) -> float:
    """Return a finite nonnegative SSIM weight or raise a readable error."""
    if isinstance(ssim_weight, bool) or not isinstance(ssim_weight, Real):
        raise ValueError("ssim_weight must be a finite nonnegative float")
    value = float(ssim_weight)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("ssim_weight must be a finite nonnegative float")
    return value


def _loss_inputs(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Promote images to a shared stable dtype for pixel and SSIM calculations."""
    computation_dtype = torch.promote_types(reconstruction.dtype, target.dtype)
    if computation_dtype != torch.float64:
        computation_dtype = torch.float32
    return (
        reconstruction.to(dtype=computation_dtype),
        target.to(dtype=computation_dtype),
    )


def reconstruction_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    ssim_weight: float = 0.2,
) -> ReconstructionLossOutput:
    """Compute L1 plus an optional SSIM reconstruction objective.

    The zero-weight path intentionally avoids importing ``pytorch_msssim`` so a
    pure-L1 training run has no runtime dependency on the optional SSIM function.

    Args:
        reconstruction: Floating RGB NCHW reconstruction in the ``[0, 1]`` range.
        target: Matching floating RGB NCHW target in the ``[0, 1]`` range.
        ssim_weight: Nonnegative multiplier for ``1 - SSIM``.

    Returns:
        L1, MSE, optional SSIM, and the reconstruction objective.

    Raises:
        ValueError: If tensors or ``ssim_weight`` violate the image-loss contract.
    """
    _validate_image_pair(reconstruction, target)
    weight = _validate_ssim_weight(ssim_weight)
    with torch.autocast(device_type=reconstruction.device.type, enabled=False):
        reconstruction_for_loss, target_for_loss = _loss_inputs(reconstruction, target)
        l1 = functional.l1_loss(reconstruction_for_loss, target_for_loss)
        mse = functional.mse_loss(reconstruction_for_loss, target_for_loss)

        if weight == 0.0:
            return ReconstructionLossOutput(total=l1, l1=l1, mse=mse, ssim=None)

        from pytorch_msssim import ssim

        ssim_value: torch.Tensor = ssim(
            reconstruction_for_loss,
            target_for_loss,
            data_range=1.0,
            size_average=True,
            nonnegative_ssim=True,
        )
        total = l1 + weight * (1.0 - ssim_value)
    return ReconstructionLossOutput(total=total, l1=l1, mse=mse, ssim=ssim_value)


__all__ = ["ReconstructionLossOutput", "reconstruction_loss"]
