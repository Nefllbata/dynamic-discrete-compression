"""Differentiable budget regularizers for dynamic token allocation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import torch


@dataclass(frozen=True)
class BudgetLossOutput:
    """Scalar budget and regularization terms for one gate-probability grid."""

    budget_loss: torch.Tensor
    hardening_loss: torch.Tensor
    tv_loss: torch.Tensor
    soft_rate: torch.Tensor
    hard_rate: torch.Tensor


def _validate_gate_probs(gate_probs: torch.Tensor) -> None:
    """Require a nonempty finite floating NCHW probability tensor."""
    if not isinstance(gate_probs, torch.Tensor):
        raise ValueError("gate_probs must be a torch.Tensor")
    if gate_probs.ndim != 4:
        raise ValueError("gate_probs must be a rank-4 NCHW tensor")
    if not gate_probs.is_floating_point():
        raise ValueError("gate_probs must have a floating-point dtype")
    if gate_probs.numel() == 0:
        raise ValueError("gate_probs must not be empty")
    if not bool(torch.isfinite(gate_probs).all()):
        raise ValueError("gate_probs must contain only finite values")
    if gate_probs.amin().item() < 0.0 or gate_probs.amax().item() > 1.0:
        raise ValueError("gate_probs values must lie in the [0, 1] range")


def _validate_probability(value: object, name: str) -> float:
    """Return a finite, non-boolean real probability or raise ``ValueError``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be a finite real number in [0, 1]")
    return float(value)


def _validate_nonnegative_rate_multiplier(value: object) -> float:
    """Return a finite nonnegative rate multiplier or raise ``ValueError``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError("lambda_rate must be a finite nonnegative real number")
    return float(value)


def _total_variation(gate_probs: torch.Tensor) -> torch.Tensor:
    """Compute mean horizontal plus mean vertical probability differences."""
    height, width = gate_probs.shape[-2:]
    tv_loss = gate_probs.sum() * 0.0
    if height > 1:
        tv_loss = tv_loss + (gate_probs[..., 1:, :] - gate_probs[..., :-1, :]).abs().mean()
    if width > 1:
        tv_loss = tv_loss + (gate_probs[..., :, 1:] - gate_probs[..., :, :-1]).abs().mean()
    return tv_loss


def _validated_group_mask(
    group_mask: torch.Tensor,
    gate_probs: torch.Tensor,
) -> torch.Tensor:
    """Return a detached floating binary mask compatible with ``gate_probs``."""
    if not isinstance(group_mask, torch.Tensor):
        raise ValueError("group_mask must be a torch.Tensor")
    if group_mask.shape != gate_probs.shape:
        raise ValueError("group_mask must have the same shape as gate_probs")
    if group_mask.device != gate_probs.device:
        raise ValueError("group_mask must be on the same device as gate_probs")
    if group_mask.is_complex():
        raise ValueError("group_mask must have a bool, integer, or floating dtype")
    if group_mask.dtype != torch.bool and not group_mask.is_floating_point():
        try:
            torch.iinfo(group_mask.dtype)
        except TypeError as error:
            raise ValueError(
                "group_mask must have a bool, integer, or floating dtype"
            ) from error
    if group_mask.is_floating_point() and not bool(torch.isfinite(group_mask).all()):
        raise ValueError("group_mask must contain only finite values")
    if not bool(torch.logical_or(group_mask == 0, group_mask == 1).all()):
        raise ValueError("group_mask values must be binary (0 or 1)")
    return group_mask.detach().to(dtype=gate_probs.dtype)


def budget_terms(
    gate_probs: torch.Tensor,
    group_mask: torch.Tensor | None = None,
    *,
    mode: str = "target",
    target_rate: float | None = None,
    lambda_rate: float | None = None,
) -> BudgetLossOutput:
    """Compute differentiable gate-budget and regularization terms.

    Args:
        gate_probs: Finite floating NCHW gate probabilities in ``[0, 1]``.
        group_mask: Optional binary bool, integer, or floating hard-selection mask.
        mode: ``"target"`` for squared target matching or ``"lagrangian"``.
        target_rate: Required probability target in ``"target"`` mode.
        lambda_rate: Required finite nonnegative multiplier in ``"lagrangian"`` mode.

    Returns:
        Unweighted budget, hardening, total-variation, soft-rate, and hard-rate
        terms. Weighting hardening and total variation belongs to the trainer.

    Raises:
        ValueError: If the probabilities or selected rate formulation are invalid.
    """
    _validate_gate_probs(gate_probs)
    # The product p * (1 - p) is particularly vulnerable to cancellation in
    # fp16 when p is near 0.5.  Under a GradScaler this can turn two large,
    # opposing half-precision backward contributions into NaNs even though the
    # forward loss is finite.  Keep all differentiable budget math in fp32;
    # the cast's backward pass still connects to the original gate tensor.
    probabilities = gate_probs.float()
    soft_rate = probabilities.mean()

    if mode == "target":
        if lambda_rate is not None:
            raise ValueError("lambda_rate is not allowed when mode is 'target'")
        target = _validate_probability(target_rate, "target_rate")
        budget_loss = (soft_rate - target).square()
    elif mode == "lagrangian":
        if target_rate is not None:
            raise ValueError("target_rate is not allowed when mode is 'lagrangian'")
        multiplier = _validate_nonnegative_rate_multiplier(lambda_rate)
        budget_loss = multiplier * soft_rate
    else:
        raise ValueError("mode must be either 'target' or 'lagrangian'")

    hardening_loss = (probabilities * (1.0 - probabilities)).mean()
    tv_loss = _total_variation(probabilities)
    if group_mask is None:
        hard_rate = (probabilities.detach() >= 0.5).to(dtype=probabilities.dtype).mean()
    else:
        hard_rate = _validated_group_mask(group_mask, probabilities).mean()

    return BudgetLossOutput(
        budget_loss=budget_loss,
        hardening_loss=hardening_loss,
        tv_loss=tv_loss,
        soft_rate=soft_rate,
        hard_rate=hard_rate,
    )


__all__ = ["BudgetLossOutput", "budget_terms"]
