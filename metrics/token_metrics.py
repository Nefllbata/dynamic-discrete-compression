"""Batch-level metrics for dynamic token selection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real

import torch


@dataclass(frozen=True)
class TokenMetricOutput:
    """Aggregate hard-token and soft-gating statistics for one batch."""

    soft_rate: torch.Tensor
    hard_rate: torch.Tensor
    avg_tokens: torch.Tensor
    min_tokens: torch.Tensor
    max_tokens: torch.Tensor
    std_tokens: torch.Tensor
    p10_tokens: torch.Tensor
    p25_tokens: torch.Tensor
    p50_tokens: torch.Tensor
    p75_tokens: torch.Tensor
    p90_tokens: torch.Tensor
    all_zero_mask_fraction: torch.Tensor
    all_one_mask_fraction: torch.Tensor
    gate_probability_mean: torch.Tensor
    gate_probability_std: torch.Tensor
    gate_probability_entropy: torch.Tensor


@dataclass(frozen=True)
class ThresholdCalibration:
    """One deterministic hard-gate threshold selected on validation data."""

    threshold: float
    hard_rate: float
    average_tokens: float


def canonical_score_set_hash(
    records: Sequence[tuple[str, str, torch.Tensor]],
) -> str:
    """Hash canonical validation scores after stable sample-ID ordering.

    Each tuple is ``(sample_id, input_tensor_hash, gate_scores)``.  Including
    transformed-input provenance makes an accidental preprocessing difference
    distinguishable from a numerical gate-inference difference, while avoiding
    any dependence on an outer DataLoader batch layout.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence) or not records:
        raise ValueError("canonical score records must be a nonempty sequence")
    normalized: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for sample_id, input_hash, scores in records:
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("canonical score record sample_id must be a non-empty string")
        if sample_id in seen:
            raise ValueError(f"duplicate canonical score sample_id '{sample_id}'")
        if not isinstance(input_hash, str) or not input_hash:
            raise ValueError("canonical score record input_tensor_hash must be a non-empty string")
        _validate_gate_probs(scores)
        seen.add(sample_id)
        value = scores.detach().to(device="cpu", dtype=torch.float32).contiguous()
        normalized.append((sample_id, input_hash, value.numpy().tobytes(order="C").hex()))
    encoded = json.dumps(sorted(normalized), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_numeric_vector(value: torch.Tensor, name: str) -> None:
    """Validate a nonempty, finite, real-valued one-dimensional tensor."""
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a one-dimensional torch.Tensor")
    if value.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if value.numel() == 0:
        raise ValueError(f"{name} must not be empty")
    if value.dtype == torch.bool or value.is_complex():
        raise ValueError(f"{name} must have a real numeric dtype")
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _validate_gate_probs(gate_probs: torch.Tensor) -> None:
    """Validate a nonempty NCHW tensor of finite probabilities."""
    if not isinstance(gate_probs, torch.Tensor):
        raise ValueError("gate_probs must be a torch.Tensor")
    if gate_probs.ndim != 4 or gate_probs.shape[1] != 1:
        raise ValueError("gate_probs must have shape [B, 1, H, W]")
    if gate_probs.numel() == 0:
        raise ValueError("gate_probs must not be empty")
    if not gate_probs.is_floating_point():
        raise ValueError("gate_probs must have a floating-point dtype")
    if not bool(torch.isfinite(gate_probs).all()):
        raise ValueError("gate_probs must contain only finite values")
    if gate_probs.amin().item() < 0.0 or gate_probs.amax().item() > 1.0:
        raise ValueError("gate_probs values must lie in the [0, 1] range")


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


def _metric_dtype(value: torch.Tensor) -> torch.dtype:
    """Use a floating dtype that can represent aggregate token statistics."""
    if not value.is_floating_point() or value.dtype == torch.float64:
        return torch.float64
    return torch.float32


def token_metrics(
    token_count: torch.Tensor,
    group_mask: torch.Tensor,
    gate_probs: torch.Tensor,
) -> TokenMetricOutput:
    """Return batch-level hard-selection and soft-gating metrics.

    ``token_count`` supplies the observed per-image token totals.  Hard-mask
    fields are calculated from a detached binary ``group_mask``, while soft
    probability fields retain the gate-probability computation graph.

    Raises:
        ValueError: If counts, masks, or gate probabilities violate the metric
            contract.
    """
    _validate_numeric_vector(token_count, "token_count")
    _validate_gate_probs(gate_probs)
    if token_count.shape[0] != gate_probs.shape[0]:
        raise ValueError("token_count must have one value per batch item")
    hard_mask = _validated_group_mask(group_mask, gate_probs)

    token_values = token_count.to(dtype=_metric_dtype(token_count))
    token_quantiles = torch.quantile(
        token_values,
        torch.tensor(
            [0.10, 0.25, 0.50, 0.75, 0.90],
            dtype=token_values.dtype,
            device=token_values.device,
        ),
    )
    per_image_selected = hard_mask.flatten(start_dim=1).sum(
        dim=1, dtype=torch.int64
    )
    one_minus_gate_probs = 1.0 - gate_probs
    log_floor = torch.finfo(gate_probs.dtype).tiny
    gate_entropy = -(
        gate_probs * torch.log(gate_probs.clamp_min(log_floor))
        + one_minus_gate_probs
        * torch.log(one_minus_gate_probs.clamp_min(log_floor))
    ).mean()

    return TokenMetricOutput(
        soft_rate=gate_probs.mean(),
        hard_rate=hard_mask.mean(),
        avg_tokens=token_values.mean(),
        min_tokens=token_values.min(),
        max_tokens=token_values.max(),
        std_tokens=token_values.std(unbiased=False),
        p10_tokens=token_quantiles[0],
        p25_tokens=token_quantiles[1],
        p50_tokens=token_quantiles[2],
        p75_tokens=token_quantiles[3],
        p90_tokens=token_quantiles[4],
        all_zero_mask_fraction=(per_image_selected == 0).to(
            dtype=gate_probs.dtype
        ).mean(),
        all_one_mask_fraction=(
            per_image_selected == hard_mask[0].numel()
        ).to(dtype=gate_probs.dtype).mean(),
        gate_probability_mean=gate_probs.mean(),
        gate_probability_std=gate_probs.std(unbiased=False),
        gate_probability_entropy=gate_entropy,
    )


def deterministic_static_mask(
    rate: float,
    height: int = 8,
    width: int = 8,
) -> torch.Tensor:
    """Return a shared deterministic binary static mask shaped ``[1,1,H,W]``.

    The rank order visits even/even cells, then odd/odd cells, then even/odd,
    and finally odd/even.  Consequently an 8-by-8 rate of 0.25 selects 16
    evenly spaced cells, 0.50 is exactly the even-parity checkerboard, and
    0.75 selects 48 cells.  Other representable rates use the same fixed order
    and never depend on image content or random state.
    """
    if (
        isinstance(rate, bool)
        or not isinstance(rate, Real)
        or not math.isfinite(float(rate))
        or not 0.0 <= float(rate) <= 1.0
    ):
        raise ValueError("rate must be a finite real number in [0, 1]")
    if type(height) is not int or height <= 0:
        raise ValueError("height must be a positive integer")
    if type(width) is not int or width <= 0:
        raise ValueError("width must be a positive integer")
    total = height * width
    selected = int(math.floor(float(rate) * total + 0.5))
    ordered_coordinates = [
        (row, column)
        for row_parity, column_parity in ((0, 0), (1, 1), (0, 1), (1, 0))
        for row in range(row_parity, height, 2)
        for column in range(column_parity, width, 2)
    ]
    if len(ordered_coordinates) != total:  # pragma: no cover - parity partition invariant
        raise RuntimeError("static mask coordinate ranking did not cover the grid")
    mask = torch.zeros((1, 1, height, width), dtype=torch.bool)
    for row, column in ordered_coordinates[:selected]:
        mask[0, 0, row, column] = True
    return mask


def calibrate_gate_probabilities(
    probabilities: torch.Tensor,
    *,
    target_rate: float,
    candidate_thresholds: Sequence[float] | None = None,
) -> ThresholdCalibration:
    """Select a hard threshold whose empirical rate is closest to target.

    This pure function has no model, optimizer, or dataset side effects.  It is
    deliberately used after collecting validation probabilities in the unified
    evaluator, so threshold selection cannot optimize reconstruction quality or
    inspect test examples.  Supplying candidates preserves an explicit grid;
    the default instead considers all empirical decision boundaries, avoiding
    a coarse probability grid when valid gates cluster tightly around 0.5.
    """
    _validate_probability_tensor(probabilities, "probabilities")
    target = _validate_probability_value(target_rate, "target_rate")
    flattened = probabilities.detach().reshape(-1).to(dtype=torch.float64)
    if candidate_thresholds is None:
        return _calibrate_empirical_threshold(flattened, target)
    thresholds = _validate_thresholds(candidate_thresholds)
    candidates: list[tuple[float, float]] = []
    for threshold in thresholds:
        hard_rate = float((flattened >= threshold).to(dtype=torch.float64).mean().item())
        candidates.append((threshold, hard_rate))
    threshold, hard_rate = min(
        candidates,
        key=lambda candidate: (abs(candidate[1] - target), candidate[0]),
    )
    return ThresholdCalibration(
        threshold=threshold,
        hard_rate=hard_rate,
        average_tokens=64.0 + 4.0 * 64.0 * hard_rate,
    )


def _calibrate_empirical_threshold(
    probabilities: torch.Tensor,
    target_rate: float,
) -> ThresholdCalibration:
    """Search exact empirical decision boundaries in one sorted validation vector."""
    values, counts = torch.unique(probabilities, sorted=True, return_counts=True)
    total = int(probabilities.numel())
    cumulative = torch.cumsum(counts.to(dtype=torch.int64), dim=0)
    candidates: list[tuple[float, float]] = [
        (0.0, 1.0),
        (1.0, float((probabilities >= 1.0).to(dtype=torch.float64).mean().item())),
    ]

    for index, value in enumerate(values):
        before = int(cumulative[index - 1].item()) if index else 0
        candidates.append((float(value.item()), (total - before) / total))
        if index + 1 < values.numel():
            upper = values[index + 1]
            midpoint = float(((value + upper) * 0.5).item())
            candidates.append((midpoint, (total - int(cumulative[index].item())) / total))

    threshold, hard_rate = min(
        candidates,
        key=lambda candidate: (abs(candidate[1] - target_rate), candidate[0]),
    )
    return ThresholdCalibration(
        threshold=threshold,
        hard_rate=hard_rate,
        average_tokens=64.0 + 4.0 * 64.0 * hard_rate,
    )


def ema_usage(ema_cluster_size: torch.Tensor) -> torch.Tensor:
    """Normalize nonnegative EMA codebook counts without zero division.

    An all-zero count vector is returned as an all-zero floating usage vector,
    allowing it to be passed directly to :func:`dead_code_fraction`.
    """
    _validate_numeric_vector(ema_cluster_size, "ema_cluster_size")
    if ema_cluster_size.is_floating_point() and not bool(
        torch.isfinite(ema_cluster_size).all()
    ):
        raise ValueError("ema_cluster_size must contain only finite values")
    if ema_cluster_size.amin().item() < 0.0:
        raise ValueError("ema_cluster_size entries must be nonnegative")

    values = ema_cluster_size.to(dtype=_metric_dtype(ema_cluster_size))
    maximum = values.max()
    if maximum.item() == 0.0:
        return torch.zeros_like(values)
    scaled = values / maximum
    return scaled / scaled.sum()


def _validate_probability_tensor(value: torch.Tensor, name: str) -> None:
    """Require a nonempty finite floating tensor with values in the unit interval."""
    if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.numel() == 0:
        raise ValueError(f"{name} must be a nonempty floating torch.Tensor")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")
    if value.amin().item() < 0.0 or value.amax().item() > 1.0:
        raise ValueError(f"{name} values must lie in [0, 1]")


def _validate_probability_value(value: float, name: str) -> float:
    """Return one finite non-boolean probability as a Python float."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be a finite real number in [0, 1]")
    return float(value)


def _validate_thresholds(values: Sequence[float]) -> tuple[float, ...]:
    """Normalize one nonempty finite threshold sequence in ascending order."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ValueError("candidate_thresholds must be a nonempty sequence")
    return tuple(sorted({_validate_probability_value(value, "candidate_threshold") for value in values}))


__all__ = [
    "ThresholdCalibration",
    "TokenMetricOutput",
    "canonical_score_set_hash",
    "calibrate_gate_probabilities",
    "deterministic_static_mask",
    "ema_usage",
    "token_metrics",
]
