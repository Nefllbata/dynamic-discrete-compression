"""Read-only gate-score stability diagnostics for calibrated CA-CFRVQ.

FP32 is the formal encoding/calibration path.  AMP comparisons here are only a
diagnostic: no score from an autocast run is written back to a calibration file
or used to encode tokens.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
import torch

from inference.canonical import canonical_collect_gate_scores
from models.adaptive_cfrvq import AdaptiveCFRVQ


def collect_gate_scores(
    model: Any,
    loader: Any,
    *,
    device: torch.device,
    amp: bool = False,
    canonical: bool = False,
) -> tuple[list[str], np.ndarray]:
    """Collect ordered 8-by-8 gate probabilities without updating model state.

    ``model.eval()`` and ``torch.no_grad()`` prevent EMA updates.  The caller
    should provide a deterministic non-shuffled loader; duplicate IDs or shape
    changes are rejected so batch-size comparisons cannot silently misalign
    image scores.
    """
    if amp and device.type != "cuda":
        raise ValueError("AMP gate diagnostics require a CUDA device")
    if canonical and amp:
        raise ValueError("canonical gate diagnostics cannot enable AMP")
    if canonical and not isinstance(model, AdaptiveCFRVQ):
        raise ValueError("canonical gate diagnostics require AdaptiveCFRVQ")
    prior_training = bool(model.training)
    sample_ids: list[str] = []
    batches: list[np.ndarray] = []
    try:
        model.eval()
        with torch.no_grad():
            for batch in loader:
                if not isinstance(batch, Mapping):
                    raise ValueError("loader must yield mapping batches")
                images = batch.get("image")
                ids = batch.get("id")
                if not isinstance(images, torch.Tensor) or images.ndim != 4:
                    raise ValueError("loader batch image must be a rank-four tensor")
                if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
                    raise ValueError("loader batch id must be a sequence of sample IDs")
                if len(ids) != images.shape[0] or any(not isinstance(item, str) or not item for item in ids):
                    raise ValueError("loader batch must contain one nonempty string id per image")
                if canonical:
                    records = canonical_collect_gate_scores(
                        model,
                        images.to(device=device, dtype=torch.float32),
                        list(ids),
                    )
                    probabilities = torch.cat([record.gate_scores for record in records], dim=0)
                else:
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                        output = model(images.to(device=device, dtype=torch.float32), gate_mode="dynamic", threshold=0.5)
                    probabilities = getattr(output, "gate_probs", None)
                if (
                    not isinstance(probabilities, torch.Tensor)
                    or probabilities.ndim != 4
                    or probabilities.shape[1:] != (1, 8, 8)
                    or probabilities.shape[0] != images.shape[0]
                    or not bool(torch.isfinite(probabilities).all())
                ):
                    raise ValueError("model must return finite gate_probs with shape [B, 1, 8, 8]")
                sample_ids.extend(ids)
                batches.append(probabilities.detach().float().cpu().numpy().reshape(images.shape[0], 64))
    finally:
        model.train(prior_training)
    if not sample_ids or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("gate-score collection requires nonempty unique sample IDs")
    scores = np.concatenate(batches, axis=0)
    if scores.shape != (len(sample_ids), 64):  # pragma: no cover - guarded above
        raise RuntimeError("gate-score collection produced an inconsistent matrix")
    return sample_ids, scores


def compare_score_runs(
    *,
    reference_ids: Sequence[str],
    reference_scores: np.ndarray | Sequence[Sequence[float]],
    candidate_ids: Sequence[str],
    candidate_scores: np.ndarray | Sequence[Sequence[float]],
    threshold: float,
) -> dict[str, float]:
    """Compare fixed-order gate runs at one calibrated threshold."""
    threshold_value = _validate_threshold(threshold)
    reference = _validate_score_matrix(reference_scores, "reference_scores")
    candidate = _validate_score_matrix(candidate_scores, "candidate_scores")
    if list(reference_ids) != list(candidate_ids):
        raise ValueError("score comparisons require the same ordered sample IDs")
    if len(reference_ids) != reference.shape[0] or candidate.shape != reference.shape:
        raise ValueError("score matrices must have one matching row per sample ID")
    reference_mask = reference >= threshold_value
    candidate_mask = candidate >= threshold_value
    exact_per_image = np.all(reference_mask == candidate_mask, axis=1)
    intersection = np.logical_and(reference_mask, candidate_mask).sum(axis=1)
    union = np.logical_or(reference_mask, candidate_mask).sum(axis=1)
    jaccard = np.where(union == 0, 1.0, intersection / union)
    token_difference = 4 * (candidate_mask.sum(axis=1) - reference_mask.sum(axis=1))
    return {
        "score_max_abs_difference": float(np.max(np.abs(candidate - reference))),
        "hard_mask_exact_match_rate": float(exact_per_image.mean()),
        "hard_mask_jaccard_mean": float(jaccard.mean()),
        "per_image_token_difference_max": int(np.max(np.abs(token_difference))),
        "average_token_difference": float(token_difference.mean()),
    }


def score_distribution_report(
    scores: np.ndarray | Sequence[Sequence[float]], *, threshold: float) -> dict[str, Any]:
    """Return probability/logit/margin/order-gap diagnostics for one score matrix."""
    probabilities = _validate_score_matrix(scores, "scores").reshape(-1)
    threshold_value = _validate_threshold(threshold)
    logits = np.log(np.clip(probabilities, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(probabilities, 1e-6, 1.0 - 1e-6)))
    margins = np.abs(probabilities - threshold_value)
    sorted_values = np.sort(probabilities)
    below = sorted_values[sorted_values < threshold_value]
    above = sorted_values[sorted_values >= threshold_value]
    order_gap = float(above[0] - below[-1]) if below.size and above.size else None
    nearest_counts = {
        "0.1_percent": int(np.count_nonzero(margins <= 0.001)),
        "0.5_percent": int(np.count_nonzero(margins <= 0.005)),
        "1_percent": int(np.count_nonzero(margins <= 0.01)),
        "2_percent": int(np.count_nonzero(margins <= 0.02)),
    }
    return {
        "probability": _summary(probabilities),
        "logit": _summary(logits),
        "margin_quantiles": _quantiles(margins, (0.01, 0.05, 0.10, 0.50)),
        "calibrated_threshold_probability": threshold_value,
        "calibrated_threshold_logit": float(math.log(_clamp_logit(threshold_value) / (1.0 - _clamp_logit(threshold_value)))),
        "threshold_adjacent_order_gap": order_gap,
        "near_threshold_counts": nearest_counts,
        "score_compression": bool(np.quantile(probabilities, 0.99) - np.quantile(probabilities, 0.01) < 0.02),
    }


def bootstrap_threshold_stability(
    validation_scores: np.ndarray | Sequence[Sequence[float]],
    test_scores: np.ndarray | Sequence[Sequence[float]],
    *,
    target_rate: float,
    draws: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap validation-image thresholds and apply each only to fixed tests."""
    validation = _validate_score_matrix(validation_scores, "validation_scores")
    test = _validate_score_matrix(test_scores, "test_scores")
    target = _validate_threshold(target_rate)
    if type(draws) is not int or draws <= 0 or type(seed) is not int:
        raise ValueError("draws must be a positive int and seed must be an int")
    rng = np.random.default_rng(seed)
    thresholds = np.empty(draws, dtype=np.float64)
    averages = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        selected = rng.integers(0, validation.shape[0], size=validation.shape[0])
        threshold_value = _empirical_threshold(validation[selected].reshape(-1), target)
        thresholds[index] = threshold_value
        averages[index] = 64.0 + 4.0 * (test >= threshold_value).sum(axis=1).mean()
    return {
        "draws": draws,
        "seed": seed,
        "target_rate": target,
        "threshold_mean": float(thresholds.mean()),
        "threshold_std": float(thresholds.std(ddof=0)),
        "threshold_quantiles": _quantiles(thresholds, (0.01, 0.05, 0.50, 0.95, 0.99)),
        "test_average_tokens": averages.tolist(),
        "test_average_tokens_summary": _summary(averages),
    }


def is_operational_collapse(*, token_counts: np.ndarray | Sequence[int], allocation_status: str) -> bool:
    """Flag hard-token collapse independently of probability-scale compression."""
    values = np.asarray(token_counts, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("token_counts must be a nonempty one-dimensional array")
    if allocation_status not in {"strong", "weak", "failed"}:
        raise ValueError("allocation_status must be strong, weak, or failed")
    at_endpoint = np.logical_or(values == 64, values == 320)
    return bool(values.std() == 0.0 or at_endpoint.all() or allocation_status == "failed")


def _validate_score_matrix(value: np.ndarray | Sequence[Sequence[float]], name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if not np.isfinite(matrix).all() or matrix.min() < 0.0 or matrix.max() > 1.0:
        raise ValueError(f"{name} must contain finite probabilities in [0, 1]")
    return matrix


def _validate_threshold(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError("threshold must be a finite probability in [0, 1]")
    return float(value)


def _summary(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        **_quantiles(values, (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)),
    }


def _quantiles(values: np.ndarray, quantiles: Sequence[float]) -> dict[str, float]:
    return {f"p{int(round(value * 100)):02d}": float(np.quantile(values, value)) for value in quantiles}


def _clamp_logit(value: float) -> float:
    return min(max(value, 1e-6), 1.0 - 1e-6)


def _empirical_threshold(probabilities: np.ndarray, target_rate: float) -> float:
    """Match the evaluator's exact empirical threshold tie-breaking in NumPy.

    Candidate thresholds are unique observed probabilities plus midpoints, with
    the same ``(absolute rate error, lower threshold)`` selection rule as
    :func:`metrics.token_metrics.calibrate_gate_probabilities`.  Keeping this
    loop in NumPy makes the mandatory 500 bootstrap replicates practical while
    still using validation scores only.
    """
    values, counts = np.unique(probabilities, return_counts=True)
    total = int(probabilities.size)
    cumulative = np.cumsum(counts)
    best_threshold = 0.0
    best_error = abs(1.0 - target_rate)

    def consider(candidate: float, rate: float) -> None:
        nonlocal best_threshold, best_error
        error = abs(rate - target_rate)
        if error < best_error or (error == best_error and candidate < best_threshold):
            best_threshold = candidate
            best_error = error

    consider(1.0, float(np.count_nonzero(probabilities >= 1.0)) / total)
    for index, value in enumerate(values):
        before = int(cumulative[index - 1]) if index else 0
        consider(float(value), (total - before) / total)
        if index + 1 < values.size:
            midpoint = float((value + values[index + 1]) * 0.5)
            consider(midpoint, (total - int(cumulative[index])) / total)
    return best_threshold


__all__ = [
    "bootstrap_threshold_stability",
    "collect_gate_scores",
    "compare_score_runs",
    "is_operational_collapse",
    "score_distribution_report",
]
