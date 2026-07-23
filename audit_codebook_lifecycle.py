"""Dataset-level fine-codebook usage and lifecycle diagnostics.

The important distinction here is between assignments observed over a complete
split and training-time EMA buffers.  This module never derives a data-set
result by averaging per-batch perplexities or dead-code fractions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
import torch
from torch.nn import functional as functional


def aggregate_perplexity(assignment_counts: torch.Tensor | Sequence[int]) -> float:
    """Compute empirical perplexity once from whole-dataset code counts."""
    counts = _validate_counts(assignment_counts, "assignment_counts")
    total = int(counts.sum().item())
    if total == 0:
        return 0.0
    probabilities = counts[counts > 0].to(dtype=torch.float64) / float(total)
    return float(torch.exp(-(probabilities * probabilities.log()).sum()).item())


def usage_gini(assignment_counts: torch.Tensor | Sequence[int]) -> float:
    """Return the finite [0,1] Gini coefficient of whole-dataset usage counts."""
    counts = _validate_counts(assignment_counts, "assignment_counts").to(dtype=torch.float64)
    total = counts.sum()
    if total.item() == 0.0 or counts.numel() <= 1:
        return 0.0
    ordered = torch.sort(counts).values
    positions = torch.arange(1, ordered.numel() + 1, dtype=torch.float64)
    coefficient = (2.0 * (positions * ordered).sum() / (ordered.numel() * total)) - (
        (ordered.numel() + 1.0) / ordered.numel()
    )
    return float(coefficient.clamp(0.0, 1.0).item())


def summarize_codebook_counts(
    *,
    assignment_counts: torch.Tensor | Sequence[int],
    ema_cluster_size: torch.Tensor | Sequence[float],
    dead_code_threshold: float,
) -> dict[str, Any]:
    """Summarize observed and EMA usage without conflating their denominators."""
    counts = _validate_counts(assignment_counts, "assignment_counts")
    ema = _validate_ema(ema_cluster_size, expected_size=counts.numel())
    if not isinstance(dead_code_threshold, (int, float)) or not math.isfinite(float(dead_code_threshold)) or float(dead_code_threshold) < 0.0:
        raise ValueError("dead_code_threshold must be a finite nonnegative number")
    total = int(counts.sum().item())
    maximum = min(20, counts.numel())
    sorted_counts = torch.sort(counts, descending=True).values.to(dtype=torch.float64)
    masses = sorted_counts / float(total) if total else torch.zeros_like(sorted_counts)
    return {
        "total_assignments": total,
        "active_code_count": int((counts > 0).sum().item()),
        "ema_active_code_count": int((ema >= float(dead_code_threshold)).sum().item()),
        "zero_count_dead_fraction": float((counts == 0).to(dtype=torch.float64).mean().item()),
        "ema_cluster_size_dead_fraction": float((ema < float(dead_code_threshold)).to(dtype=torch.float64).mean().item()),
        "aggregate_perplexity": aggregate_perplexity(counts),
        "top1_mass": float(masses[:1].sum().item()),
        "top5_mass": float(masses[: min(5, maximum)].sum().item()),
        "top10_mass": float(masses[: min(10, maximum)].sum().item()),
        "top20_mass": float(masses[:maximum].sum().item()),
        "usage_gini": usage_gini(counts),
    }


def summarize_value_distribution(values: torch.Tensor | np.ndarray | Sequence[float]) -> dict[str, float]:
    """Return finite distribution moments and percentile evidence."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("values must be a nonempty finite numeric sequence")
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "p01": float(np.quantile(array, 0.01)),
        "p05": float(np.quantile(array, 0.05)),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
    }


def classify_codebook_lifecycle(
    shared_full: Mapping[str, Any],
    dynamic_all_candidate: Mapping[str, Any],
    dynamic_selected_only: Mapping[str, Any],
) -> dict[str, Any]:
    """Classify where concentration appears while retaining all input evidence.

    No absolute active-code count determines the label.  Instead the classifier
    considers coverage fractions, concentration mass, and degradation relative
    to the shared/full source.  Ambiguous or overlapping signals are reported
    as ``mixed`` rather than hidden by a forced threshold.
    """
    shared = _lifecycle_evidence(shared_full, "shared_full")
    candidate = _lifecycle_evidence(dynamic_all_candidate, "dynamic_all_candidate")
    selected = _lifecycle_evidence(dynamic_selected_only, "dynamic_selected_only")
    shared_collapse = (
        shared["zero_count_dead_fraction"] >= 0.90
        and shared["top20_mass"] >= 0.90
    )
    dynamic_update = (
        candidate["active_code_count"] < shared["active_code_count"]
        and candidate["zero_count_dead_fraction"] > shared["zero_count_dead_fraction"]
        and candidate["usage_gini"] > shared["usage_gini"]
    )
    selected_concentration = (
        candidate["active_code_count"] > selected["active_code_count"]
        and candidate["aggregate_perplexity"] > selected["aggregate_perplexity"]
        and candidate["usage_gini"] < selected["usage_gini"]
    )
    active_conditions = [
        ("shared_full_collapse", shared_collapse),
        ("dynamic_update_collapse", dynamic_update),
        ("selected_distribution_concentration", selected_concentration),
    ]
    labels = [label for label, enabled in active_conditions if enabled]
    classification = labels[0] if len(labels) == 1 else "mixed"
    return {
        "classification": classification,
        "evidence": {
            "shared_full_active_codes": shared["active_code_count"],
            "dynamic_all_candidate_active_codes": candidate["active_code_count"],
            "dynamic_selected_active_codes": selected["active_code_count"],
            "shared_full": shared,
            "dynamic_all_candidate": candidate,
            "dynamic_selected_only": selected,
            "signals": {label: enabled for label, enabled in active_conditions},
        },
    }


def collect_fine_codebook_usage(
    model: Any,
    loaders: Sequence[Any],
    *,
    device: torch.device,
    gate_mode: str,
    threshold: float | None = None,
    static_mask: torch.Tensor | None = None,
    assignment_scope: str = "selected",
) -> dict[str, Any]:
    """Aggregate fine assignments over complete supplied splits without EMA updates.

    ``assignment_scope='all_candidates'`` ignores the gate after computing every
    16-by-16 fine candidate; ``'selected'`` only counts positions whose groups
    would reach the decoder in the stated mode.  Both use the same underlying
    receiver residuals and nearest-code assignments.
    """
    from models.adaptive_cfrvq import AdaptiveCFRVQ

    if not isinstance(model, AdaptiveCFRVQ):
        raise ValueError("fine codebook lifecycle collection requires AdaptiveCFRVQ")
    if gate_mode not in {"full", "dynamic", "static"}:
        raise ValueError("gate_mode must be full, dynamic, or static")
    if assignment_scope not in {"selected", "all_candidates"}:
        raise ValueError("assignment_scope must be selected or all_candidates")
    if gate_mode == "dynamic" and threshold is None:
        raise ValueError("dynamic codebook collection requires a calibrated threshold")
    if gate_mode == "static" and static_mask is None:
        raise ValueError("static codebook collection requires static_mask")
    prior_training = model.training
    counts = torch.zeros(model.fine_codebook_size, dtype=torch.long)
    residual_norms: list[np.ndarray] = []
    quantization_errors: list[np.ndarray] = []
    selected_residual_norms: list[np.ndarray] = []
    unselected_residual_norms: list[np.ndarray] = []
    total_images = 0
    try:
        model.eval()
        with torch.no_grad():
            for loader in loaders:
                for batch in loader:
                    images = batch.get("image") if isinstance(batch, Mapping) else None
                    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0:
                        raise ValueError("lifecycle loaders must yield nonempty NCHW image batches")
                    images = images.to(device=device, dtype=torch.float32)
                    z_f = model.encoder(images)
                    z_c = model.coarse_head(z_f)
                    coarse = model.coarse_quantizer(z_c)
                    base = model.coarse_upsampler(coarse.quantized)
                    residual = z_f - base.detach()
                    if gate_mode == "full":
                        groups = torch.ones((images.shape[0], 1, 8, 8), dtype=torch.bool, device=device)
                    elif gate_mode == "dynamic":
                        features = torch.cat(
                            (functional.avg_pool2d(z_f, 2, 2), functional.avg_pool2d(residual.abs(), 2, 2)), dim=1
                        )
                        _logits, probabilities = model.gate(features)
                        groups = probabilities >= float(threshold)
                    else:
                        source = static_mask.to(device=device, dtype=torch.bool)
                        if source.shape[0] == 1:
                            groups = source.expand(images.shape[0], -1, -1, -1)
                        elif source.shape[0] == images.shape[0]:
                            groups = source
                        else:
                            raise ValueError("static_mask batch size must be 1 or match lifecycle batch")
                    expanded = groups.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)[:, 0]
                    fine = model.fine_quantizer(residual, mask=None)
                    valid = torch.ones_like(expanded, dtype=torch.bool) if assignment_scope == "all_candidates" else expanded
                    indices = fine.indices[valid].detach().cpu()
                    counts += torch.bincount(indices, minlength=model.fine_codebook_size)
                    per_position_residual = residual.detach().square().sum(dim=1).sqrt()
                    per_position_error = (residual.detach() - fine.quantized.detach()).square().sum(dim=1).sqrt()
                    residual_norms.append(per_position_residual.cpu().numpy().reshape(-1))
                    quantization_errors.append(per_position_error[valid].cpu().numpy().reshape(-1))
                    if bool(expanded.any()):
                        selected_residual_norms.append(per_position_residual[expanded].cpu().numpy().reshape(-1))
                    if bool((~expanded).any()):
                        unselected_residual_norms.append(per_position_residual[~expanded].cpu().numpy().reshape(-1))
                    total_images += images.shape[0]
    finally:
        model.train(prior_training)
    if total_images == 0:
        raise ValueError("lifecycle collection loaders produced no images")
    result = summarize_codebook_counts(
        assignment_counts=counts,
        ema_cluster_size=model.fine_quantizer.ema_cluster_size.detach().cpu(),
        dead_code_threshold=float(model.fine_quantizer.dead_code_threshold),
    )
    result.update(
        {
            "image_count": total_images,
            "gate_mode": gate_mode,
            "assignment_scope": assignment_scope,
            "code_vector_norm_distribution": summarize_value_distribution(
                model.fine_quantizer.embedding.weight.detach().cpu().square().sum(dim=1).sqrt()
            ),
            "residual_norm_distribution": summarize_value_distribution(np.concatenate(residual_norms)),
            "nearest_code_quantization_error_distribution": summarize_value_distribution(np.concatenate(quantization_errors)),
            "selected_residual_norm_distribution": _optional_distribution(selected_residual_norms),
            "unselected_residual_norm_distribution": _optional_distribution(unselected_residual_norms),
        }
    )
    return result


def _validate_counts(value: torch.Tensor | Sequence[int], name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.long).detach().cpu()
    if tensor.ndim != 1 or tensor.numel() == 0 or bool((tensor < 0).any()):
        raise ValueError(f"{name} must be a nonempty one-dimensional nonnegative count vector")
    return tensor


def _validate_ema(value: torch.Tensor | Sequence[float], *, expected_size: int) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float64).detach().cpu()
    if tensor.ndim != 1 or tensor.numel() != expected_size or not bool(torch.isfinite(tensor).all()) or bool((tensor < 0).any()):
        raise ValueError("ema_cluster_size must be a finite nonnegative vector matching assignment counts")
    return tensor


def _lifecycle_evidence(value: Mapping[str, Any], name: str) -> dict[str, float | int]:
    required = (
        "active_code_count",
        "zero_count_dead_fraction",
        "top20_mass",
        "aggregate_perplexity",
        "usage_gini",
    )
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    result: dict[str, float | int] = {}
    for key in required:
        item = value.get(key)
        if not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise ValueError(f"{name}.{key} must be finite numeric evidence")
        result[key] = int(item) if key == "active_code_count" else float(item)
    return result


def _optional_distribution(values: Sequence[np.ndarray]) -> dict[str, float] | None:
    if not values:
        return None
    return summarize_value_distribution(np.concatenate(list(values)))


__all__ = [
    "aggregate_perplexity",
    "classify_codebook_lifecycle",
    "collect_fine_codebook_usage",
    "summarize_codebook_counts",
    "summarize_value_distribution",
    "usage_gini",
]
