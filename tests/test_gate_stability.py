"""Pure and inference-safety contracts for gate-score stability auditing."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from audit_gate_stability import (
    bootstrap_threshold_stability,
    compare_score_runs,
    is_operational_collapse,
    score_distribution_report,
)
from audit_pilot import decide_next_prompt


def _scores(offset: float = 0.0) -> np.ndarray:
    return np.array(
        [
            [0.48 + offset, 0.49 + offset, 0.51 + offset, 0.52 + offset],
            [0.47 + offset, 0.50 + offset, 0.53 + offset, 0.54 + offset],
        ],
        dtype=np.float64,
    )


def test_batch_size_comparison_requires_same_order_and_exact_masks() -> None:
    """FP32 inference may be accepted only with ID/order and hard-mask equality."""
    reference = _scores()
    report = compare_score_runs(
        reference_ids=["a", "b"],
        reference_scores=reference,
        candidate_ids=["a", "b"],
        candidate_scores=reference.copy(),
        threshold=0.5,
    )
    assert report["hard_mask_exact_match_rate"] == pytest.approx(1.0)
    assert report["per_image_token_difference_max"] == 0
    with pytest.raises(ValueError, match="same ordered sample IDs"):
        compare_score_runs(
            reference_ids=["a", "b"],
            reference_scores=reference,
            candidate_ids=["b", "a"],
            candidate_scores=reference,
            threshold=0.5,
        )


def test_score_report_separates_probability_compression_from_operational_collapse() -> None:
    """Narrow scores are a diagnostic, not automatically a hard-token collapse."""
    scores = np.array([[0.499, 0.501, 0.4995, 0.5005]], dtype=np.float64)
    report = score_distribution_report(scores, threshold=0.5)
    assert report["score_compression"] is True
    assert report["margin_quantiles"]["p50"] > 0.0
    assert is_operational_collapse(
        token_counts=np.array([188, 192, 196], dtype=np.int64),
        allocation_status="strong",
    ) is False
    assert is_operational_collapse(
        token_counts=np.array([64, 64], dtype=np.int64), allocation_status="strong"
    ) is True


def test_validation_bootstrap_is_reproducible_and_applies_only_to_fixed_test_scores() -> None:
    """Resampling validation scores reports threshold uncertainty without test fitting."""
    validation = np.tile(_scores(), (4, 1))
    test = _scores(offset=0.0002)
    first = bootstrap_threshold_stability(
        validation,
        test,
        target_rate=0.5,
        draws=500,
        seed=11,
    )
    second = bootstrap_threshold_stability(
        validation,
        test,
        target_rate=0.5,
        draws=500,
        seed=11,
    )
    assert first == second
    assert first["threshold_std"] >= 0.0
    assert len(first["test_average_tokens"]) == 500
    assert 64.0 <= first["test_average_tokens"][0] <= 320.0


def test_decision_rule_precedence_has_exactly_one_next_branch() -> None:
    """Codec, determinism, allocation, then lifecycle evidence have fixed priority."""
    assert decide_next_prompt(codec_pass=False, budget_pass=True, fp32_deterministic=True, gate_allocation_status="strong", codebook_classification="selected_distribution_concentration") == "investigate_quantizer"
    assert decide_next_prompt(codec_pass=True, budget_pass=True, fp32_deterministic=False, gate_allocation_status="strong", codebook_classification="selected_distribution_concentration") == "repair_inference_determinism"
    assert decide_next_prompt(codec_pass=True, budget_pass=True, fp32_deterministic=True, gate_allocation_status="failed", codebook_classification="selected_distribution_concentration") == "repair_gate_ranking"
    assert decide_next_prompt(codec_pass=True, budget_pass=True, fp32_deterministic=True, gate_allocation_status="weak", codebook_classification="dynamic_update_collapse") == "repair_codebook"
    assert decide_next_prompt(codec_pass=True, budget_pass=True, fp32_deterministic=True, gate_allocation_status="strong", codebook_classification="selected_distribution_concentration") == "proceed_target_dataset_pilot"
