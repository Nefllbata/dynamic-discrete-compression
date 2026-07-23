"""Dataset-level fine-codebook lifecycle metric contracts."""

from __future__ import annotations

import pytest
import torch

from audit_codebook_lifecycle import (
    aggregate_perplexity,
    classify_codebook_lifecycle,
    collect_fine_codebook_usage,
    summarize_codebook_counts,
    usage_gini,
)
from train import build_model
from utils.config import load_config


def test_aggregate_perplexity_uses_whole_dataset_counts_not_batch_average() -> None:
    """Unequal assignment totals expose the error made by averaging batch perplexities."""
    counts = torch.tensor([9, 1, 0, 0], dtype=torch.long)
    aggregate = aggregate_perplexity(counts)
    expected = torch.exp(-torch.sum(torch.tensor([0.9, 0.1]) * torch.log(torch.tensor([0.9, 0.1]))))
    assert aggregate == pytest.approx(expected.item())
    assert aggregate != pytest.approx((1.0 + 2.0) / 2.0)


def test_count_summary_keeps_zero_count_and_ema_dead_definitions_separate() -> None:
    """Observed assignments and EMA buffers answer different lifecycle questions."""
    summary = summarize_codebook_counts(
        assignment_counts=torch.tensor([10, 0, 0, 0]),
        ema_cluster_size=torch.tensor([2.0, 0.5, 2.0, 0.5]),
        dead_code_threshold=1.0,
    )
    assert summary["total_assignments"] == 10
    assert summary["active_code_count"] == 1
    assert summary["zero_count_dead_fraction"] == pytest.approx(0.75)
    assert summary["ema_cluster_size_dead_fraction"] == pytest.approx(0.5)
    assert summary["top1_mass"] == pytest.approx(1.0)
    assert summary["usage_gini"] > 0.0


def test_lifecycle_classification_exposes_raw_evidence_without_active_count_override() -> None:
    """A selected-only concentration diagnosis preserves all raw comparison evidence."""
    shared = {
        "active_code_count": 200,
        "zero_count_dead_fraction": 0.60,
        "top20_mass": 0.50,
        "aggregate_perplexity": 120.0,
        "usage_gini": 0.30,
    }
    dynamic_candidate = {
        "active_code_count": 160,
        "zero_count_dead_fraction": 0.68,
        "top20_mass": 0.55,
        "aggregate_perplexity": 100.0,
        "usage_gini": 0.25,
    }
    selected = {
        "active_code_count": 30,
        "zero_count_dead_fraction": 0.94,
        "top20_mass": 0.95,
        "aggregate_perplexity": 12.0,
        "usage_gini": 0.92,
    }
    report = classify_codebook_lifecycle(shared, dynamic_candidate, selected)
    assert report["classification"] == "selected_distribution_concentration"
    assert report["evidence"]["dynamic_selected_active_codes"] == 30

    collapsed_shared = dict(shared, active_code_count=5, zero_count_dead_fraction=0.99, top20_mass=0.99)
    report = classify_codebook_lifecycle(collapsed_shared, dynamic_candidate, dynamic_candidate)
    assert report["classification"] == "shared_full_collapse"


def test_usage_gini_is_zero_for_uniform_and_positive_for_concentrated_usage() -> None:
    """The concentration summary is finite at both uniform and sparse extremes."""
    assert usage_gini(torch.tensor([4, 4, 4, 4])) == pytest.approx(0.0)
    assert 0.0 < usage_gini(torch.tensor([16, 0, 0, 0])) < 1.0


def test_read_only_lifecycle_collection_keeps_fine_ema_buffers_unchanged() -> None:
    """Audit collection must never update EMA buffers even if caller left train mode on."""
    config = load_config("configs/dynamic_cfrvq_r050.yaml")
    model = build_model(config)
    fine = model.fine_quantizer
    before = {
        "embedding": fine.embedding.weight.detach().clone(),
        "cluster": fine.ema_cluster_size.detach().clone(),
        "embed": fine.ema_embed.detach().clone(),
    }
    loader = [{"image": torch.rand(1, 3, 128, 128)}]

    report = collect_fine_codebook_usage(
        model, [loader], device=torch.device("cpu"), gate_mode="full", assignment_scope="all_candidates"
    )

    assert report["total_assignments"] == 256
    assert torch.equal(fine.embedding.weight, before["embedding"])
    assert torch.equal(fine.ema_cluster_size, before["cluster"])
    assert torch.equal(fine.ema_embed, before["embed"])
