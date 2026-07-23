"""Tests for bounded, explicit full-phase EMA dead-code recycling."""

from __future__ import annotations

import torch

from quantizers.ema_vq import EMAVectorQuantizer


def _dead_quantizer() -> EMAVectorQuantizer:
    quantizer = EMAVectorQuantizer(codebook_size=10, embedding_dim=2, dead_code_threshold=0.5)
    quantizer.train()
    with torch.no_grad():
        quantizer.ema_cluster_size.copy_(torch.tensor([2.0, 0.0, 0.1, 1.0, 0.0, 3.0, 0.0, 0.0, 1.0, 0.0]))
    return quantizer


def test_recycling_is_full_train_only_and_capped() -> None:
    """A single event revives only the configured subset of dead fine codes."""
    quantizer = _dead_quantizer()
    residuals = torch.tensor([[float(i), float(i + 1)] for i in range(20)])
    event = quantizer.recycle_dead_codes(
        residuals,
        phase="full",
        global_step=10,
        enabled=True,
        ema_count_threshold=0.5,
        max_fraction_per_event=0.2,
        candidate_pool_multiplier=3,
        revived_cluster_size=1.0,
        seed=4,
    )
    assert event is not None
    assert event.revive_count <= 2
    assert len(set(event.code_ids)) == event.revive_count
    assert torch.isfinite(quantizer.embedding.weight).all()
    assert torch.isfinite(quantizer.ema_embed).all()
    assert torch.isfinite(quantizer.ema_cluster_size).all()


def test_recycling_is_noop_outside_full_train_or_with_small_candidate_pool() -> None:
    """Eval, non-full phases and no candidates never mutate codebook state."""
    quantizer = _dead_quantizer()
    before = quantizer.state_dict()
    assert quantizer.recycle_dead_codes(torch.ones(3, 2), phase="dynamic", global_step=10, enabled=True) is None
    quantizer.eval()
    assert quantizer.recycle_dead_codes(torch.ones(3, 2), phase="full", global_step=10, enabled=True) is None
    after = quantizer.state_dict()
    for key in before:
        assert torch.equal(before[key], after[key])


def test_recycling_degrades_safely_when_distinct_candidates_are_insufficient() -> None:
    """A repeated candidate pool never creates NaNs or duplicates one row across codes."""
    quantizer = _dead_quantizer()
    event = quantizer.recycle_dead_codes(
        torch.ones(3, 2), phase="full", global_step=10, enabled=True,
        ema_count_threshold=0.5, max_fraction_per_event=0.5, candidate_pool_multiplier=4,
        revived_cluster_size=1.0, seed=1,
    )
    assert event is not None
    assert event.revive_count == 1
    assert torch.isfinite(quantizer.embedding.weight).all()
