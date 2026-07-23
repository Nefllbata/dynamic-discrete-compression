"""Contracts for equal-budget allocation controls used by the decision audit."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from evaluate_allocation import (
    bottomk_masks,
    classify_gate_allocation,
    latent_gain_scores,
    masked_fine_indices,
    paired_bootstrap_mean_difference,
    random_masks,
    residual_energy_scores,
    shifted_masks,
    swapped_masks,
    topk_masks,
)


def _counts(mask: torch.Tensor) -> list[int]:
    return mask.flatten(start_dim=1).sum(dim=1).tolist()


def test_top_bottom_and_random_masks_preserve_each_receiver_count() -> None:
    """Every equal-budget control must retain each image's selected-group count."""
    scores = torch.tensor(
        [
            [[[0.1, 0.9], [0.2, 0.8]]],
            [[[0.7, 0.6], [0.5, 0.4]]],
        ]
    )
    counts = torch.tensor([2, 3])

    assert _counts(topk_masks(scores, counts)) == [2, 3]
    assert _counts(bottomk_masks(scores, counts)) == [2, 3]
    first = random_masks(counts, seed=7, height=2, width=2)
    second = random_masks(counts, seed=7, height=2, width=2)
    assert torch.equal(first, second)
    assert _counts(first) == [2, 3]
    assert topk_masks(scores, torch.tensor([1, 1]))[0, 0, 0, 1]
    assert bottomk_masks(scores, torch.tensor([1, 1]))[0, 0, 0, 0]


def test_shift_and_swap_preserve_cardinality_and_use_distinct_donors() -> None:
    """Shifted and swapped masks retain budget without self-donor leakage."""
    mask = torch.tensor(
        [
            [[[1, 0], [0, 1]]],
            [[[0, 1], [1, 0]]],
            [[[1, 1], [0, 0]]],
            [[[0, 0], [1, 1]]],
        ],
        dtype=torch.bool,
    )
    shifted = shifted_masks(mask, shifts=[(0, 1), (1, 0)])
    assert set(shifted) == {"shift_0_1", "shift_1_0"}
    assert all(_counts(value) == _counts(mask) for value in shifted.values())

    swapped, donors = swapped_masks(mask, sample_ids=["a", "b", "c", "d"])
    assert _counts(swapped) == _counts(mask)
    assert all(receiver != donor for receiver, donor in donors.items())
    assert {donors["a"], donors["b"], donors["c"], donors["d"]} == {"a", "b", "c", "d"}


def test_masked_fine_indices_are_receiver_local_to_selected_positions() -> None:
    """Changing the mask never moves another position's or donor's fine code."""
    dense = torch.arange(256, dtype=torch.long).reshape(1, 16, 16)
    # Select coarse regions (0, 1) and (1, 0), i.e. their corresponding 2x2 fine cells.
    mask = torch.zeros((1, 1, 8, 8), dtype=torch.bool)
    mask[0, 0, 0, 1] = True
    mask[0, 0, 1, 0] = True

    indices = masked_fine_indices(dense, mask)

    assert indices == [[2, 3, 18, 19, 32, 33, 48, 49]]


def test_residual_energy_and_latent_gain_follow_the_specification() -> None:
    """Region scores are the exact 2x2 aggregates of their fine-position values."""
    residual = torch.ones(1, 1, 16, 16)
    residual[:, :, :2, :2] = 2.0
    fine = residual.clone()

    energy = residual_energy_scores(residual)
    gain = latent_gain_scores(residual, fine)

    assert energy.shape == (1, 1, 8, 8)
    assert energy[0, 0, 0, 0].item() == pytest.approx(2.0)
    assert gain[0, 0, 0, 0].item() == pytest.approx(4.0)
    assert gain[0, 0, 1, 1].item() == pytest.approx(1.0)


def test_paired_bootstrap_is_reproducible_and_gate_decision_rules_are_mechanical() -> None:
    """Bootstrap CIs and strong/weak/failed policy do not depend on global RNG."""
    differences = np.array([0.2, 0.3, 0.1, 0.4], dtype=np.float64)
    first = paired_bootstrap_mean_difference(differences, draws=2000, seed=123)
    second = paired_bootstrap_mean_difference(differences, draws=2000, seed=123)
    assert first == second
    assert first["ci_low"] > 0.0

    strong = classify_gate_allocation(
        random_difference=first,
        bottom_difference=first,
        selected_mean_latent_gain=2.0,
        unselected_mean_latent_gain=1.0,
        budget_match=True,
    )
    assert strong == "strong"
    failed = classify_gate_allocation(
        random_difference={"mean": -0.1, "ci_low": -0.2, "ci_high": 0.0},
        bottom_difference=first,
        selected_mean_latent_gain=2.0,
        unselected_mean_latent_gain=1.0,
        budget_match=True,
    )
    assert failed == "failed"
