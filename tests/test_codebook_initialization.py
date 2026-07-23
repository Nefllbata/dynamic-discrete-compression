"""Tests for deterministic residual clustering and EMA codebook seeding."""

from __future__ import annotations

import pytest
import torch

from quantizers.codebook_initialization import (
    run_deterministic_kmeans,
    run_reference_kmeans_small,
)
from quantizers.ema_vq import EMAVectorQuantizer


def test_kmeans_is_bitwise_reproducible_for_fixed_samples_and_seed() -> None:
    """Chunked deterministic k-means must not use ambient RNG state."""
    samples = torch.tensor(
        [[0.0, 0.0], [0.1, 0.0], [1.0, 1.0], [1.1, 1.0], [3.0, 3.0], [3.2, 3.0]],
        dtype=torch.float32,
    )
    first = run_deterministic_kmeans(samples, 3, iterations=6, chunk_size=2, seed=7)
    _ = torch.rand(100)
    second = run_deterministic_kmeans(samples, 3, iterations=6, chunk_size=2, seed=7)
    assert torch.equal(first.centers, second.centers)
    assert torch.equal(first.counts, second.counts)
    assert first.inertia_history == second.inertia_history


def test_chunked_kmeans_matches_reference_on_small_data() -> None:
    """Chunking may change memory use but not the selected centre set."""
    samples = torch.tensor([[-2.0], [-1.9], [0.0], [0.1], [2.0], [2.2]], dtype=torch.float32)
    chunked = run_deterministic_kmeans(samples, 3, iterations=8, chunk_size=2, seed=3)
    reference = run_reference_kmeans_small(samples, 3, iterations=8, seed=3)
    torch.testing.assert_close(torch.sort(chunked.centers[:, 0]).values, torch.sort(reference.centers[:, 0]).values)
    assert chunked.inertia_history[-1] == pytest.approx(reference.inertia_history[-1])


def test_kmeans_inertia_does_not_increase_for_nonempty_clusters() -> None:
    """Ordinary Lloyd updates monotonically reduce the clustered SSE."""
    samples = torch.tensor([[-3.0], [-2.9], [0.0], [0.2], [4.0], [4.1]], dtype=torch.float32)
    result = run_deterministic_kmeans(samples, 3, iterations=6, chunk_size=2, seed=9)
    assert all(later <= earlier + 1e-6 for earlier, later in zip(result.inertia_history, result.inertia_history[1:]))
    assert torch.isfinite(result.centers).all()


def test_kmeans_rejects_insufficient_or_nonfinite_samples() -> None:
    """Invalid initialization sources fail before mutating any codebook."""
    with pytest.raises(ValueError, match="at least num_clusters"):
        run_deterministic_kmeans(torch.zeros(2, 2), 3, iterations=2, chunk_size=2, seed=0)
    with pytest.raises(ValueError, match="finite"):
        run_deterministic_kmeans(torch.tensor([[0.0, float("nan")], [1.0, 1.0], [2.0, 2.0]]), 3, iterations=2, chunk_size=2, seed=0)


def test_initialization_makes_lookup_and_ema_buffers_consistent() -> None:
    """A newly seeded frozen lookup table immediately reflects the centres."""
    quantizer = EMAVectorQuantizer(codebook_size=3, embedding_dim=2)
    quantizer.train()
    centers = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    counts = torch.tensor([2, 0, 5])
    quantizer.initialize_codebook_from_centers(centers, counts, mode="kmeans", step=11)
    looked_up = quantizer.lookup(torch.tensor([[[0, 1, 2]]], dtype=torch.long))
    torch.testing.assert_close(looked_up[0, :, 0].transpose(0, 1), centers)
    assert torch.all(quantizer.ema_cluster_size > 0.0)
    torch.testing.assert_close(quantizer.ema_embed, quantizer.embedding.weight.float() * quantizer.ema_cluster_size[:, None])
    assert bool(quantizer.initialization_completed.item())


def test_fine_initialization_does_not_mutate_another_quantizer() -> None:
    """Fine lifecycle operations cannot modify the independent coarse table."""
    fine = EMAVectorQuantizer(codebook_size=2, embedding_dim=1)
    coarse = EMAVectorQuantizer(codebook_size=2, embedding_dim=1)
    fine.train()
    before = {name: value.clone() for name, value in coarse.state_dict().items()}
    fine.initialize_codebook_from_centers(torch.tensor([[1.0], [2.0]]), torch.tensor([1, 2]))
    for name, value in coarse.state_dict().items():
        assert torch.equal(value, before[name])
