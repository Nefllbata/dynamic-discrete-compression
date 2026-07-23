"""Deterministic, bounded-memory residual clustering for EMA VQ initialization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass(frozen=True)
class KMeansResult:
    """The finite result of one deterministic Lloyd k-means run."""

    centers: torch.Tensor
    counts: torch.Tensor
    assignments: torch.LongTensor
    inertia_history: tuple[float, ...]
    empty_cluster_count_history: tuple[int, ...]
    converged: bool


def _validate_samples(samples: torch.Tensor, num_clusters: int) -> tuple[int, int]:
    """Validate the shared k-means source tensor contract."""
    if not isinstance(samples, torch.Tensor) or samples.ndim != 2:
        raise ValueError("samples must be a rank-2 float32 tensor [N, D]")
    if samples.dtype != torch.float32:
        raise ValueError("samples must use float32")
    if not samples.is_floating_point() or not bool(torch.isfinite(samples).all()):
        raise ValueError("samples must contain only finite floating-point values")
    if type(num_clusters) is not int or num_clusters <= 0:
        raise ValueError("num_clusters must be a positive int")
    count, dimension = samples.shape
    if count < num_clusters:
        raise ValueError("samples must contain at least num_clusters rows")
    if dimension <= 0:
        raise ValueError("samples must have a positive embedding dimension")
    return count, dimension


def _validate_controls(iterations: int, chunk_size: int, seed: int) -> None:
    """Validate algorithm controls without accepting boolean pseudo-integers."""
    if type(iterations) is not int or iterations <= 0:
        raise ValueError("iterations must be a positive int")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive int")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative int")


def _cpu_generator(seed: int) -> torch.Generator:
    """Return the explicit generator used for all stochastic centre choices."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def _chunked_assign(
    samples: torch.Tensor,
    centers: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.LongTensor, torch.Tensor]:
    """Return nearest centres and squared errors without a ``[N,K,D]`` tensor."""
    assignments: list[torch.Tensor] = []
    errors: list[torch.Tensor] = []
    center_norms = centers.square().sum(dim=1)
    for begin in range(0, samples.shape[0], chunk_size):
        chunk = samples[begin : begin + chunk_size]
        distances = (
            chunk.square().sum(dim=1, keepdim=True)
            + center_norms.unsqueeze(0)
            - 2.0 * chunk @ centers.transpose(0, 1)
        ).clamp_min_(0.0)
        nearest_error, nearest = distances.min(dim=1)
        assignments.append(nearest)
        errors.append(nearest_error)
    return torch.cat(assignments), torch.cat(errors)


def _kmeans_plus_plus(
    samples: torch.Tensor,
    num_clusters: int,
    chunk_size: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Choose k-means++ seeds using an explicit CPU generator for indices."""
    first = int(torch.randint(samples.shape[0], (1,), generator=generator).item())
    selected = [first]
    centers = [samples[first]]
    min_errors = (samples - samples[first]).square().sum(dim=1)
    for _ in range(1, num_clusters):
        total = float(min_errors.sum().item())
        if total > 0.0:
            candidate = int(
                torch.multinomial(min_errors.detach().cpu(), 1, generator=generator).item()
            )
        else:
            available = [index for index in range(samples.shape[0]) if index not in selected]
            if not available:
                raise RuntimeError("k-means++ ran out of unique sample indices")
            candidate = available[
                int(torch.randint(len(available), (1,), generator=generator).item())
            ]
        if candidate in selected:
            available = [index for index in range(samples.shape[0]) if index not in selected]
            if available:
                candidate = available[
                    int(torch.randint(len(available), (1,), generator=generator).item())
                ]
        selected.append(candidate)
        center = samples[candidate]
        centers.append(center)
        min_errors = torch.minimum(min_errors, (samples - center).square().sum(dim=1))
    return torch.stack(centers).contiguous()


def _lloyd_update(
    samples: torch.Tensor,
    assignments: torch.LongTensor,
    errors: torch.Tensor,
    centers: torch.Tensor,
    num_clusters: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Update centre means and deterministically reseed every empty cluster."""
    counts = torch.bincount(assignments, minlength=num_clusters).to(dtype=torch.float32)
    sums = torch.zeros_like(centers)
    sums.index_add_(0, assignments, samples)
    updated = centers.clone()
    nonempty = counts > 0
    updated[nonempty] = sums[nonempty] / counts[nonempty, None]
    empty_ids = torch.nonzero(~nonempty, as_tuple=False).flatten()
    if empty_ids.numel():
        # A stable sort makes ties reproducible.  Each empty row receives a
        # different source index when enough samples exist.
        ranked = torch.argsort(errors, descending=True, stable=True)
        used: set[int] = set()
        rank_position = 0
        for cluster_id in empty_ids.tolist():
            while rank_position < ranked.numel() and int(ranked[rank_position]) in used:
                rank_position += 1
            if rank_position >= ranked.numel():
                break
            sample_id = int(ranked[rank_position])
            rank_position += 1
            used.add(sample_id)
            updated[cluster_id] = samples[sample_id]
            counts[cluster_id] = 1.0
    return updated, counts.to(dtype=torch.long), int(empty_ids.numel())


def run_deterministic_kmeans(
    samples: torch.Tensor,
    num_clusters: int,
    iterations: int,
    chunk_size: int,
    seed: int,
) -> KMeansResult:
    """Cluster float32 samples with chunked deterministic k-means++/Lloyd updates."""
    _validate_samples(samples, num_clusters)
    _validate_controls(iterations, chunk_size, seed)
    source = samples.detach().contiguous()
    generator = _cpu_generator(seed)
    centers = _kmeans_plus_plus(source, num_clusters, chunk_size, generator)
    inertia_history: list[float] = []
    empty_history: list[int] = []
    previous_assignments: torch.LongTensor | None = None
    converged = False
    assignments: torch.LongTensor
    counts: torch.Tensor
    for _ in range(iterations):
        assignments, errors = _chunked_assign(source, centers, chunk_size)
        inertia_history.append(float(errors.sum().item()))
        updated, counts, empty_count = _lloyd_update(
            source, assignments, errors, centers, num_clusters
        )
        empty_history.append(empty_count)
        if previous_assignments is not None and torch.equal(assignments, previous_assignments):
            centers = updated
            converged = True
            break
        previous_assignments = assignments
        centers = updated
    assignments, errors = _chunked_assign(source, centers, chunk_size)
    counts = torch.bincount(assignments, minlength=num_clusters).to(dtype=torch.long)
    if not bool(torch.isfinite(centers).all()):
        raise RuntimeError("deterministic k-means produced non-finite centres")
    return KMeansResult(
        centers=centers.contiguous(),
        counts=counts.contiguous(),
        assignments=assignments.contiguous(),
        inertia_history=tuple(inertia_history),
        empty_cluster_count_history=tuple(empty_history),
        converged=converged,
    )


def run_reference_kmeans_small(
    samples: torch.Tensor,
    num_clusters: int,
    iterations: int,
    seed: int,
) -> KMeansResult:
    """Reference k-means for tests; unlike production it uses one dense distance matrix."""
    _validate_samples(samples, num_clusters)
    _validate_controls(iterations, max(1, samples.shape[0]), seed)
    return run_deterministic_kmeans(
        samples,
        num_clusters,
        iterations=iterations,
        chunk_size=samples.shape[0],
        seed=seed,
    )


def deterministic_reservoir(
    feature_batches: Iterable[torch.Tensor],
    *,
    sample_count: int,
    seed: int,
) -> torch.Tensor:
    """Collect at most ``sample_count`` rows with deterministic reservoir sampling."""
    if type(sample_count) is not int or sample_count <= 0:
        raise ValueError("sample_count must be a positive int")
    generator = _cpu_generator(seed)
    reservoir: torch.Tensor | None = None
    seen = 0
    dimension: int | None = None
    for batch in feature_batches:
        if not isinstance(batch, torch.Tensor) or batch.ndim != 2 or batch.dtype != torch.float32:
            raise ValueError("feature batches must be rank-2 float32 tensors")
        if not bool(torch.isfinite(batch).all()):
            raise ValueError("feature batches must be finite")
        if dimension is None:
            dimension = batch.shape[1]
            reservoir = torch.empty((sample_count, dimension), dtype=torch.float32)
        elif batch.shape[1] != dimension:
            raise ValueError("feature batches must use one embedding dimension")
        for row in batch.cpu():
            if seen < sample_count:
                assert reservoir is not None
                reservoir[seen] = row
            else:
                replacement = int(torch.randint(seen + 1, (1,), generator=generator).item())
                if replacement < sample_count:
                    assert reservoir is not None
                    reservoir[replacement] = row
            seen += 1
    if reservoir is None or seen == 0:
        raise ValueError("feature_batches must contain at least one residual")
    return reservoir[: min(seen, sample_count)].contiguous()


__all__ = [
    "KMeansResult",
    "deterministic_reservoir",
    "run_deterministic_kmeans",
    "run_reference_kmeans_small",
]
