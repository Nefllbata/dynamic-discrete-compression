"""Reconstruction-gradient contracts for the hierarchical adaptive VQ path."""

from __future__ import annotations

import torch

from models.adaptive_cfrvq import AdaptiveCFRVQ


def _has_finite_nonzero_gradient(module: torch.nn.Module) -> bool:
    """Return whether at least one trainable parameter has a useful gradient."""
    return any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and bool(parameter.grad.abs().max() > 0)
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def test_full_reconstruction_gradient_reaches_the_complete_coarse_path() -> None:
    """Full residual reconstruction must not cancel the coarse base gradient."""
    torch.manual_seed(7)
    model = AdaptiveCFRVQ(
        embedding_dim=128,
        coarse_codebook_size=8,
        fine_codebook_size=8,
        gate_initial_rate=0.5,
    )
    model.train()
    images = torch.rand(1, 3, 128, 128)

    full = model(images, gate_mode="full")
    assert full.reconstruction.shape == (1, 3, 128, 128)
    assert full.coarse_indices.shape == (1, 8, 8)
    assert full.fine_indices_dense.shape == (1, 16, 16)
    assert torch.equal(full.token_count, torch.tensor([320]))

    full.reconstruction.mean().backward()

    assert _has_finite_nonzero_gradient(model.coarse_upsampler)
    assert _has_finite_nonzero_gradient(model.coarse_head)
    assert _has_finite_nonzero_gradient(model.encoder)
    assert _has_finite_nonzero_gradient(model.decoder)


def test_dynamic_gate_retains_a_finite_nonzero_reconstruction_gradient() -> None:
    """The residual fix preserves the hard-sigmoid STE route to gate parameters."""
    torch.manual_seed(11)
    model = AdaptiveCFRVQ(
        embedding_dim=128,
        coarse_codebook_size=8,
        fine_codebook_size=8,
        gate_initial_rate=0.5,
    )
    model.train()
    images = torch.rand(1, 3, 128, 128)

    coarse = model(images, gate_mode="coarse")
    full = model(images, gate_mode="full")
    dynamic = model(images, gate_mode="dynamic")

    assert torch.equal(coarse.token_count, torch.tensor([64]))
    assert torch.equal(full.token_count, torch.tensor([320]))
    assert dynamic.token_count.shape == (1,)
    assert torch.all((64 <= dynamic.token_count) & (dynamic.token_count <= 320))

    dynamic.reconstruction.mean().backward()

    assert _has_finite_nonzero_gradient(model.gate)
