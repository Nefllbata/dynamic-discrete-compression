"""CPU contracts for the minimal CA-CFRVQ adaptive baseline."""

from __future__ import annotations

import pytest
import torch

from models.adaptive_cfrvq import AdaptiveCFRVQ, AdaptiveOutput
from quantizers.masked_ema_vq import MaskedEMAVectorQuantizer
from train import build_model
from utils.config import load_config


def test_adaptive_output_has_exact_hierarchical_shapes_and_ranges() -> None:
    """Full fine mode returns a 64-token coarse grid and dense 256-token residual grid."""
    model = AdaptiveCFRVQ().cpu().eval()

    output = model(torch.rand(2, 3, 128, 128), gate_mode="full")

    assert isinstance(output, AdaptiveOutput)
    assert output.reconstruction.shape == (2, 3, 128, 128)
    assert output.coarse_indices.shape == (2, 8, 8)
    assert output.fine_indices_dense.shape == (2, 16, 16)
    assert output.group_mask.shape == (2, 1, 8, 8)
    assert output.gate_probs.shape == (2, 1, 8, 8)
    assert output.token_count.shape == (2,)
    assert output.token_count.dtype == torch.long
    assert torch.equal(output.token_count, torch.full((2,), 320, dtype=torch.long))
    assert int(output.coarse_indices.min()) >= 0
    assert int(output.coarse_indices.max()) < 512
    assert int(output.fine_indices_dense.min()) >= 0
    assert int(output.fine_indices_dense.max()) < 512
    assert torch.isfinite(output.commitment_loss)
    assert torch.isfinite(output.coarse_perplexity)
    assert torch.isfinite(output.fine_perplexity)
    assert float(output.reconstruction.min()) >= 0.0
    assert float(output.reconstruction.max()) <= 1.0


def test_dynamic_gate_is_binary_in_forward_and_receives_finite_gradient() -> None:
    """The dynamic mask uses a hard forward STE while reconstruction reaches gate weights."""
    model = AdaptiveCFRVQ(gate_initial_rate=0.5).cpu().train()
    output = model(torch.rand(2, 3, 128, 128), gate_mode="dynamic")

    assert set(output.group_mask.detach().unique().tolist()).issubset({0.0, 1.0})
    (output.reconstruction.mean() + output.commitment_loss).backward()

    gradient = model.gate.output.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert bool(torch.any(gradient != 0))


def test_eval_mode_does_not_update_either_ema_codebook() -> None:
    """Coarse and fine EMA statistics remain frozen for adaptive inference."""
    model = AdaptiveCFRVQ().cpu()
    model.train()
    _ = model(torch.rand(1, 3, 128, 128), gate_mode="full")
    model.eval()
    coarse_counts = model.coarse_quantizer.ema_cluster_size.detach().clone()
    coarse_embed = model.coarse_quantizer.ema_embed.detach().clone()
    fine_counts = model.fine_quantizer.ema_cluster_size.detach().clone()
    fine_embed = model.fine_quantizer.ema_embed.detach().clone()

    _ = model(torch.rand(1, 3, 128, 128), gate_mode="full")

    assert torch.equal(model.coarse_quantizer.ema_cluster_size, coarse_counts)
    assert torch.equal(model.coarse_quantizer.ema_embed, coarse_embed)
    assert torch.equal(model.fine_quantizer.ema_cluster_size, fine_counts)
    assert torch.equal(model.fine_quantizer.ema_embed, fine_embed)


def test_masked_fine_quantizer_empty_mask_is_finite_and_does_not_update() -> None:
    """A fully inactive residual grid has zero finite commitment without EMA mutation."""
    quantizer = MaskedEMAVectorQuantizer(codebook_size=8, embedding_dim=4).train()
    counts = quantizer.ema_cluster_size.detach().clone()
    embeds = quantizer.ema_embed.detach().clone()

    output = quantizer(
        torch.randn(2, 4, 16, 16),
        mask=torch.zeros(2, 1, 16, 16, dtype=torch.bool),
    )

    assert output.commitment_loss.item() == pytest.approx(0.0)
    assert torch.isfinite(output.commitment_loss)
    assert torch.isfinite(output.perplexity)
    assert torch.equal(quantizer.ema_cluster_size, counts)
    assert torch.equal(quantizer.ema_embed, embeds)


def test_dynamic_config_builds_the_registered_adaptive_model() -> None:
    """The public model registry recognizes the minimal dynamic configuration."""
    config = load_config("configs/dynamic_cfrvq_r050.yaml")

    model = build_model(config)

    assert isinstance(model, AdaptiveCFRVQ)
    assert model.embedding_dim == 128
    assert model.coarse_codebook_size == 512
    assert model.fine_codebook_size == 512
