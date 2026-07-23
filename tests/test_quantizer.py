"""Public contracts for fixed-size EMA vector quantization."""

from __future__ import annotations

import pytest
import torch

from quantizers.ema_vq import EMAVectorQuantizer, QuantizerOutput


def test_quantizer_returns_nchw_codes_and_token_grid() -> None:
    """Quantize NCHW latents into bounded long token indices and finite statistics."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=512,
        embedding_dim=128,
    )
    latents: torch.Tensor = torch.randn(2, 128, 16, 16)

    output: QuantizerOutput = quantizer(latents)

    assert isinstance(output, QuantizerOutput)
    assert output.quantized.shape == (2, 128, 16, 16)
    assert output.indices.shape == (2, 16, 16)
    assert output.indices.dtype == torch.long
    assert int(output.indices.min()) >= 0
    assert int(output.indices.max()) <= 511
    assert output.usage.shape == (512,)
    assert torch.isfinite(output.commitment_loss)
    assert torch.isfinite(output.perplexity)


def test_empty_mask_is_finite_and_does_not_update_ema() -> None:
    """Keep EMA state unchanged and report zero finite losses for no valid tokens."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=8,
        embedding_dim=4,
    )
    quantizer.train()
    before_counts: torch.Tensor = quantizer.ema_cluster_size.detach().clone()
    before_embed: torch.Tensor = quantizer.ema_embed.detach().clone()
    latents: torch.Tensor = torch.randn(2, 4, 3, 3)
    empty_mask: torch.Tensor = torch.zeros(2, 1, 3, 3)

    output: QuantizerOutput = quantizer(latents, mask=empty_mask)

    assert torch.isfinite(output.commitment_loss)
    assert torch.isfinite(output.perplexity)
    assert output.commitment_loss.item() == pytest.approx(0.0)
    assert output.perplexity.item() == pytest.approx(0.0)
    assert torch.equal(quantizer.ema_cluster_size, before_counts)
    assert torch.equal(quantizer.ema_embed, before_embed)


def test_empty_mask_large_fp16_latents_have_finite_zero_commitment() -> None:
    """Avoid FP16 reduction overflow while retaining a zero-gradient loss connection."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=2,
        embedding_dim=1,
    )
    quantizer.train()
    before_counts: torch.Tensor = quantizer.ema_cluster_size.detach().clone()
    before_embed: torch.Tensor = quantizer.ema_embed.detach().clone()
    before_weight: torch.Tensor = quantizer.embedding.weight.detach().clone()
    latents: torch.Tensor = torch.ones(
        (256, 1, 16, 16),
        dtype=torch.float16,
        requires_grad=True,
    )
    empty_mask: torch.Tensor = torch.zeros(256, 1, 16, 16, dtype=torch.bool)

    output: QuantizerOutput = quantizer(latents, mask=empty_mask)
    output.commitment_loss.backward()

    assert output.commitment_loss.ndim == 0
    assert torch.isfinite(output.commitment_loss)
    assert output.commitment_loss.item() == pytest.approx(0.0)
    assert latents.grad is not None
    assert torch.isfinite(latents.grad).all()
    torch.testing.assert_close(latents.grad, torch.zeros_like(latents))
    assert torch.equal(quantizer.ema_cluster_size, before_counts)
    assert torch.equal(quantizer.ema_embed, before_embed)
    assert torch.equal(quantizer.embedding.weight, before_weight)


def test_large_fp16_valid_batch_uses_stable_float32_usage_statistics() -> None:
    """Keep usage and perplexity finite when FP16 assignment counts exceed its range."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=2,
        embedding_dim=1,
    )
    quantizer.eval()
    with torch.no_grad():
        quantizer.embedding.weight.copy_(torch.tensor([[0.0], [0.0]]))
    latents: torch.Tensor = torch.ones((256, 1, 16, 16), dtype=torch.float16)

    output: QuantizerOutput = quantizer(latents)

    assert output.usage.dtype == torch.float32
    assert torch.isfinite(output.usage).all()
    torch.testing.assert_close(output.usage.sum(), torch.ones((), dtype=torch.float32))
    torch.testing.assert_close(output.usage, torch.tensor([1.0, 0.0]))
    assert torch.isfinite(output.perplexity)
    torch.testing.assert_close(output.perplexity, torch.ones((), dtype=torch.float32))


def test_valid_fp16_commitment_uses_finite_float32_residual_statistics() -> None:
    """Compute large valid FP16 reconstruction residuals without square overflow."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=2,
        embedding_dim=1,
    )
    quantizer.eval()
    with torch.no_grad():
        quantizer.embedding.weight.zero_()
    latents: torch.Tensor = torch.full(
        (1, 1, 1, 1),
        300.0,
        dtype=torch.float16,
        requires_grad=True,
    )

    output: QuantizerOutput = quantizer(latents)
    output.commitment_loss.backward()

    assert output.commitment_loss.ndim == 0
    assert output.commitment_loss.dtype == torch.float32
    assert torch.isfinite(output.commitment_loss)
    assert latents.grad is not None
    assert torch.isfinite(latents.grad).all()


def test_half_quantizer_keeps_ema_buffers_float32_for_large_training_batch() -> None:
    """Preserve finite FP32 EMA statistics when a quantizer is converted to half."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=2,
        embedding_dim=1,
        decay=0.0,
    ).half()
    quantizer.train()
    latents: torch.Tensor = torch.ones((256, 1, 16, 16), dtype=torch.float16)

    output: QuantizerOutput = quantizer(latents)

    assert quantizer.ema_cluster_size.dtype == torch.float32
    assert quantizer.ema_embed.dtype == torch.float32
    assert torch.isfinite(quantizer.ema_cluster_size).all()
    assert torch.isfinite(quantizer.ema_embed).all()
    assert torch.isfinite(quantizer.embedding.weight).all()
    assert torch.isfinite(output.usage).all()
    assert torch.isfinite(output.perplexity)
    state_dict: dict[str, torch.Tensor] = quantizer.state_dict()
    assert state_dict["ema_cluster_size"].dtype == torch.float32
    assert state_dict["ema_embed"].dtype == torch.float32


def test_quantizer_output_fields_and_default_controls_are_exact() -> None:
    """Keep the public result schema and baseline EMA controls fixed."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer()

    assert tuple(QuantizerOutput.__dataclass_fields__) == (
        "quantized",
        "indices",
        "commitment_loss",
        "perplexity",
        "usage",
    )
    assert quantizer.codebook_size == 512
    assert quantizer.embedding_dim == 128
    assert quantizer.decay == pytest.approx(0.99)
    assert quantizer.epsilon == pytest.approx(1e-5)
    assert quantizer.commitment_beta == pytest.approx(0.25)
    assert quantizer.dead_code_threshold == pytest.approx(1.0)
    assert quantizer.reset_dead_codes is False


def test_squared_euclidean_assignment_returns_nearest_raw_code_vectors() -> None:
    """Assign deterministic one-dimensional latents to their nearest codebook rows."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=2,
        embedding_dim=1,
    )
    quantizer.eval()
    with torch.no_grad():
        quantizer.embedding.weight.copy_(torch.tensor([[0.0], [2.0]]))
    latents: torch.Tensor = torch.tensor([[[[0.1, 1.8]]]])

    output: QuantizerOutput = quantizer(latents)

    torch.testing.assert_close(
        output.indices,
        torch.tensor([[[0, 1]]], dtype=torch.long),
    )
    torch.testing.assert_close(
        output.quantized,
        torch.tensor([[[[0.0, 2.0]]]]),
    )


def test_rank_three_mask_limits_all_assignment_statistics_to_valid_positions() -> None:
    """Ignore masked latents for commitment, usage, and perplexity statistics."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=2,
        embedding_dim=1,
    )
    quantizer.eval()
    with torch.no_grad():
        quantizer.embedding.weight.copy_(torch.tensor([[0.0], [2.0]]))
    mask: torch.Tensor = torch.tensor([[[True, False]]])
    first_latents: torch.Tensor = torch.tensor([[[[0.0, 0.2]]]])
    second_latents: torch.Tensor = torch.tensor([[[[0.0, 100.0]]]])

    first_output: QuantizerOutput = quantizer(first_latents, mask=mask)
    second_output: QuantizerOutput = quantizer(second_latents, mask=mask)

    torch.testing.assert_close(first_output.commitment_loss, torch.zeros(()))
    torch.testing.assert_close(first_output.usage, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(first_output.perplexity, torch.ones(()))
    torch.testing.assert_close(first_output.commitment_loss, second_output.commitment_loss)
    torch.testing.assert_close(first_output.usage, second_output.usage)
    torch.testing.assert_close(first_output.perplexity, second_output.perplexity)


def test_dead_code_reset_samples_only_valid_encoder_features() -> None:
    """Never use a masked-out latent when replacing previously dead code vectors."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=4,
        embedding_dim=1,
        decay=0.0,
        dead_code_threshold=1.0,
        reset_dead_codes=True,
    )
    quantizer.train()
    with torch.no_grad():
        quantizer.embedding.weight.zero_()
    latents: torch.Tensor = torch.tensor([[[[1.0, 3.0, 99.0]]]])
    mask: torch.Tensor = torch.tensor([[[True, True, False]]])

    _output: QuantizerOutput = quantizer(latents, mask=mask)

    reset_rows: torch.Tensor = quantizer.embedding.weight[1:, 0]
    assert torch.all((reset_rows == 1.0) | (reset_rows == 3.0))
    assert not torch.any(reset_rows == 99.0)


def test_dead_code_reset_keeps_ema_feature_sums_consistent_with_counts() -> None:
    """Store replacement feature sums, rather than raw features, in EMA state."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=4,
        embedding_dim=1,
        decay=0.0,
        dead_code_threshold=2.0,
        reset_dead_codes=True,
    )
    quantizer.train()
    with torch.no_grad():
        quantizer.embedding.weight.zero_()
    latents: torch.Tensor = torch.full((1, 1, 1, 4), 3.0)

    _output: QuantizerOutput = quantizer(latents)

    reset_rows: torch.Tensor = quantizer.ema_cluster_size == 2.0
    assert bool(reset_rows.any())
    torch.testing.assert_close(
        quantizer.ema_embed[reset_rows],
        quantizer.embedding.weight[reset_rows]
        * quantizer.ema_cluster_size[reset_rows].unsqueeze(1),
    )


def test_nonempty_mask_statistics_are_scalar_and_usage_is_normalized() -> None:
    """Report scalar statistics and a normalized code distribution for valid tokens."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=8,
        embedding_dim=4,
    )
    latents: torch.Tensor = torch.randn(2, 4, 3, 3)
    mask: torch.Tensor = torch.tensor(
        [
            [[[1, 0, 1], [0, 1, 0], [1, 1, 0]]],
            [[[0, 1, 0], [1, 0, 1], [0, 1, 1]]],
        ]
    )

    output: QuantizerOutput = quantizer(latents, mask=mask)

    assert output.commitment_loss.ndim == 0
    assert output.perplexity.ndim == 0
    assert output.usage.shape == (8,)
    torch.testing.assert_close(
        output.usage.sum(),
        torch.ones((), device=output.usage.device, dtype=output.usage.dtype),
    )


def test_eval_forward_does_not_mutate_ema_or_codebook() -> None:
    """Keep EMA buffers and frozen embedding exactly unchanged while evaluating."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=8,
        embedding_dim=4,
    )
    quantizer.eval()
    before_counts: torch.Tensor = quantizer.ema_cluster_size.detach().clone()
    before_embed: torch.Tensor = quantizer.ema_embed.detach().clone()
    before_weight: torch.Tensor = quantizer.embedding.weight.detach().clone()

    _output: QuantizerOutput = quantizer(torch.randn(2, 4, 3, 3))

    assert torch.equal(quantizer.ema_cluster_size, before_counts)
    assert torch.equal(quantizer.ema_embed, before_embed)
    assert torch.equal(quantizer.embedding.weight, before_weight)


def test_train_forward_updates_at_least_one_ema_buffer() -> None:
    """Update EMA state when training receives a nonempty latent batch."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=8,
        embedding_dim=4,
        decay=0.5,
    )
    quantizer.train()
    before_counts: torch.Tensor = quantizer.ema_cluster_size.detach().clone()
    before_embed: torch.Tensor = quantizer.ema_embed.detach().clone()
    generator: torch.Generator = torch.Generator().manual_seed(7)
    latents: torch.Tensor = torch.randn(3, 4, 3, 3, generator=generator)

    _output: QuantizerOutput = quantizer(latents)

    assert not (
        torch.equal(quantizer.ema_cluster_size, before_counts)
        and torch.equal(quantizer.ema_embed, before_embed)
    )


def test_nonbroadcastable_mask_raises_a_clear_value_error() -> None:
    """Reject masks that cannot describe the NCHW latent spatial grid."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=8,
        embedding_dim=4,
    )
    invalid_mask: torch.Tensor = torch.ones(2, 2)

    with pytest.raises(ValueError, match="mask"):
        quantizer(torch.randn(2, 4, 3, 3), mask=invalid_mask)


def test_dead_code_reset_is_opt_in_and_leaves_a_finite_codebook() -> None:
    """Expose dead-code state and reset unused entries only when explicitly enabled."""
    default_quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=8,
        embedding_dim=4,
    )
    assert default_quantizer.reset_dead_codes is False

    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=16,
        embedding_dim=4,
        decay=0.0,
        dead_code_threshold=1.0,
        reset_dead_codes=True,
    )
    quantizer.train()
    generator: torch.Generator = torch.Generator().manual_seed(11)
    latents: torch.Tensor = torch.randn(1, 4, 2, 2, generator=generator)

    _output: QuantizerOutput = quantizer(latents)

    assert torch.isfinite(quantizer.embedding.weight).all()
    assert isinstance(quantizer.dead_code_count, int)
    assert quantizer.dead_code_count >= 0


@pytest.mark.parametrize(
    ("invalid_latents", "message"),
    [
        (torch.randn(2, 4, 3), "NCHW|rank|4"),
        (torch.randn(2, 5, 3, 3), "channel"),
    ],
)
def test_invalid_latent_shapes_raise_clear_value_errors(
    invalid_latents: torch.Tensor,
    message: str,
) -> None:
    """Reject tensors that are not NCHW or do not match the embedding channels."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=8,
        embedding_dim=4,
    )

    with pytest.raises(ValueError, match=message):
        quantizer(invalid_latents)


def test_nonfloating_latents_raise_a_clear_value_error() -> None:
    """Reject integer tensors before nearest-neighbor distance computation."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=8,
        embedding_dim=4,
    )

    with pytest.raises(ValueError, match="floating"):
        quantizer(torch.ones(2, 4, 3, 3, dtype=torch.long))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"codebook_size": 0},
        {"embedding_dim": 0},
        {"decay": 1.0},
        {"epsilon": 0.0},
        {"commitment_beta": 0.0},
        {"dead_code_threshold": -0.1},
        {"reset_dead_codes": 1},
    ],
)
def test_constructor_rejects_invalid_hyperparameters(
    kwargs: dict[str, object],
) -> None:
    """Validate all public EMA-quantizer constructor controls eagerly."""
    with pytest.raises(ValueError):
        EMAVectorQuantizer(**kwargs)


def test_lookup_returns_nchw_code_vectors() -> None:
    """Restore a rank-three token grid to NCHW codebook vectors without an encoder."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=4,
        embedding_dim=3,
    )
    expected_weights: torch.Tensor = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    with torch.no_grad():
        quantizer.embedding.weight.copy_(expected_weights)
    indices: torch.LongTensor = torch.tensor([[[0, 1], [3, 2]]], dtype=torch.long)

    restored: torch.Tensor = quantizer.lookup(indices)

    expected: torch.Tensor = expected_weights[indices].permute(0, 3, 1, 2)
    assert restored.shape == (1, 3, 2, 2)
    torch.testing.assert_close(restored, expected)


@pytest.mark.parametrize(
    "indices",
    [
        torch.zeros(1, 2, 2, dtype=torch.int32),
        torch.zeros(1, 2, dtype=torch.long),
        torch.tensor([[[4]]], dtype=torch.long),
        torch.tensor([[[-1]]], dtype=torch.long),
    ],
)
def test_lookup_rejects_invalid_index_tensors(indices: torch.Tensor) -> None:
    """Reject non-long, non-grid, and out-of-range codebook indices."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=4,
        embedding_dim=3,
    )

    with pytest.raises(ValueError, match="indices"):
        quantizer.lookup(indices)


def test_quantized_tensor_uses_a_straight_through_encoder_gradient() -> None:
    """Pass reconstruction gradients through quantization while keeping codes frozen."""
    quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
        codebook_size=8,
        embedding_dim=4,
    )
    latents: torch.Tensor = torch.randn(1, 4, 2, 2, requires_grad=True)

    output: QuantizerOutput = quantizer(latents)
    output.quantized.sum().backward()

    assert latents.grad is not None
    torch.testing.assert_close(latents.grad, torch.ones_like(latents))
    assert quantizer.embedding.weight.requires_grad is False


def test_straight_through_forward_value_is_bit_exact_codebook_lookup() -> None:
    """Codec decoding needs the forward VQ tensor to equal the serialized code values exactly."""
    quantizer = EMAVectorQuantizer(codebook_size=8, embedding_dim=4).eval()
    latents = torch.randn(2, 4, 3, 3, requires_grad=True)

    output = quantizer(latents)

    assert torch.equal(output.quantized, quantizer.lookup(output.indices))
    output.quantized.sum().backward()
    assert latents.grad is not None
    torch.testing.assert_close(latents.grad, torch.ones_like(latents))
