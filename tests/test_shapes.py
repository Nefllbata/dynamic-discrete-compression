"""Public shape and validation contracts for the fixed VQ-VAE."""

from __future__ import annotations

import pytest
import torch

from models.vqvae import FixedVQVAE, FixedVQOutput
from utils.config import load_config


def test_fixed_vqvae_has_exact_image_and_token_shapes() -> None:
    """Reconstruct 128px RGB images and emit exactly a 16 by 16 token grid."""
    model: FixedVQVAE = FixedVQVAE().cpu()
    model.eval()
    images: torch.Tensor = torch.rand(2, 3, 128, 128)

    output: FixedVQOutput = model(images)

    assert isinstance(output, FixedVQOutput)
    assert output.reconstruction.shape == (2, 3, 128, 128)
    assert output.indices.shape == (2, 16, 16)
    assert output.indices.dtype == torch.long
    assert int(output.indices.min()) >= 0
    assert int(output.indices.max()) <= 511
    assert float(output.reconstruction.min()) >= 0.0
    assert float(output.reconstruction.max()) <= 1.0


def test_fixed_vqvae_rejects_invalid_image_shapes() -> None:
    """Explain rank, channel-count, and downsampling-factor input violations."""
    model: FixedVQVAE = FixedVQVAE()
    rank_three_image: torch.Tensor = torch.rand(3, 128, 128)
    one_channel_image: torch.Tensor = torch.rand(2, 1, 128, 128)
    non_divisible_image: torch.Tensor = torch.rand(2, 3, 130, 128)

    with pytest.raises(ValueError, match="four-dimensional"):
        model(rank_three_image)
    with pytest.raises(ValueError, match="3 channels"):
        model(one_channel_image)
    with pytest.raises(ValueError, match="divisible by 8"):
        model(non_divisible_image)


def test_fixed_vqvae_total_loss_backpropagates_to_encoder_stem() -> None:
    """Keep the reconstruction-plus-commitment objective differentiable to the stem."""
    model: FixedVQVAE = FixedVQVAE().cpu()
    model.train()
    images: torch.Tensor = torch.rand(2, 3, 128, 128)

    output: FixedVQOutput = model(images)
    total_loss: torch.Tensor = output.reconstruction.mean() + output.commitment_loss
    total_loss.backward()

    gradient: torch.Tensor | None = model.encoder.stem.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()


def test_decode_indices_reconstructs_without_calling_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decode a token grid through lookup and decoder only, never the encoder."""
    model: FixedVQVAE = FixedVQVAE().cpu()
    model.eval()
    source: torch.Tensor = torch.rand(2, 3, 128, 128)
    output: FixedVQOutput = model(source)

    def fail_if_called(*args: object, **kwargs: object) -> torch.Tensor:
        """Make any accidental encoder use immediately visible to the test."""
        raise AssertionError("decode_indices must not call the encoder")

    monkeypatch.setattr(model.encoder, "forward", fail_if_called)
    reconstruction: torch.Tensor = model.decode_indices(output.indices)

    assert reconstruction.shape == (2, 3, 128, 128)


@pytest.mark.parametrize(
    ("indices", "message"),
    (
        (torch.full((2, 16, 16), 512, dtype=torch.long), "codebook range"),
        (torch.full((2, 16, 16), -1, dtype=torch.long), "codebook range"),
        (torch.zeros((2, 16, 16), dtype=torch.int32), "torch.long"),
        (torch.zeros((2, 1, 16, 16), dtype=torch.long), "rank 3"),
        (torch.zeros((2, 15, 16), dtype=torch.long), "16, 16"),
    ),
)
def test_decode_indices_rejects_invalid_token_grids(
    indices: torch.Tensor,
    message: str,
) -> None:
    """Reject invalid codebook IDs, dtypes, ranks, and fixed token-grid geometry."""
    model: FixedVQVAE = FixedVQVAE().cpu()

    with pytest.raises(ValueError, match=message):
        model.decode_indices(indices)


def test_decode_indices_rejects_indices_on_a_different_device() -> None:
    """Reject a meta-device token grid before reductions or embedding lookup run."""
    model: FixedVQVAE = FixedVQVAE().cpu()
    try:
        meta_indices: torch.Tensor = torch.zeros(
            (2, 16, 16),
            dtype=torch.long,
            device="meta",
        )
    except (NotImplementedError, RuntimeError):
        pytest.skip("the installed PyTorch build does not support meta tensors")

    with pytest.raises(ValueError, match="device"):
        model.decode_indices(meta_indices)


def test_fixed_vqvae_rejects_divisible_but_nonfixed_image_size() -> None:
    """Reject sizes that downsample cleanly but violate the 128px fixed contract."""
    model: FixedVQVAE = FixedVQVAE().cpu()
    smaller_image: torch.Tensor = torch.rand(2, 3, 64, 64)

    with pytest.raises(ValueError) as error:
        model(smaller_image)

    assert "(128, 128)" in str(error.value) or "fixed size" in str(error.value)


def test_fixed_vqvae_rejects_nonfloating_images() -> None:
    """Reject integer image tensors before they reach convolution layers."""
    model: FixedVQVAE = FixedVQVAE().cpu()
    integer_image: torch.Tensor = torch.zeros(2, 3, 128, 128, dtype=torch.uint8)

    with pytest.raises(ValueError, match="floating"):
        model(integer_image)


def test_fixed_vqvae_rejects_images_with_mismatched_parameter_dtype() -> None:
    """Explain FP64 input rejection when the default model parameters are FP32."""
    model: FixedVQVAE = FixedVQVAE().cpu()
    double_image: torch.Tensor = torch.rand(2, 3, 128, 128, dtype=torch.float64)

    with pytest.raises(ValueError, match="dtype"):
        model(double_image)


def test_fixed_vq_config_preserves_all_model_settings() -> None:
    """Keep the public config loader compatible with every fixed-model setting."""
    config: dict[str, object] = load_config("configs/fixed_vq.yaml")

    assert config["model"] == {
        "name": "fixed_vq",
        "embedding_dim": 128,
        "codebook_size": 512,
        "ema_decay": 0.99,
        "commitment_beta": 0.25,
        "dead_code_threshold": 1.0,
    }
