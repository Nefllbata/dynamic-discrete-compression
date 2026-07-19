"""Composition of the fixed convolutional VQ-VAE baseline."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from quantizers.ema_vq import EMAVectorQuantizer, QuantizerOutput

from .decoder import Decoder
from .encoder import Encoder


_IMAGE_SIZE = (128, 128)
_TOKEN_GRID_SIZE = (16, 16)


@dataclass
class FixedVQOutput:
    """Outputs from a fixed VQ-VAE forward pass.

    Attributes:
        reconstruction: Sigmoid-bounded RGB reconstruction with shape ``[B, 3, 128, 128]``.
        indices: Long codebook IDs with shape ``[B, 16, 16]``.
        commitment_loss: Scalar encoder commitment penalty from the quantizer.
        perplexity: Scalar empirical codebook perplexity.
        usage: Per-code normalized assignment frequencies.
    """

    reconstruction: torch.Tensor
    indices: torch.LongTensor
    commitment_loss: torch.Tensor
    perplexity: torch.Tensor
    usage: torch.Tensor


class FixedVQVAE(nn.Module):
    """Encode, EMA-quantize, and reconstruct only 128-by-128 RGB images."""

    def __init__(
        self,
        embedding_dim: int = 128,
        codebook_size: int = 512,
        ema_decay: float = 0.99,
        commitment_beta: float = 0.25,
        dead_code_threshold: float = 1.0,
        reset_dead_codes: bool = False,
    ) -> None:
        """Initialize the fixed encoder, EMA codebook, and fixed decoder.

        Args:
            embedding_dim: Latent channel width, divisible by 32 for GroupNorm.
            codebook_size: Number of vector-quantization entries.
            ema_decay: Quantizer EMA decay rate.
            commitment_beta: Multiplier for the encoder commitment loss.
            dead_code_threshold: EMA count threshold used for dead-code reporting.
            reset_dead_codes: Whether quantizer training updates reset dead entries.

        Raises:
            ValueError: If ``embedding_dim`` cannot be used by 32-group residual blocks.
        """
        super().__init__()
        if (
            type(embedding_dim) is not int
            or embedding_dim <= 0
            or embedding_dim % 32 != 0
        ):
            raise ValueError("embedding_dim must be a positive integer divisible by 32")

        self.embedding_dim: int = embedding_dim
        self.codebook_size: int = codebook_size
        self.encoder: Encoder = Encoder(embedding_dim=embedding_dim)
        self.quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
            codebook_size=codebook_size,
            embedding_dim=embedding_dim,
            decay=ema_decay,
            commitment_beta=commitment_beta,
            dead_code_threshold=dead_code_threshold,
            reset_dead_codes=reset_dead_codes,
        )
        self.decoder: Decoder = Decoder(embedding_dim=embedding_dim)

    def forward(self, x: torch.Tensor) -> FixedVQOutput:
        """Reconstruct a valid fixed-size RGB batch and return its codebook statistics.

        Args:
            x: Floating ``[B, 3, 128, 128]`` image tensor.

        Returns:
            A reconstruction, discrete token grid, and quantizer statistics.

        Raises:
            ValueError: If ``x`` is not a floating fixed-size RGB NCHW tensor.
        """
        self._validate_image(x)
        latent: torch.Tensor = self.encoder(x)
        quantizer_output: QuantizerOutput = self.quantizer(latent)
        reconstruction: torch.Tensor = self.decoder(quantizer_output.quantized)
        return FixedVQOutput(
            reconstruction=reconstruction,
            indices=quantizer_output.indices,
            commitment_loss=quantizer_output.commitment_loss,
            perplexity=quantizer_output.perplexity,
            usage=quantizer_output.usage,
        )

    def decode_indices(self, indices: torch.LongTensor) -> torch.Tensor:
        """Decode one fixed 16-by-16 long token grid without running the encoder.

        Args:
            indices: In-range ``torch.long`` codebook IDs with shape ``[B, 16, 16]``.

        Returns:
            A sigmoid-bounded RGB tensor with shape ``[B, 3, 128, 128]``.

        Raises:
            ValueError: If dtype, rank, spatial shape, or codebook range is invalid.
        """
        if not isinstance(indices, torch.Tensor) or indices.dtype != torch.long:
            raise ValueError("indices must be a torch.long tensor")
        if indices.ndim != 3:
            raise ValueError("indices must have rank 3 and shape [B, 16, 16]")
        if tuple(indices.shape[1:]) != _TOKEN_GRID_SIZE:
            raise ValueError("indices must have spatial shape (16, 16)")
        expected_device: torch.device = self.quantizer.embedding.weight.device
        if indices.device != expected_device:
            raise ValueError(
                "indices device must match the quantizer codebook device "
                f"({expected_device}), got {indices.device}"
            )
        if indices.numel() and (
            int(indices.min()) < 0 or int(indices.max()) >= self.codebook_size
        ):
            raise ValueError("indices are outside the codebook range")

        quantized: torch.Tensor = self.quantizer.lookup(indices)
        return self.decoder(quantized)

    def _validate_image(self, x: torch.Tensor) -> None:
        """Validate the strict floating NCHW image contract before convolution."""
        if not isinstance(x, torch.Tensor) or x.ndim != 4:
            raise ValueError("x must be a four-dimensional NCHW tensor")
        if x.shape[1] != 3:
            raise ValueError("x must have 3 channels")
        if not x.is_floating_point():
            raise ValueError("x must have a floating-point dtype")
        height, width = x.shape[-2:]
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError("image height and width must be divisible by 8")
        if (height, width) != _IMAGE_SIZE:
            raise ValueError("fixed model requires image size (128, 128)")
        expected_weight: torch.Tensor = self.encoder.stem.weight
        if x.dtype != expected_weight.dtype:
            raise ValueError(
                "x dtype must match the encoder stem parameter dtype "
                f"({expected_weight.dtype}), got {x.dtype}"
            )
        if x.device != expected_weight.device:
            raise ValueError(
                "x device must match the encoder stem parameter device "
                f"({expected_weight.device}), got {x.device}"
            )


__all__ = ["FixedVQVAE", "FixedVQOutput"]
