"""The fixed latent-to-RGB decoder for the VQ-VAE baseline."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional

from .blocks import ConvNormSiLU, ResBlock


def _validate_embedding_dim(embedding_dim: int) -> None:
    """Require an embedding width compatible with 32-group residual blocks."""
    if type(embedding_dim) is not int or embedding_dim <= 0 or embedding_dim % 32 != 0:
        raise ValueError("embedding_dim must be a positive integer divisible by 32")


class Decoder(nn.Module):
    """Map a 16-by-16 quantized latent grid back to a 128px RGB image."""

    def __init__(self, embedding_dim: int = 128) -> None:
        """Initialize residual processing and three nearest-neighbor upsampling stages."""
        super().__init__()
        _validate_embedding_dim(embedding_dim)
        self.embedding_dim: int = embedding_dim
        self.blocks: nn.Sequential = nn.Sequential(
            ResBlock(embedding_dim),
            ResBlock(embedding_dim),
        )
        self.up1: ConvNormSiLU = ConvNormSiLU(embedding_dim, 128, kernel_size=3, padding=1)
        self.up2: ConvNormSiLU = ConvNormSiLU(128, 96, kernel_size=3, padding=1)
        self.up3: ConvNormSiLU = ConvNormSiLU(96, 64, kernel_size=3, padding=1)
        self.output: nn.Conv2d = nn.Conv2d(64, 3, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode a latent tensor into a sigmoid-bounded RGB reconstruction."""
        z = self.blocks(z)
        z = functional.interpolate(z, scale_factor=2, mode="nearest")
        z = self.up1(z)
        z = functional.interpolate(z, scale_factor=2, mode="nearest")
        z = self.up2(z)
        z = functional.interpolate(z, scale_factor=2, mode="nearest")
        z = self.up3(z)
        return torch.sigmoid(self.output(z))


__all__ = ["Decoder"]
