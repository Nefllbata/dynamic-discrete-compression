"""The fixed 128px RGB-image encoder for the VQ-VAE baseline."""

from __future__ import annotations

import torch
from torch import nn

from .blocks import ConvNormSiLU, ResBlock


def _validate_embedding_dim(embedding_dim: int) -> None:
    """Require an embedding width compatible with 32-group residual blocks."""
    if type(embedding_dim) is not int or embedding_dim <= 0 or embedding_dim % 32 != 0:
        raise ValueError("embedding_dim must be a positive integer divisible by 32")


class Encoder(nn.Module):
    """Map a 128-by-128 RGB image to a 16-by-16 latent feature map."""

    def __init__(self, embedding_dim: int = 128) -> None:
        """Initialize the exact three-stage downsampling convolutional encoder."""
        super().__init__()
        _validate_embedding_dim(embedding_dim)
        self.embedding_dim: int = embedding_dim

        self.stem: nn.Conv2d = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.stem_norm: nn.GroupNorm = nn.GroupNorm(32, 64)
        self.stem_activation: nn.SiLU = nn.SiLU()
        self.stem_block: ResBlock = ResBlock(64)

        self.down1: ConvNormSiLU = ConvNormSiLU(64, 96, kernel_size=4, stride=2, padding=1)
        self.down1_block: ResBlock = ResBlock(96)
        self.down2: ConvNormSiLU = ConvNormSiLU(96, 128, kernel_size=4, stride=2, padding=1)
        self.down2_block: ResBlock = ResBlock(128)
        self.down3: ConvNormSiLU = ConvNormSiLU(128, 192, kernel_size=4, stride=2, padding=1)
        self.down3_blocks: nn.Sequential = nn.Sequential(ResBlock(192), ResBlock(192))
        self.projection: nn.Conv2d = nn.Conv2d(192, embedding_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a validated RGB batch into ``[B, embedding_dim, 16, 16]`` latents."""
        x = self.stem_block(self.stem_activation(self.stem_norm(self.stem(x))))
        x = self.down1_block(self.down1(x))
        x = self.down2_block(self.down2(x))
        x = self.down3_blocks(self.down3(x))
        return self.projection(x)


__all__ = ["Encoder"]
