"""Convolutional building blocks for the fixed VQ-VAE."""

from __future__ import annotations

import torch
from torch import nn


_GROUP_COUNT = 32


def _validate_grouped_channels(channels: int, argument_name: str) -> None:
    """Ensure a channel count can use the model's fixed 32-group normalization."""
    if type(channels) is not int or channels <= 0 or channels % _GROUP_COUNT != 0:
        raise ValueError(
            f"{argument_name} must be a positive integer divisible by {_GROUP_COUNT}"
        )


class ConvNormSiLU(nn.Sequential):
    """Apply a convolution followed by 32-group normalization and SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        """Initialize the convolution, normalization, and activation sequence."""
        _validate_grouped_channels(out_channels, "out_channels")
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            ),
            nn.GroupNorm(_GROUP_COUNT, out_channels),
            nn.SiLU(),
        )


class ResBlock(nn.Module):
    """Preserve spatial shape with two 3-by-3 Conv–GN–SiLU layers and a skip."""

    def __init__(self, channels: int) -> None:
        """Initialize an identity-residual block for the supplied channel count."""
        super().__init__()
        _validate_grouped_channels(channels, "channels")
        self.conv1: nn.Conv2d = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm1: nn.GroupNorm = nn.GroupNorm(_GROUP_COUNT, channels)
        self.activation1: nn.SiLU = nn.SiLU()
        self.conv2: nn.Conv2d = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2: nn.GroupNorm = nn.GroupNorm(_GROUP_COUNT, channels)
        self.activation2: nn.SiLU = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform ``x`` while adding its unchanged identity residual."""
        residual: torch.Tensor = x
        x = self.activation1(self.norm1(self.conv1(x)))
        x = self.activation2(self.norm2(self.conv2(x)))
        return residual + x


__all__ = ["ConvNormSiLU", "ResBlock"]
