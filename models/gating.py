"""Convolutional coarse-group gates for CA-CFRVQ."""

from __future__ import annotations

import math
from numbers import Real

import torch
from torch import nn


class GroupGate(nn.Module):
    """Predict one sigmoid probability for each 8-by-8 coarse residual group."""

    def __init__(
        self,
        *,
        initial_rate: float = 0.5,
        temperature: float = 1.0,
        output_weight_std: float = 1e-3,
    ) -> None:
        """Initialize the required 256-to-64-to-1 convolutional gate.

        ``initial_rate`` is deliberately open-interval: saturated sigmoid
        probabilities are unsuitable for the dynamic STE optimization stage.
        """
        super().__init__()
        _validate_positive_real(temperature, "temperature")
        self.conv: nn.Conv2d = nn.Conv2d(256, 64, kernel_size=3, padding=1)
        self.norm: nn.GroupNorm = nn.GroupNorm(8, 64)
        self.activation: nn.SiLU = nn.SiLU()
        self.output: nn.Conv2d = nn.Conv2d(64, 1, kernel_size=1)
        self.register_buffer("temperature", torch.tensor(float(temperature)))
        self.output_weight_std: float = 1e-3
        self.reset_parameters(
            initial_rate=initial_rate,
            output_weight_std=output_weight_std,
        )

    def reset_parameters(
        self,
        initial_rate: float = 0.5,
        output_weight_std: float = 1e-3,
    ) -> None:
        """Reset a non-saturating convolutional gate for a fresh dynamic branch.

        The first convolution uses Kaiming initialization for SiLU features.
        The output kernel is intentionally tiny, so its logits begin close to
        ``logit(initial_rate)`` while retaining sample-dependent gradients.
        """
        _validate_open_probability(initial_rate, "initial_rate")
        _validate_positive_real(output_weight_std, "output_weight_std")
        self.output_weight_std = float(output_weight_std)
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
        self.norm.reset_parameters()
        nn.init.normal_(self.output.weight, mean=0.0, std=self.output_weight_std)
        if self.output.bias is not None:
            initial_bias = math.log(float(initial_rate) / (1.0 - float(initial_rate)))
            nn.init.constant_(self.output.bias, initial_bias)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `[B,1,8,8]` logits and temperature-scaled sigmoid probabilities."""
        if not isinstance(features, torch.Tensor) or features.ndim != 4:
            raise ValueError("gate features must be a four-dimensional NCHW tensor")
        if features.shape[1] != 256:
            raise ValueError("gate features must have 256 channels")
        logits = self.output(self.activation(self.norm(self.conv(features))))
        return logits, torch.sigmoid(logits / self.temperature)


def _validate_open_probability(value: object, name: str) -> None:
    """Require a finite non-boolean probability strictly inside the unit interval."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not 0.0 < float(value) < 1.0
    ):
        raise ValueError(
            f"{name} must be a finite real number strictly between 0 and 1"
        )


def _validate_positive_real(value: object, name: str) -> None:
    """Require a finite non-boolean positive real scalar."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite real number")


__all__ = ["GroupGate"]
