"""Convolutional coarse-group gates for CA-CFRVQ."""

from __future__ import annotations

import math
from numbers import Real

import torch
from torch import nn


_BIAS_EPSILON = 1e-4


class GroupGate(nn.Module):
    """Predict one sigmoid probability for each 8-by-8 coarse residual group."""

    def __init__(
        self,
        *,
        initial_rate: float = 1.0,
        temperature: float = 1.0,
    ) -> None:
        """Initialize the required 256-to-64-to-1 convolutional gate.

        Boundary initial rates are clamped only for bias initialization because
        the mathematical logit of zero or one is infinite and would prevent
        finite gate gradients.
        """
        super().__init__()
        _validate_probability(initial_rate, "initial_rate")
        _validate_positive_real(temperature, "temperature")
        self.conv: nn.Conv2d = nn.Conv2d(256, 64, kernel_size=3, padding=1)
        self.norm: nn.GroupNorm = nn.GroupNorm(8, 64)
        self.activation: nn.SiLU = nn.SiLU()
        self.output: nn.Conv2d = nn.Conv2d(64, 1, kernel_size=1)
        self.register_buffer("temperature", torch.tensor(float(temperature)))

        finite_rate = min(max(float(initial_rate), _BIAS_EPSILON), 1.0 - _BIAS_EPSILON)
        initial_bias = math.log(finite_rate / (1.0 - finite_rate))
        nn.init.constant_(self.output.bias, initial_bias)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `[B,1,8,8]` logits and temperature-scaled sigmoid probabilities."""
        if not isinstance(features, torch.Tensor) or features.ndim != 4:
            raise ValueError("gate features must be a four-dimensional NCHW tensor")
        if features.shape[1] != 256:
            raise ValueError("gate features must have 256 channels")
        logits = self.output(self.activation(self.norm(self.conv(features))))
        return logits, torch.sigmoid(logits / self.temperature)


def _validate_probability(value: object, name: str) -> None:
    """Require a finite non-boolean real probability in the closed unit interval."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be a finite real number in [0, 1]")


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
