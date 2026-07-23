"""Mask-aware exponential-moving-average vector quantization for NCHW latents."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as functional


@dataclass
class QuantizerOutput:
    """Results of nearest-code assignment for one NCHW latent batch.

    Attributes:
        quantized: Straight-through NCHW code vectors.
        indices: Hard codebook assignments with shape ``[B, H, W]``.
        commitment_loss: Scalar encoder commitment penalty.
        perplexity: Scalar empirical assignment perplexity over valid positions.
        usage: Normalized current-batch code usage with shape ``[K]``.
    """

    quantized: torch.Tensor
    indices: torch.LongTensor
    commitment_loss: torch.Tensor
    perplexity: torch.Tensor
    usage: torch.Tensor


def _normalise_mask(
    mask: torch.Tensor | None,
    target_shape: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    """Convert a broadcastable mask into a boolean ``[B, H, W]`` tensor.

    A channel singleton in natural ``[B, 1, H, W]`` masks and a trailing
    singleton in ``[B, H, W, 1]`` masks are removed before standard PyTorch
    broadcasting is applied.
    """
    if mask is None:
        return torch.ones(target_shape, dtype=torch.bool, device=device)
    if not isinstance(mask, torch.Tensor):
        raise ValueError("mask must be a torch.Tensor broadcastable to [B, H, W]")

    normalised: torch.Tensor = mask.to(device=device, dtype=torch.bool)
    if normalised.ndim == 4 and normalised.shape[1] == 1:
        normalised = normalised.squeeze(1)
    if normalised.ndim == 4 and normalised.shape[-1] == 1:
        normalised = normalised.squeeze(-1)

    try:
        return torch.broadcast_to(normalised, target_shape)
    except RuntimeError as exc:
        raise ValueError(
            "mask must be broadcastable to "
            f"[B, H, W]={target_shape}; received shape {tuple(mask.shape)}"
        ) from exc


class EMAVectorQuantizer(nn.Module):
    """Quantize NCHW latents with a frozen codebook updated by EMA statistics.

    Args:
        codebook_size: Positive number of embedding vectors ``K``.
        embedding_dim: Positive latent channel dimension ``D``.
        decay: EMA decay in the half-open interval ``[0, 1)``.
        epsilon: Positive Laplace-smoothing constant for EMA normalization.
        commitment_beta: Positive multiplier for the commitment loss.
        dead_code_threshold: Nonnegative EMA-count threshold for dead codes.
        reset_dead_codes: Whether training updates replace currently dead codes.
    """

    def __init__(
        self,
        codebook_size: int = 512,
        embedding_dim: int = 128,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        commitment_beta: float = 0.25,
        dead_code_threshold: float = 1.0,
        reset_dead_codes: bool = False,
    ) -> None:
        """Initialize a frozen embedding table and its EMA sufficient statistics."""
        super().__init__()
        self._validate_constructor_arguments(
            codebook_size=codebook_size,
            embedding_dim=embedding_dim,
            decay=decay,
            epsilon=epsilon,
            commitment_beta=commitment_beta,
            dead_code_threshold=dead_code_threshold,
            reset_dead_codes=reset_dead_codes,
        )

        self.codebook_size: int = codebook_size
        self.embedding_dim: int = embedding_dim
        self.decay: float = float(decay)
        self.epsilon: float = float(epsilon)
        self.commitment_beta: float = float(commitment_beta)
        self.dead_code_threshold: float = float(dead_code_threshold)
        self.reset_dead_codes: bool = reset_dead_codes

        self.embedding: nn.Embedding = nn.Embedding(codebook_size, embedding_dim)
        self.embedding.weight.requires_grad_(False)
        self.register_buffer("ema_cluster_size", torch.ones(codebook_size))
        self.register_buffer("ema_embed", self.embedding.weight.detach().clone())

    def _apply(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> EMAVectorQuantizer:
        """Apply module conversions while retaining EMA accumulators in float32."""
        super()._apply(fn, recurse=recurse)
        self.ema_cluster_size = self.ema_cluster_size.float()
        self.ema_embed = self.ema_embed.float()
        return self

    @staticmethod
    def _validate_constructor_arguments(
        *,
        codebook_size: int,
        embedding_dim: int,
        decay: float,
        epsilon: float,
        commitment_beta: float,
        dead_code_threshold: float,
        reset_dead_codes: bool,
    ) -> None:
        """Raise ``ValueError`` when an EMA-quantizer control is invalid."""
        if type(codebook_size) is not int or codebook_size <= 0:
            raise ValueError("codebook_size must be a positive int")
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive int")
        if not _is_finite_real(decay) or not 0.0 <= float(decay) < 1.0:
            raise ValueError("decay must be a finite float in [0, 1)")
        if not _is_finite_real(epsilon) or float(epsilon) <= 0.0:
            raise ValueError("epsilon must be a positive finite float")
        if not _is_finite_real(commitment_beta) or float(commitment_beta) <= 0.0:
            raise ValueError("commitment_beta must be a positive finite float")
        if not _is_finite_real(dead_code_threshold) or float(dead_code_threshold) < 0.0:
            raise ValueError("dead_code_threshold must be a nonnegative finite float")
        if type(reset_dead_codes) is not bool:
            raise ValueError("reset_dead_codes must be a bool")

    @property
    def dead_code_count(self) -> int:
        """Return the number of codebook entries whose EMA count is below threshold."""
        return int((self.ema_cluster_size < self.dead_code_threshold).sum().item())

    def _validate_input(self, z: torch.Tensor) -> tuple[int, int, int, int]:
        """Validate a floating NCHW latent tensor and return its dimensions."""
        if not isinstance(z, torch.Tensor):
            raise ValueError("z must be a floating NCHW torch.Tensor")
        if z.ndim != 4:
            raise ValueError("z must be a rank-4 floating NCHW tensor [B, D, H, W]")
        if not z.is_floating_point():
            raise ValueError("z must be a floating NCHW tensor")
        batch, channels, height, width = z.shape
        if channels != self.embedding_dim:
            raise ValueError(
                "z channel dimension must equal embedding_dim "
                f"({self.embedding_dim}), received {channels}"
            )
        return batch, channels, height, width

    def _update_ema(
        self,
        valid_indices: torch.LongTensor,
        valid_features: torch.Tensor,
    ) -> None:
        """Update EMA state from valid assignments and optionally reset dead codes.

        The caller owns the ``torch.no_grad`` scope because this method mutates
        the registered buffers and frozen embedding table in place.
        """
        assignments: torch.Tensor = functional.one_hot(
            valid_indices,
            num_classes=self.codebook_size,
        ).to(dtype=self.ema_cluster_size.dtype)
        batch_cluster_size: torch.Tensor = assignments.sum(dim=0)
        batch_embed: torch.Tensor = assignments.transpose(0, 1) @ valid_features.to(
            dtype=self.ema_embed.dtype
        )

        self.ema_cluster_size.mul_(self.decay).add_(
            batch_cluster_size,
            alpha=1.0 - self.decay,
        )
        self.ema_embed.mul_(self.decay).add_(batch_embed, alpha=1.0 - self.decay)

        total_count: torch.Tensor = self.ema_cluster_size.sum()
        smoothed_counts: torch.Tensor = (
            (self.ema_cluster_size + self.epsilon)
            / (total_count + self.codebook_size * self.epsilon)
            * total_count
        ).clamp_min(self.epsilon)
        self.embedding.weight.copy_(self.ema_embed / smoothed_counts.unsqueeze(1))

        if self.reset_dead_codes:
            dead: torch.Tensor = self.ema_cluster_size < self.dead_code_threshold
            number_dead: int = int(dead.sum().item())
            if number_dead:
                replacement_indices: torch.LongTensor = torch.randint(
                    valid_features.shape[0],
                    (number_dead,),
                    device=valid_features.device,
                )
                replacements: torch.Tensor = valid_features[replacement_indices].detach().to(
                    device=self.embedding.weight.device,
                    dtype=self.embedding.weight.dtype,
                )
                minimum_count: float = max(self.dead_code_threshold, self.epsilon)
                self.embedding.weight[dead] = replacements
                self.ema_embed[dead] = (
                    replacements.to(dtype=self.ema_embed.dtype) * minimum_count
                )
                self.ema_cluster_size[dead] = minimum_count

    def lookup(self, indices: torch.LongTensor) -> torch.Tensor:
        """Look up a ``[B, H, W]`` long token grid as NCHW code vectors.

        Args:
            indices: In-range codebook IDs with dtype ``torch.long``.

        Returns:
            A tensor with shape ``[B, D, H, W]`` from the frozen embedding table.

        Raises:
            ValueError: If indices are not a rank-three long tensor in range.
        """
        if not isinstance(indices, torch.Tensor) or indices.dtype != torch.long:
            raise ValueError("indices must be a torch.long tensor")
        if indices.ndim != 3:
            raise ValueError("indices must have rank 3 and shape [B, H, W]")
        if indices.numel() and (
            int(indices.min()) < 0 or int(indices.max()) >= self.codebook_size
        ):
            raise ValueError("indices are outside the codebook range")
        return functional.embedding(indices, self.embedding.weight).permute(0, 3, 1, 2)

    def forward(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> QuantizerOutput:
        """Quantize floating NCHW latents and update EMA state only in training.

        Every spatial position receives an index and a straight-through code
        vector. A supplied mask controls only the positions contributing to the
        commitment loss, usage/perplexity, and EMA update.
        """
        batch, channels, height, width = self._validate_input(z)
        valid: torch.Tensor = _normalise_mask(mask, (batch, height, width), z.device)
        flat: torch.Tensor = z.permute(0, 2, 3, 1).reshape(-1, channels)

        distance_input: torch.Tensor = flat.float()
        codebook: torch.Tensor = self.embedding.weight.float()
        distances: torch.Tensor = (
            distance_input.square().sum(dim=1, keepdim=True)
            + codebook.square().sum(dim=1)
            - 2.0 * distance_input @ codebook.transpose(0, 1)
        )
        flat_indices: torch.LongTensor = distances.argmin(dim=1)
        flat_codes: torch.Tensor = functional.embedding(
            flat_indices,
            self.embedding.weight,
        ).to(dtype=z.dtype)
        code_tensor: torch.Tensor = flat_codes.reshape(
            batch,
            height,
            width,
            channels,
        ).permute(0, 3, 1, 2)
        # Keep the forward value bit-exactly equal to the codebook lookup.  The
        # algebra remains the usual straight-through estimator: its derivative
        # with respect to ``z`` is one, while serialization/independent decode
        # now see precisely the same latent values as direct reconstruction.
        quantized: torch.Tensor = code_tensor + (z - z.detach())

        valid_flat: torch.Tensor = valid.reshape(-1)
        valid_indices: torch.LongTensor = flat_indices[valid_flat]
        if valid_indices.numel() == 0:
            usage: torch.Tensor = torch.zeros(
                self.codebook_size,
                dtype=torch.float32,
                device=z.device,
            )
            perplexity: torch.Tensor = torch.zeros(
                (),
                dtype=torch.float32,
                device=z.device,
            )
            commitment_loss: torch.Tensor = z.reshape(-1)[:0].sum()
        else:
            counts: torch.Tensor = torch.bincount(
                valid_indices,
                minlength=self.codebook_size,
            )
            usage = counts.to(dtype=torch.float32) / valid_indices.numel()
            nonzero_usage: torch.Tensor = usage[usage > 0]
            perplexity = torch.exp(-(nonzero_usage * nonzero_usage.log()).sum())
            commitment_residual: torch.Tensor = (
                flat[valid_flat].float() - flat_codes[valid_flat].detach().float()
            )
            commitment_loss = self.commitment_beta * commitment_residual.square().mean()

            if self.training:
                with torch.no_grad():
                    self._update_ema(valid_indices, flat[valid_flat])

        return QuantizerOutput(
            quantized=quantized,
            indices=flat_indices.reshape(batch, height, width).to(dtype=torch.long),
            commitment_loss=commitment_loss,
            perplexity=perplexity,
            usage=usage,
        )


def _is_finite_real(value: object) -> bool:
    """Return whether a value is a finite non-boolean real number."""
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


__all__ = ["EMAVectorQuantizer", "QuantizerOutput"]
