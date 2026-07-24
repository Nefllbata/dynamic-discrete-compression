"""Mask-aware exponential-moving-average vector quantization for NCHW latents."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import math
from numbers import Real
import warnings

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


@dataclass(frozen=True)
class RecyclingEvent:
    """One auditable, bounded EMA codebook revival event."""

    global_step: int
    code_ids: tuple[int, ...]
    old_counts: tuple[float, ...]
    candidate_errors: tuple[float, ...]
    dead_count_before: int
    dead_count_after: int
    active_count_before: int
    active_count_after: int
    quantization_error_before: float
    quantization_error_after: float

    @property
    def revive_count(self) -> int:
        """Return the exact number of revived code rows."""
        return len(self.code_ids)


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
        # Lifecycle buffers are intentionally part of state_dict so full-phase
        # resume is idempotent.  The hash is raw SHA256 bytes, not an object or
        # Python string, which keeps Torch serialization safe and strict.
        self.register_buffer("initialization_completed", torch.tensor(False))
        self.register_buffer("initialization_mode_code", torch.tensor(0, dtype=torch.int8))
        self.register_buffer("initialization_step", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("initialization_hash", torch.zeros(32, dtype=torch.uint8))
        self.register_buffer("recycling_event_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("last_recycling_step", torch.tensor(-1, dtype=torch.long))
        self._latest_valid_features: torch.Tensor | None = None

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

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Migrate legacy checkpoints that predate lifecycle buffers.

        Existing embedding and EMA keys remain strictly loaded.  Only the
        additive lifecycle keys are defaulted, preserving older codec/eval
        checkpoints while making their uninitialized status explicit.
        """
        lifecycle_defaults = {
            "initialization_completed": self.initialization_completed,
            "initialization_mode_code": self.initialization_mode_code,
            "initialization_step": self.initialization_step,
            "initialization_hash": self.initialization_hash,
            "recycling_event_count": self.recycling_event_count,
            "last_recycling_step": self.last_recycling_step,
        }
        absent = [name for name in lifecycle_defaults if prefix + name not in state_dict]
        if absent:
            warnings.warn(
                "Loading legacy EMA-VQ checkpoint without lifecycle state; "
                "it remains uninitialized and will not be auto-rewritten in a "
                "resumed full phase.",
                UserWarning,
                stacklevel=2,
            )
            for name in absent:
                state_dict[prefix + name] = lifecycle_defaults[name].detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @property
    def initialization_mode(self) -> str:
        """Return the serialized initialization mode without mutable globals."""
        code = int(self.initialization_mode_code.item())
        return {0: "random", 1: "kmeans"}.get(code, "unknown")

    @property
    def initialization_hash_hex(self) -> str:
        """Return the SHA256 of the currently recorded initialization centres."""
        return bytes(self.initialization_hash.detach().cpu().tolist()).hex()

    def latest_valid_features(self) -> torch.Tensor | None:
        """Return detached current-training features for one explicit recycle event."""
        if self._latest_valid_features is None:
            return None
        return self._latest_valid_features.detach().clone()

    @torch.no_grad()
    def initialize_codebook_from_centers(
        self,
        centers: torch.Tensor,
        counts: torch.Tensor,
        *,
        mode: str = "kmeans",
        step: int = 0,
        minimum_pseudocount: float = 1.0,
    ) -> None:
        """Install finite centres and matching EMA sufficient statistics.

        The method is deliberately train-only and is called by the trainer at
        the coarse-to-full boundary.  Empty final clusters receive at most the
        requested small pseudo-count, preventing division by zero without
        freezing them for a long EMA horizon.
        """
        if not self.training:
            raise RuntimeError("codebook initialization is allowed only in train mode")
        if mode not in {"random", "kmeans"}:
            raise ValueError("mode must be 'random' or 'kmeans'")
        if type(step) is not int or step < 0:
            raise ValueError("step must be a non-negative int")
        if (
            not isinstance(minimum_pseudocount, Real)
            or isinstance(minimum_pseudocount, bool)
            or not math.isfinite(float(minimum_pseudocount))
            or not 0.0 < float(minimum_pseudocount) <= 1.0
        ):
            raise ValueError("minimum_pseudocount must be finite in (0, 1]")
        if not isinstance(centers, torch.Tensor) or centers.shape != (
            self.codebook_size,
            self.embedding_dim,
        ):
            raise ValueError(
                "centers must have shape "
                f"[{self.codebook_size}, {self.embedding_dim}]"
            )
        if not isinstance(counts, torch.Tensor) or counts.shape != (self.codebook_size,):
            raise ValueError(f"counts must have shape [{self.codebook_size}]")
        if not centers.is_floating_point() or not counts.is_floating_point() and not counts.dtype in {
            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
        }:
            raise ValueError("centers and counts must be numeric tensors")
        if not bool(torch.isfinite(centers.float()).all()) or not bool(torch.isfinite(counts.float()).all()):
            raise ValueError("centers and counts must be finite")
        if bool((counts < 0).any()):
            raise ValueError("counts must be non-negative")
        installed = centers.detach().to(
            device=self.embedding.weight.device,
            dtype=self.embedding.weight.dtype,
        ).contiguous()
        effective_counts = counts.detach().to(
            device=self.ema_cluster_size.device,
            dtype=torch.float32,
        ).clamp_min(float(minimum_pseudocount))
        self.embedding.weight.copy_(installed)
        self.ema_cluster_size.copy_(effective_counts)
        self.ema_embed.copy_(installed.float() * effective_counts[:, None])
        digest = hashlib.sha256(
            installed.detach().float().cpu().contiguous().numpy().tobytes(order="C")
        ).digest()
        self.initialization_completed.fill_(True)
        self.initialization_mode_code.fill_(0 if mode == "random" else 1)
        self.initialization_step.fill_(step)
        self.initialization_hash.copy_(
            torch.tensor(list(digest), dtype=torch.uint8, device=self.initialization_hash.device)
        )

    @torch.no_grad()
    def recycle_dead_codes(
        self,
        features: torch.Tensor,
        *,
        phase: str,
        global_step: int,
        enabled: bool,
        ema_count_threshold: float = 0.5,
        max_fraction_per_event: float = 0.05,
        candidate_pool_multiplier: int = 4,
        revived_cluster_size: float = 1.0,
        seed: int = 42,
    ) -> RecyclingEvent | None:
        """Revive a small full-phase-only subset from high-error residuals.

        The caller is the trainer after an optimizer step.  This method has no
        optimizer interaction and returns ``None`` whenever its strict phase or
        runtime gates are not met, making eval/codec/canonical paths safe by
        construction.
        """
        if not enabled or not self.training or phase != "full":
            return None
        if type(global_step) is not int or global_step < 0:
            raise ValueError("global_step must be a non-negative int")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative int")
        if type(candidate_pool_multiplier) is not int or candidate_pool_multiplier <= 0:
            raise ValueError("candidate_pool_multiplier must be a positive int")
        if (
            not isinstance(ema_count_threshold, Real)
            or isinstance(ema_count_threshold, bool)
            or not math.isfinite(float(ema_count_threshold))
            or float(ema_count_threshold) < 0.0
        ):
            raise ValueError("ema_count_threshold must be a finite non-negative real")
        if (
            not isinstance(max_fraction_per_event, Real)
            or isinstance(max_fraction_per_event, bool)
            or not math.isfinite(float(max_fraction_per_event))
            or not 0.0 < float(max_fraction_per_event) <= 1.0
        ):
            raise ValueError("max_fraction_per_event must be finite in (0, 1]")
        if (
            not isinstance(revived_cluster_size, Real)
            or isinstance(revived_cluster_size, bool)
            or not math.isfinite(float(revived_cluster_size))
            or not 0.0 < float(revived_cluster_size) <= 1.0
        ):
            raise ValueError("revived_cluster_size must be finite in (0, 1]")
        if (
            not isinstance(features, torch.Tensor)
            or features.ndim != 2
            or features.shape[1] != self.embedding_dim
            or not features.is_floating_point()
            or not bool(torch.isfinite(features).all())
            or features.numel() == 0
        ):
            raise ValueError("features must be a nonempty finite [N, embedding_dim] tensor")
        dead = self.ema_cluster_size < float(ema_count_threshold)
        dead_ids = torch.nonzero(dead, as_tuple=False).flatten()
        cap = math.ceil(self.codebook_size * float(max_fraction_per_event))
        revive_count = min(int(dead_ids.numel()), cap, int(features.shape[0]))
        if revive_count == 0:
            return None
        source = features.detach().to(
            device=self.embedding.weight.device,
            dtype=torch.float32,
        ).contiguous()
        codebook = self.embedding.weight.detach().float()
        distances = (
            source.square().sum(dim=1, keepdim=True)
            + codebook.square().sum(dim=1).unsqueeze(0)
            - 2.0 * source @ codebook.transpose(0, 1)
        ).clamp_min_(0.0)
        errors = distances.min(dim=1).values
        pool_count = min(source.shape[0], revive_count * candidate_pool_multiplier)
        ranked = torch.argsort(errors, descending=True, stable=True)[:pool_count]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + global_step)
        candidate_order = ranked[
            torch.randperm(pool_count, generator=generator, device="cpu").to(ranked.device)
        ]
        chosen_samples: list[int] = []
        seen_rows: set[bytes] = set()
        for sample_index in candidate_order.tolist():
            row_bytes = source[sample_index].detach().cpu().contiguous().numpy().tobytes(order="C")
            if row_bytes in seen_rows:
                continue
            seen_rows.add(row_bytes)
            chosen_samples.append(sample_index)
            if len(chosen_samples) == revive_count:
                break
        if not chosen_samples:
            return None
        revive_count = len(chosen_samples)
        selected_dead = dead_ids[:revive_count]
        old_counts = self.ema_cluster_size[selected_dead].detach().cpu().tolist()
        replacements = source[torch.tensor(chosen_samples, device=source.device)]
        effective_count = float(revived_cluster_size)
        dead_before = int(dead.sum().item())
        active_before = self.codebook_size - dead_before
        self.embedding.weight[selected_dead] = replacements.to(dtype=self.embedding.weight.dtype)
        self.ema_cluster_size[selected_dead] = effective_count
        self.ema_embed[selected_dead] = replacements * effective_count
        post_distances = (
            source.square().sum(dim=1, keepdim=True)
            + self.embedding.weight.float().square().sum(dim=1).unsqueeze(0)
            - 2.0 * source @ self.embedding.weight.float().transpose(0, 1)
        ).clamp_min_(0.0)
        dead_after_mask = self.ema_cluster_size < float(ema_count_threshold)
        dead_after = int(dead_after_mask.sum().item())
        self.recycling_event_count.add_(1)
        self.last_recycling_step.fill_(global_step)
        return RecyclingEvent(
            global_step=global_step,
            code_ids=tuple(int(item) for item in selected_dead.detach().cpu().tolist()),
            old_counts=tuple(float(item) for item in old_counts),
            candidate_errors=tuple(float(errors[item].item()) for item in chosen_samples),
            dead_count_before=dead_before,
            dead_count_after=dead_after,
            active_count_before=active_before,
            active_count_after=self.codebook_size - dead_after,
            quantization_error_before=float(errors.mean().item()),
            quantization_error_after=float(post_distances.min(dim=1).values.mean().item()),
        )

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
        *,
        ema_mask: torch.Tensor | None = None,
        update_ema: bool = True,
    ) -> QuantizerOutput:
        """Quantize floating NCHW latents and optionally update EMA state.

        Every spatial position receives an index and a straight-through code
        vector. ``mask`` controls commitment, usage and perplexity.  By default
        it also controls EMA updates, retaining the original public
        ``forward(z, mask=None)`` behavior.  ``ema_mask`` is an additive
        training-only override for EMA assignment statistics; it permits a
        residual VQ codebook to observe all candidate features while its
        reconstruction/commitment objective remains selected-only.

        ``update_ema=False`` freezes the embedding and both EMA sufficient
        statistics without changing nearest-neighbour assignment, commitment,
        or straight-through gradients.  Evaluation never updates EMA regardless
        of either mask.
        """
        batch, channels, height, width = self._validate_input(z)
        valid: torch.Tensor = _normalise_mask(mask, (batch, height, width), z.device)
        ema_valid: torch.Tensor = (
            valid
            if ema_mask is None
            else _normalise_mask(ema_mask, (batch, height, width), z.device)
        )
        if type(update_ema) is not bool:
            raise TypeError("update_ema must be bool")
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

        ema_valid_flat: torch.Tensor = ema_valid.reshape(-1)
        ema_indices: torch.LongTensor = flat_indices[ema_valid_flat]
        if self.training and update_ema and ema_indices.numel() > 0:
            with torch.no_grad():
                ema_features = flat[ema_valid_flat]
                self._latest_valid_features = ema_features.detach().float().clone()
                self._update_ema(ema_indices, ema_features)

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


__all__ = ["EMAVectorQuantizer", "QuantizerOutput", "RecyclingEvent"]
