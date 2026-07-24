"""Minimal convolutional coarse-to-fine residual VQ model with hard group gates."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional

from compression.format import (
    TokenFormatError,
    TokenPacket,
    model_hash_for_adaptive,
    pack_fine_mask,
    unpack_fine_mask,
    validate_packet,
)
from quantizers.ema_vq import EMAVectorQuantizer
from quantizers.masked_ema_vq import MaskedEMAVectorQuantizer

from .decoder import Decoder
from .encoder import Encoder
from .gating import GroupGate


_IMAGE_SIZE = (128, 128)
_COARSE_GRID_SIZE = (8, 8)
_FINE_GRID_SIZE = (16, 16)
_GATE_MODES = frozenset({"coarse", "full", "dynamic", "static"})
_COARSE_TOKEN_COUNT = 64
_FINE_TOKENS_PER_GROUP = 4
_FINE_DYNAMIC_UPDATE_POLICIES = frozenset(
    {"selected_ema", "all_candidate_ema", "frozen_fine"}
)


@dataclass
class AdaptiveOutput:
    """Frozen CA-CFRVQ outputs for reconstruction and dynamic-token reporting."""

    reconstruction: torch.Tensor
    coarse_indices: torch.LongTensor
    fine_indices_dense: torch.LongTensor
    group_mask: torch.Tensor
    gate_probs: torch.Tensor
    token_count: torch.Tensor
    commitment_loss: torch.Tensor
    coarse_perplexity: torch.Tensor
    fine_perplexity: torch.Tensor


class AdaptiveCFRVQ(nn.Module):
    """Encode, coarse-quantize, gated-residual-quantize, and decode 128px RGB images."""

    def __init__(
        self,
        *,
        embedding_dim: int = 128,
        coarse_codebook_size: int = 512,
        fine_codebook_size: int = 512,
        ema_decay: float = 0.99,
        commitment_beta: float = 0.25,
        dead_code_threshold: float = 1.0,
        gate_initial_rate: float = 0.5,
        gate_temperature: float = 1.0,
        gate_output_weight_std: float = 1e-3,
        reset_dead_codes: bool = False,
        fine_dynamic_update_policy: str = "selected_ema",
    ) -> None:
        """Initialize independent coarse/fine EMA codebooks and a 8-by-8 gate."""
        super().__init__()
        if (
            type(embedding_dim) is not int
            or embedding_dim <= 0
            or embedding_dim % 32 != 0
        ):
            raise ValueError("embedding_dim must be a positive integer divisible by 32")
        self.embedding_dim = embedding_dim
        self.coarse_codebook_size = _positive_int(
            coarse_codebook_size,
            "coarse_codebook_size",
        )
        self.fine_codebook_size = _positive_int(fine_codebook_size, "fine_codebook_size")
        if fine_dynamic_update_policy not in _FINE_DYNAMIC_UPDATE_POLICIES:
            expected = ", ".join(sorted(_FINE_DYNAMIC_UPDATE_POLICIES))
            raise ValueError(
                "fine_dynamic_update_policy must be one of "
                f"{expected}, got {fine_dynamic_update_policy!r}"
            )
        self.fine_dynamic_update_policy = fine_dynamic_update_policy

        self.encoder: Encoder = Encoder(embedding_dim=embedding_dim)
        self.coarse_head: nn.Conv2d = nn.Conv2d(
            embedding_dim,
            embedding_dim,
            kernel_size=3,
            stride=2,
            padding=1,
        )
        self.coarse_quantizer: EMAVectorQuantizer = EMAVectorQuantizer(
            codebook_size=self.coarse_codebook_size,
            embedding_dim=embedding_dim,
            decay=ema_decay,
            commitment_beta=commitment_beta,
            dead_code_threshold=dead_code_threshold,
            reset_dead_codes=reset_dead_codes,
        )
        self.coarse_upsampler: nn.Sequential = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, padding=1),
        )
        self.fine_quantizer: MaskedEMAVectorQuantizer = MaskedEMAVectorQuantizer(
            codebook_size=self.fine_codebook_size,
            embedding_dim=embedding_dim,
            decay=ema_decay,
            commitment_beta=commitment_beta,
            dead_code_threshold=dead_code_threshold,
            reset_dead_codes=reset_dead_codes,
        )
        self.gate: GroupGate = GroupGate(
            initial_rate=gate_initial_rate,
            temperature=gate_temperature,
            output_weight_std=gate_output_weight_std,
        )
        self.decoder: Decoder = Decoder(embedding_dim=embedding_dim)
        # Ephemeral diagnostics only: these tensors are deliberately not
        # buffers/state_dict entries and never participate in decoding.
        self._latest_fine_candidate_indices: torch.LongTensor | None = None
        self._latest_fine_selected_mask: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        gate_mode: str = "dynamic",
        threshold: float = 0.5,
        static_mask: torch.Tensor | None = None,
    ) -> AdaptiveOutput:
        """Reconstruct one batch with coarse, full, dynamic, or static residual tokens.

        ``dynamic`` uses a hard-forward sigmoid straight-through estimator.  The
        fine codebook's EMA and commitment mask always uses the hard binary
        groups, while reconstruction uses the STE mask so gradients reach the
        gate probabilities.
        """
        self._validate_image(x)
        mode = _validate_gate_mode(gate_mode)
        threshold_value = _validate_threshold(threshold)

        z_f = self.encoder(x)
        z_c = self.coarse_head(z_f)
        coarse = self.coarse_quantizer(z_c)
        base = self.coarse_upsampler(coarse.quantized)
        # The residual has the same forward value as ``z_f - base`` while its
        # fine-VQ straight-through path no longer subtracts the direct base
        # gradient from ``z_q = base + fine`` in full mode.
        residual = z_f - base.detach()

        gate_features = torch.cat(
            (
                functional.avg_pool2d(z_f, kernel_size=2, stride=2),
                functional.avg_pool2d(residual.abs(), kernel_size=2, stride=2),
            ),
            dim=1,
        )
        _logits, gate_probs = self.gate(gate_features)
        hard_groups, ste_groups = self._resolve_groups(
            mode=mode,
            gate_probs=gate_probs,
            threshold=threshold_value,
            static_mask=static_mask,
        )
        expanded_hard = _expand_groups(hard_groups)
        expanded_ste = _expand_groups(ste_groups)
        fine_ema_mask, update_fine_ema = self._fine_ema_controls(mode, expanded_hard)
        fine = self.fine_quantizer(
            residual,
            mask=expanded_hard,
            ema_mask=fine_ema_mask,
            update_ema=update_fine_ema,
        )
        self._latest_fine_candidate_indices = fine.indices.detach()
        self._latest_fine_selected_mask = expanded_hard[:, 0].detach().bool()
        z_q = base + expanded_ste * fine.quantized
        dense_indices = fine.indices.masked_fill(~expanded_hard[:, 0].bool(), -1)
        selected_groups = hard_groups[:, 0].sum(dim=(1, 2)).to(dtype=torch.long)
        token_count = _COARSE_TOKEN_COUNT + _FINE_TOKENS_PER_GROUP * selected_groups

        return AdaptiveOutput(
            reconstruction=self.decoder(z_q),
            coarse_indices=coarse.indices,
            fine_indices_dense=dense_indices,
            group_mask=ste_groups,
            gate_probs=gate_probs,
            token_count=token_count,
            commitment_loss=coarse.commitment_loss + fine.commitment_loss,
            coarse_perplexity=coarse.perplexity,
            fine_perplexity=fine.perplexity,
        )

    def encode_to_tokens(
        self,
        x: torch.Tensor,
        threshold: float = 0.5,
    ) -> list[TokenPacket]:
        """Encode an RGB batch into independently decodable discrete packets.

        Encoding always runs in evaluation mode under ``no_grad`` and restores
        the caller's training state afterwards.  It therefore cannot mutate
        either EMA codebook while extracting token files.  The hard gate value,
        rather than its probability, decides whether a group's four residual
        IDs are stored.
        """
        self._validate_image(x)
        threshold_value = _validate_threshold(threshold)
        if self.coarse_codebook_size > np.iinfo(np.uint16).max or self.fine_codebook_size > np.iinfo(
            np.uint16
        ).max:
            raise ValueError("token serialization requires codebook sizes no larger than 65535")
        if x.shape[0] == 0:
            raise ValueError("x must contain at least one image to encode")

        prior_training = self.training
        try:
            self.eval()
            with torch.no_grad():
                z_f = self.encoder(x)
                z_c = self.coarse_head(z_f)
                coarse = self.coarse_quantizer(z_c)
                base = self.coarse_upsampler(coarse.quantized)
                residual = z_f - base.detach()
                gate_features = torch.cat(
                    (
                        functional.avg_pool2d(z_f, kernel_size=2, stride=2),
                        functional.avg_pool2d(residual.abs(), kernel_size=2, stride=2),
                    ),
                    dim=1,
                )
                _logits, probabilities = self.gate(gate_features)
                hard_groups = (probabilities >= threshold_value).to(dtype=torch.bool)
                expanded_groups = _expand_groups(hard_groups)
                fine = self.fine_quantizer(residual, mask=expanded_groups)
                model_hash = model_hash_for_adaptive(self)
                return _pack_encoded_batch(
                    coarse_indices=coarse.indices,
                    fine_indices=fine.indices,
                    hard_groups=hard_groups,
                    original_hw=(int(x.shape[-2]), int(x.shape[-1])),
                    kc=self.coarse_codebook_size,
                    kf=self.fine_codebook_size,
                    model_hash=model_hash,
                )
        finally:
            self.train(prior_training)

    def decode_tokens(self, packets: list[TokenPacket]) -> torch.Tensor:
        """Decode packets using only codebooks, coarse upsampling, and decoder.

        This is intentionally an inference-only decoder path: it never calls
        the source-image encoder, coarse head, gate, or ``forward``.  Packets
        are hash-validated against the decoder-side state of this model before
        their discrete indices are looked up.
        """
        if not isinstance(packets, list) or not packets:
            raise ValueError("packets must be a non-empty list of TokenPacket values")
        expected_hash = model_hash_for_adaptive(self)
        device = self.coarse_quantizer.embedding.weight.device
        dtype = self.coarse_quantizer.embedding.weight.dtype
        coarse_batches: list[torch.LongTensor] = []
        validated_packets: list[tuple[TokenPacket, np.ndarray]] = []
        with torch.no_grad():
            for packet in packets:
                validate_packet(packet, expected_model_hash=expected_hash)
                if packet.kc != self.coarse_codebook_size:
                    raise TokenFormatError(
                        "packet kc does not match the loaded coarse codebook size"
                    )
                if packet.kf != self.fine_codebook_size:
                    raise TokenFormatError(
                        "packet kf does not match the loaded fine codebook size"
                    )
                coarse_indices = torch.as_tensor(
                    np.array(packet.coarse_indices, copy=True),
                    device=device,
                    dtype=torch.long,
                ).unsqueeze(0)
                group_mask = unpack_fine_mask(packet.fine_mask_packed)
                coarse_batches.append(coarse_indices)
                validated_packets.append((packet, group_mask))

            # Preserve the direct forward path's batch geometry.  Calling the
            # convolutional upsampler once per packet can otherwise produce
            # slightly different CUDA floating-point values than a direct
            # batched reconstruction, despite identical discrete indices.
            coarse_batch = torch.cat(coarse_batches, dim=0)
            base = self.coarse_upsampler(self.coarse_quantizer.lookup(coarse_batch))
            fine_residual = torch.zeros(
                (len(validated_packets), self.embedding_dim, *_FINE_GRID_SIZE),
                device=device,
                dtype=dtype,
            )
            for batch_index, (packet, group_mask) in enumerate(validated_packets):
                cursor = 0
                for group_y in range(_COARSE_GRID_SIZE[0]):
                    for group_x in range(_COARSE_GRID_SIZE[1]):
                        if not bool(group_mask[group_y, group_x]):
                            continue
                        fine_ids = torch.as_tensor(
                            np.array(packet.fine_indices[cursor : cursor + 4], copy=True),
                            device=device,
                            dtype=torch.long,
                        ).reshape(1, 2, 2)
                        fine_codes = self.fine_quantizer.lookup(fine_ids)
                        fine_y = group_y * _FINE_TOKENS_PER_GROUP // 2
                        fine_x = group_x * _FINE_TOKENS_PER_GROUP // 2
                        fine_residual[batch_index : batch_index + 1, :, fine_y : fine_y + 2, fine_x : fine_x + 2] = fine_codes
                        cursor += _FINE_TOKENS_PER_GROUP
                if cursor != packet.fine_indices.size:  # Defensive after format validation.
                    raise TokenFormatError("fine_indices cursor did not consume the packet payload")
            return self.decoder(base + fine_residual)

    def _resolve_groups(
        self,
        *,
        mode: str,
        gate_probs: torch.Tensor,
        threshold: float,
        static_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return hard binary groups for statistics and a STE mask for decoding."""
        if mode == "coarse":
            hard = torch.zeros_like(gate_probs)
            return hard, hard
        if mode == "full":
            hard = torch.ones_like(gate_probs)
            return hard, hard
        if mode == "static":
            hard = _normalise_static_mask(
                static_mask,
                batch_size=gate_probs.shape[0],
                device=gate_probs.device,
                dtype=gate_probs.dtype,
            )
            return hard, hard

        hard = (gate_probs >= threshold).to(dtype=gate_probs.dtype)
        # Subtract first so the forward residual is bit-exact zero.  The
        # algebra matches ``hard + probs - probs.detach()``, while left-to-right
        # floating-point addition can otherwise expose values like 0.99999994.
        return hard, hard + (gate_probs - gate_probs.detach())

    def _fine_ema_controls(
        self,
        mode: str,
        selected_mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, bool]:
        """Return EMA-only controls without changing residual-token semantics.

        The selected hard mask always controls the fine commitment and final
        latent.  Only dynamic/static training has a configurable observation
        population for fine-codebook EMA: selected locations, all candidate
        locations, or no updates.  Coarse/full retain the historic selected
        behavior (all/full is naturally all locations), so shared pretraining
        cannot accidentally inherit a dynamic-only freeze policy.
        """
        if mode not in {"dynamic", "static"}:
            return None, True
        if self.fine_dynamic_update_policy == "selected_ema":
            return None, True
        if self.fine_dynamic_update_policy == "all_candidate_ema":
            return torch.ones_like(selected_mask, dtype=torch.bool), True
        if self.fine_dynamic_update_policy == "frozen_fine":
            return None, False
        raise RuntimeError("validated fine dynamic update policy became invalid")

    def latest_fine_assignment_counts(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return detached selected/all-candidate counts for training diagnostics.

        This is intentionally a private-observation helper rather than a field
        of :class:`AdaptiveOutput`: the frozen model output remains unchanged,
        and the counts cannot be mistaken for serializable token payloads.
        """
        indices = self._latest_fine_candidate_indices
        selected = self._latest_fine_selected_mask
        if indices is None or selected is None:
            raise RuntimeError("fine assignment diagnostics require one prior forward pass")
        all_counts = torch.bincount(indices.reshape(-1), minlength=self.fine_codebook_size)
        selected_counts = torch.bincount(
            indices[selected], minlength=self.fine_codebook_size
        )
        return selected_counts.detach(), all_counts.detach()

    def _validate_image(self, x: torch.Tensor) -> None:
        """Validate the shared strict 128px floating RGB NCHW model input contract."""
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
            raise ValueError("adaptive model requires image size (128, 128)")
        expected_weight = self.encoder.stem.weight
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


def _expand_groups(groups: torch.Tensor) -> torch.Tensor:
    """Map one 8-by-8 group mask to its corresponding 2-by-2 fine positions."""
    return groups.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


def _pack_encoded_batch(
    *,
    coarse_indices: torch.LongTensor,
    fine_indices: torch.LongTensor,
    hard_groups: torch.Tensor,
    original_hw: tuple[int, int],
    kc: int,
    kf: int,
    model_hash: str,
) -> list[TokenPacket]:
    """Convert batched dense assignments into sparse row-major token packets."""
    packets: list[TokenPacket] = []
    for batch_index in range(coarse_indices.shape[0]):
        group_mask = hard_groups[batch_index, 0].detach().to(device="cpu").numpy()
        selected_ids: list[np.ndarray] = []
        dense_fine = fine_indices[batch_index]
        for group_y in range(_COARSE_GRID_SIZE[0]):
            for group_x in range(_COARSE_GRID_SIZE[1]):
                if not bool(group_mask[group_y, group_x]):
                    continue
                fine_y = group_y * 2
                fine_x = group_x * 2
                selected_ids.append(
                    dense_fine[fine_y : fine_y + 2, fine_x : fine_x + 2]
                    .reshape(-1)
                    .detach()
                    .to(device="cpu", dtype=torch.int64)
                    .numpy()
                    .astype(np.uint16, copy=False)
                )
        packed_fine = (
            np.concatenate(selected_ids).astype(np.uint16, copy=False)
            if selected_ids
            else np.empty((0,), dtype=np.uint16)
        )
        packet = TokenPacket(
            version=1,
            original_hw=original_hw,
            coarse_hw=_COARSE_GRID_SIZE,
            fine_scale=2,
            kc=kc,
            kf=kf,
            coarse_indices=(
                coarse_indices[batch_index]
                .detach()
                .to(device="cpu", dtype=torch.int64)
                .numpy()
                .astype(np.uint16, copy=False)
            ),
            fine_mask_packed=pack_fine_mask(group_mask),
            fine_indices=packed_fine,
            model_hash=model_hash,
        )
        validate_packet(packet)
        packets.append(packet)
    return packets


def _normalise_static_mask(
    static_mask: torch.Tensor | None,
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Validate and batch-broadcast an exact binary static coarse-group mask."""
    if static_mask is None:
        raise ValueError("static_mask is required when gate_mode='static'")
    if not isinstance(static_mask, torch.Tensor):
        raise ValueError("static_mask must be a binary torch.Tensor")
    if static_mask.ndim != 4 or static_mask.shape[1:] != (1, *_COARSE_GRID_SIZE):
        raise ValueError(
            "static_mask must have shape [1,1,8,8] or [B,1,8,8]"
        )
    if static_mask.shape[0] not in (1, batch_size):
        raise ValueError(
            "static_mask batch dimension must be 1 or match the input batch"
        )
    if static_mask.dtype == torch.bool:
        binary = static_mask
    else:
        if not static_mask.is_floating_point() and static_mask.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise ValueError("static_mask must be a binary numeric tensor")
        if static_mask.is_floating_point() and not torch.isfinite(static_mask).all():
            raise ValueError("static_mask must contain finite binary values")
        binary_values = (static_mask == 0) | (static_mask == 1)
        if not bool(binary_values.all()):
            raise ValueError("static_mask must contain only binary values 0 or 1")
        binary = static_mask.to(dtype=torch.bool)
    return binary.to(device=device, dtype=dtype).expand(batch_size, -1, -1, -1)


def _validate_gate_mode(gate_mode: object) -> str:
    """Return a supported gate mode while naming an invalid input clearly."""
    if not isinstance(gate_mode, str) or gate_mode not in _GATE_MODES:
        allowed = ", ".join(sorted(_GATE_MODES))
        raise ValueError(f"gate_mode must be one of {allowed}, got {gate_mode!r}")
    return gate_mode


def _validate_threshold(threshold: object) -> float:
    """Require a finite non-boolean probability threshold in the closed unit interval."""
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not math.isfinite(float(threshold))
        or not 0.0 <= float(threshold) <= 1.0
    ):
        raise ValueError("threshold must be a finite real number in [0, 1]")
    return float(threshold)


def _positive_int(value: object, name: str) -> int:
    """Require a positive non-boolean integer codebook size."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


__all__ = ["AdaptiveCFRVQ", "AdaptiveOutput", "TokenPacket"]
