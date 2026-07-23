"""Single-image canonical inference helpers for adaptive token packets.

The public adaptive model intentionally keeps its training-facing ``forward``
contract small.  This module supplies the stricter deployment contract: every
input image takes the complete encoder-to-packet route on its own, in an
FP32/deterministic context.  In particular, it never obtains gate scores from
a larger encoder batch and then splits the result afterwards.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
from typing import Any

import torch
from torch.nn import functional as functional

from compression.format import TokenPacket
from models.adaptive_cfrvq import AdaptiveCFRVQ

from .profile import canonical_inference_context, canonicalize_images


@dataclass(frozen=True)
class CanonicalGateRecord:
    """Per-image FP32 gate diagnostics produced by canonical inference."""

    sample_id: str
    gate_scores: torch.Tensor
    gate_logits: torch.Tensor
    coarse_indices: torch.LongTensor
    fine_indices_dense: torch.LongTensor
    input_tensor_hash: str


def canonical_encode_batch(
    model: AdaptiveCFRVQ,
    images: torch.Tensor,
    threshold: float,
    sample_ids: Sequence[str] | None = None,
) -> list[TokenPacket]:
    """Encode any outer batch as exactly ordered, canonical one-image packets.

    Args:
        model: A loaded adaptive CA-CFRVQ model.
        images: A floating NCHW image batch on the model device or CPU.
        threshold: Hard gate probability threshold.
        sample_ids: Optional stable IDs, validated only to protect ordering
            mistakes made by callers.

    Returns:
        One :class:`~compression.format.TokenPacket` per input, in input order.
    """
    _validate_images_and_ids(model, images, sample_ids)
    device = _model_device(model)
    packets: list[TokenPacket] = []
    with canonical_inference_context(model, device):
        for index in range(images.shape[0]):
            image = canonicalize_images(images[index : index + 1].contiguous(), device)
            encoded = model.encode_to_tokens(image, threshold=float(threshold))
            if len(encoded) != 1:  # Defensive: public codec API must preserve B=1.
                raise RuntimeError("canonical single-image encode did not return exactly one packet")
            packets.append(encoded[0])
    if len(packets) != images.shape[0]:  # pragma: no cover - defensive invariant
        raise RuntimeError("canonical packet count does not match the input batch")
    return packets


def canonical_collect_gate_scores(
    model: AdaptiveCFRVQ,
    images: torch.Tensor,
    sample_ids: Sequence[str] | None = None,
) -> list[CanonicalGateRecord]:
    """Collect FP32 gate scores and dense token candidates one image at a time.

    ``fine_indices_dense`` intentionally contains candidates at *all* 16-by-16
    positions.  Selection is performed later using the immutable calibrated
    threshold, so calibration itself cannot depend on an outer DataLoader batch
    size.
    """
    _validate_images_and_ids(model, images, sample_ids)
    device = _model_device(model)
    ids = list(sample_ids) if sample_ids is not None else [str(index) for index in range(images.shape[0])]
    records: list[CanonicalGateRecord] = []
    with canonical_inference_context(model, device):
        for index, sample_id in enumerate(ids):
            image = canonicalize_images(images[index : index + 1].contiguous(), device)
            stages = _collect_single_image_stages(model, image)
            records.append(
                CanonicalGateRecord(
                    sample_id=sample_id,
                    gate_scores=stages["gate_scores"].detach().to(device="cpu", dtype=torch.float32).contiguous(),
                    gate_logits=stages["gate_logits"].detach().to(device="cpu", dtype=torch.float32).contiguous(),
                    coarse_indices=stages["coarse_indices"].detach().to(device="cpu", dtype=torch.long).contiguous(),
                    fine_indices_dense=stages["fine_indices"].detach().to(device="cpu", dtype=torch.long).contiguous(),
                    input_tensor_hash=_tensor_hash(image),
                )
            )
    return records


def canonical_direct_reconstruction_batch(
    model: AdaptiveCFRVQ,
    images: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Return dynamic direct reconstructions through the same one-image route.

    This is diagnostic-only.  Official metrics must be measured from decoded
    packets, but this function makes the equality check explicit and reusable.
    """
    _validate_images_and_ids(model, images, None)
    device = _model_device(model)
    reconstructions: list[torch.Tensor] = []
    with canonical_inference_context(model, device):
        for index in range(images.shape[0]):
            image = canonicalize_images(images[index : index + 1].contiguous(), device)
            output = model(image, gate_mode="dynamic", threshold=float(threshold))
            reconstructions.append(output.reconstruction.detach())
    return torch.cat(reconstructions, dim=0)


def canonical_decode_packets(model: AdaptiveCFRVQ, packets: Sequence[TokenPacket]) -> torch.Tensor:
    """Decode packets one at a time under canonical numeric settings.

    The decoder may later be batched for fast exploratory display, but official
    packet-vs-direct equality follows the same B=1 convolution geometry as the
    encoder-side canonical path.  This function calls only ``decode_tokens``;
    the model's encoder and gate remain unused.
    """
    if not isinstance(packets, Sequence) or not packets:
        raise ValueError("packets must be a non-empty sequence")
    device = _model_device(model)
    decoded: list[torch.Tensor] = []
    with canonical_inference_context(model, device):
        for packet in packets:
            decoded.append(model.decode_tokens([packet]).detach())
    return torch.cat(decoded, dim=0)


def canonical_stage_tensors(
    model: AdaptiveCFRVQ,
    image: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return detached diagnostic stages for one image under canonical rules.

    The helper is intentionally not part of the frozen model interface.  It is
    used only by the determinism audit to identify the first divergent stage.
    """
    _validate_images_and_ids(model, image, None)
    if image.shape[0] != 1:
        raise ValueError("canonical_stage_tensors requires exactly one image")
    device = _model_device(model)
    with canonical_inference_context(model, device):
        stages = _collect_single_image_stages(
            model,
            canonicalize_images(image.contiguous(), device),
        )
    return {name: value.detach().to(device="cpu").contiguous() for name, value in stages.items()}


def _collect_single_image_stages(model: AdaptiveCFRVQ, image: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute all encoded stages for a B=1 image without changing model state."""
    z_f = model.encoder(image)
    z_c = model.coarse_head(z_f)
    coarse = model.coarse_quantizer(z_c)
    base = model.coarse_upsampler(coarse.quantized)
    residual = z_f - base.detach()
    gate_features = torch.cat(
        (
            functional.avg_pool2d(z_f, kernel_size=2, stride=2),
            functional.avg_pool2d(residual.abs(), kernel_size=2, stride=2),
        ),
        dim=1,
    )
    gate_logits, gate_scores = model.gate(gate_features)
    # Dense candidates deliberately use all sites.  Evaluation mode makes this
    # a pure nearest-neighbour lookup; EMA buffers are not touched.
    fine = model.fine_quantizer(residual, mask=None)
    return {
        "z_f": z_f,
        "z_c": z_c,
        "coarse_indices": coarse.indices,
        "base": base,
        "residual": residual,
        "fine_indices": fine.indices,
        "fine_quantized": fine.quantized,
        "gate_logits": gate_logits,
        "gate_scores": gate_scores,
    }


def _validate_images_and_ids(
    model: AdaptiveCFRVQ,
    images: torch.Tensor,
    sample_ids: Sequence[str] | None,
) -> None:
    """Validate outer-batch shape and stable-ID alignment before inference."""
    if not isinstance(model, AdaptiveCFRVQ):
        raise TypeError("canonical inference requires an AdaptiveCFRVQ model")
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("images must be a four-dimensional NCHW tensor")
    if images.shape[0] == 0:
        raise ValueError("images must contain at least one image")
    if not images.is_floating_point():
        raise ValueError("images must have a floating-point dtype")
    if sample_ids is not None:
        if len(sample_ids) != images.shape[0]:
            raise ValueError("sample_ids length must match the input batch size")
        if any(not isinstance(sample_id, str) or not sample_id for sample_id in sample_ids):
            raise ValueError("sample_ids must contain non-empty strings")


def _model_device(model: AdaptiveCFRVQ) -> torch.device:
    """Return the unique model parameter device with a useful empty-model error."""
    try:
        return next(model.parameters()).device
    except StopIteration as error:  # pragma: no cover - model always has parameters
        raise ValueError("canonical inference requires a model with parameters") from error


def _tensor_hash(tensor: torch.Tensor) -> str:
    """Hash dtype, shape and C-order float32 bytes of a transformed input tensor."""
    canonical = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    digest = hashlib.sha256()
    digest.update(str(canonical.dtype).encode("ascii"))
    digest.update(str(tuple(canonical.shape)).encode("ascii"))
    digest.update(canonical.numpy().tobytes(order="C"))
    return digest.hexdigest()


__all__ = [
    "CanonicalGateRecord",
    "canonical_collect_gate_scores",
    "canonical_direct_reconstruction_batch",
    "canonical_decode_packets",
    "canonical_encode_batch",
    "canonical_stage_tensors",
]
