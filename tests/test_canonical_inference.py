"""CPU coverage for canonical single-image adaptive tokenization."""

from __future__ import annotations

import pytest
import torch

from compression.provenance import packet_semantic_hash
from inference.canonical import (
    canonical_decode_packets,
    canonical_direct_reconstruction_batch,
    canonical_encode_batch,
)
from models.adaptive_cfrvq import AdaptiveCFRVQ


def _model() -> AdaptiveCFRVQ:
    torch.manual_seed(17)
    return AdaptiveCFRVQ(
        embedding_dim=128,
        coarse_codebook_size=16,
        fine_codebook_size=16,
        gate_initial_rate=0.5,
    ).eval()


def test_canonical_encode_ignores_outer_batch_size() -> None:
    model = _model()
    images = torch.rand(2, 3, 128, 128)

    together = canonical_encode_batch(model, images, threshold=0.5, sample_ids=["a", "b"])
    separate = [
        canonical_encode_batch(model, image.unsqueeze(0), threshold=0.5, sample_ids=[sample_id])[0]
        for image, sample_id in zip(images, ("a", "b"), strict=True)
    ]

    for packet, expected in zip(together, separate, strict=True):
        assert packet.model_hash == expected.model_hash
        assert (packet.coarse_indices == expected.coarse_indices).all()
        assert (packet.fine_mask_packed == expected.fine_mask_packed).all()
        assert (packet.fine_indices == expected.fine_indices).all()


@pytest.mark.cuda
def test_external_batch_sizes_produce_identical_packets(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA canonical packet semantics are invariant to the caller batch size."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    # The canonical CUDA contract deliberately requires this process-level
    # setting.  Set it inside this GPU-specific test rather than weakening the
    # production guard for a normal ``pytest`` invocation on a CUDA host.
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    model = _model().cuda()
    images = torch.rand(2, 3, 128, 128, device="cuda")
    together = canonical_encode_batch(model, images, threshold=0.5, sample_ids=["a", "b"])
    separated = [
        canonical_encode_batch(model, images[index : index + 1], threshold=0.5, sample_ids=[sample_id])[0]
        for index, sample_id in enumerate(("a", "b"))
    ]
    assert [packet_semantic_hash(packet) for packet in together] == [
        packet_semantic_hash(packet) for packet in separated
    ]


def test_canonical_sample_order_is_preserved() -> None:
    model = _model()
    images = torch.rand(3, 3, 128, 128)
    ordered = canonical_encode_batch(model, images, threshold=0.5, sample_ids=["z", "a", "q"])
    individually = [
        canonical_encode_batch(model, images[index : index + 1], threshold=0.5)[0]
        for index in range(images.shape[0])
    ]

    for packet, expected in zip(ordered, individually, strict=True):
        assert (packet.coarse_indices == expected.coarse_indices).all()


def test_canonical_rejects_empty_batch() -> None:
    with pytest.raises(ValueError, match="at least one"):
        canonical_encode_batch(_model(), torch.empty(0, 3, 128, 128), threshold=0.5)


def test_canonical_does_not_update_ema() -> None:
    model = _model().train()
    before = {name: value.detach().clone() for name, value in model.named_buffers()}
    _ = canonical_encode_batch(model, torch.rand(1, 3, 128, 128), threshold=0.5)

    assert model.training
    for name, value in model.named_buffers():
        assert torch.equal(value, before[name]), name


def test_canonical_does_not_modify_checkpoint() -> None:
    """Canonical inference is read-only for the exact state a checkpoint stores."""
    model = _model()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    _ = canonical_encode_batch(model, torch.rand(1, 3, 128, 128), threshold=0.5)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_canonical_direct_and_packet_decode_match() -> None:
    """The official metric source reconstructs exactly the encoded latent path."""
    model = _model()
    images = torch.rand(1, 3, 128, 128)
    packets = canonical_encode_batch(model, images, threshold=0.5)
    direct = canonical_direct_reconstruction_batch(model, images, threshold=0.5)
    decoded = canonical_decode_packets(model, packets)
    assert torch.equal(direct, decoded)
