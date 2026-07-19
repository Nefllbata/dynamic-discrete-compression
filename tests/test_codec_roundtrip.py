"""Round-trip and storage contracts for variable-size CA-CFRVQ packets."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from compression.bitrate import packet_bitrate, serialized_bits
from compression.format import TokenFormatError, load_packet, save_packet
from models.adaptive_cfrvq import AdaptiveCFRVQ


def _set_constant_gate(
    monkeypatch: pytest.MonkeyPatch,
    model: AdaptiveCFRVQ,
    probability: float,
) -> None:
    """Make the encoder-side gate deterministically choose one binary state."""
    logit = torch.logit(torch.tensor(probability, dtype=torch.float32), eps=1e-6)

    def constant_forward(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = features.new_full((features.shape[0], 1, 8, 8), float(logit))
        return logits, torch.sigmoid(logits)

    monkeypatch.setattr(model.gate, "forward", constant_forward)


def test_packet_save_load_and_decode_are_equivalent(tmp_path: Path) -> None:
    """An NPZ packet decodes identically before and after strict safe loading."""
    torch.manual_seed(7)
    model = AdaptiveCFRVQ(gate_initial_rate=0.5).cpu().eval()
    packets = model.encode_to_tokens(torch.rand(2, 3, 128, 128), threshold=0.5)

    token_path = tmp_path / "packet.npz"
    save_packet(token_path, packets[0])
    restored = load_packet(token_path)

    memory_decoded = model.decode_tokens([packets[0]])
    file_decoded = model.decode_tokens([restored])

    torch.testing.assert_close(file_decoded, memory_decoded, rtol=0.0, atol=0.0)
    with np.load(token_path, allow_pickle=False) as archive:
        assert set(archive.files) == {
            "version",
            "original_hw",
            "coarse_hw",
            "fine_scale",
            "kc",
            "kf",
            "coarse_indices",
            "fine_mask_packed",
            "fine_indices",
            "model_hash",
        }
        assert all(
            array.dtype not in (np.dtype(np.float16), np.dtype(np.float32))
            for array in (archive[name] for name in archive.files)
        )


def test_zero_and_full_fine_packets_have_exact_costs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate decisions produce exactly zero or all 256 variable fine IDs."""
    image = torch.rand(1, 3, 128, 128)

    zero_model = AdaptiveCFRVQ().cpu().eval()
    _set_constant_gate(monkeypatch, zero_model, 0.0)
    zero_packet = zero_model.encode_to_tokens(image)[0]
    zero_cost = packet_bitrate(zero_packet)
    assert zero_packet.fine_indices.shape == (0,)
    assert zero_cost.selected_groups == 0
    assert zero_cost.token_count == 64
    assert zero_cost.token_bits == 64 * 9
    assert zero_cost.mask_bits == 64
    assert zero_cost.core_bits == 640

    full_model = AdaptiveCFRVQ().cpu().eval()
    _set_constant_gate(monkeypatch, full_model, 1.0)
    full_packet = full_model.encode_to_tokens(image)[0]
    full_cost = packet_bitrate(full_packet)
    assert full_packet.fine_indices.shape == (256,)
    assert full_cost.selected_groups == 64
    assert full_cost.token_count == 320
    assert full_cost.core_bits == 2944
    assert full_cost.bpp == pytest.approx(2944 / (128 * 128))


def test_malformed_packets_and_model_hash_are_rejected(tmp_path: Path) -> None:
    """Malformed variable lengths and a foreign model fingerprint fail clearly."""
    model = AdaptiveCFRVQ().cpu().eval()
    packet = model.encode_to_tokens(torch.rand(1, 3, 128, 128))[0]

    with pytest.raises(TokenFormatError, match="model_hash"):
        model.decode_tokens([replace(packet, model_hash="0" * 64)])

    bad_path = tmp_path / "bad-length.npz"
    np.savez(
        bad_path,
        version=np.asarray(packet.version, dtype=np.uint16),
        original_hw=np.asarray(packet.original_hw, dtype=np.uint16),
        coarse_hw=np.asarray(packet.coarse_hw, dtype=np.uint8),
        fine_scale=np.asarray(packet.fine_scale, dtype=np.uint8),
        kc=np.asarray(packet.kc, dtype=np.uint16),
        kf=np.asarray(packet.kf, dtype=np.uint16),
        coarse_indices=packet.coarse_indices,
        fine_mask_packed=np.zeros(8, dtype=np.uint8),
        fine_indices=np.asarray([0], dtype=np.uint16),
        model_hash=np.asarray(packet.model_hash, dtype="<U64"),
    )
    with pytest.raises(TokenFormatError, match="divisible by 4"):
        load_packet(bad_path)

    token_path = tmp_path / "valid.npz"
    save_packet(token_path, packet)
    assert serialized_bits(token_path) == token_path.stat().st_size * 8
