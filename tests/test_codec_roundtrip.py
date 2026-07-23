"""Round-trip and storage contracts for variable-size CA-CFRVQ packets."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from compression.bitrate import packet_bitrate, serialized_bits
from compression.format import TokenFormatError, load_packet, save_packet
from encode import encode_input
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


def test_direct_adaptive_reconstruction_equals_independent_packet_decode() -> None:
    """The direct VQ forward value must reproduce from its discrete packet exactly."""
    torch.manual_seed(19)
    model = AdaptiveCFRVQ(gate_initial_rate=0.5).cpu().eval()
    image = torch.rand(1, 3, 128, 128)

    direct = model(image, gate_mode="dynamic", threshold=0.5).reconstruction
    packet = model.encode_to_tokens(image, threshold=0.5)[0]
    decoded = model.decode_tokens([packet])

    assert torch.equal(direct, decoded)


def test_batched_direct_reconstruction_equals_batched_packet_decode() -> None:
    """Independent decode must preserve direct batch geometry through coarse upsampling."""
    torch.manual_seed(23)
    model = AdaptiveCFRVQ(gate_initial_rate=0.5).cpu().eval()
    images = torch.rand(2, 3, 128, 128)

    direct = model(images, gate_mode="dynamic", threshold=0.5).reconstruction
    packets = model.encode_to_tokens(images, threshold=0.5)
    decoded = model.decode_tokens(packets)

    assert torch.equal(direct, decoded)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA batch-geometry coverage")
def test_cuda_batched_direct_reconstruction_equals_packet_decode() -> None:
    """GPU decode must not change coarse-upsample batch geometry packet by packet."""
    torch.manual_seed(29)
    model = AdaptiveCFRVQ(gate_initial_rate=0.5).cuda().eval()
    images = torch.rand(2, 3, 128, 128, device="cuda")

    direct = model(images, gate_mode="dynamic", threshold=0.5).reconstruction
    packets = model.encode_to_tokens(images, threshold=0.5)
    decoded = model.decode_tokens(packets)

    assert torch.equal(direct, decoded)


def test_fast_cli_encoder_uses_the_configured_inference_batch_size(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fast exploratory encoding preserves the caller-configured batch geometry."""
    model = AdaptiveCFRVQ(coarse_codebook_size=8, fine_codebook_size=8).cpu().eval()
    observed_batch_sizes: list[int] = []
    original_encode = model.encode_to_tokens

    def record_batch(images: torch.Tensor, threshold: float = 0.5):
        observed_batch_sizes.append(int(images.shape[0]))
        return original_encode(images, threshold=threshold)

    monkeypatch.setattr("encode._load_adaptive_model", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(model, "encode_to_tokens", record_batch)
    source = tmp_path / "images"
    source.mkdir()
    for index in range(3):
        from PIL import Image

        Image.new("RGB", (24, 25), (index * 30, 40, 80)).save(source / f"{index}.png")

    result = encode_input(
        {
            "data": {"image_size": 128, "batch_size": 2},
            "inference": {
                "profile": "fast",
                "canonical_microbatch_size": None,
                "require_float32_model": True,
                "allow_legacy_threshold_file": False,
                "official_metrics_from_packets": True,
            },
        },
        tmp_path / "unused.pt",
        input_path=source,
        output_dir=tmp_path / "tokens_fast",
        device="cpu",
    )

    assert result.image_count == 3
    assert observed_batch_sizes == [2, 1]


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
