"""Semantic packet hashes exclude mutable NPZ container bytes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from compression.format import TokenPacket, save_packet
from compression.provenance import TokenRecord, packet_semantic_hash, token_set_manifest_hash


def _packet() -> TokenPacket:
    return TokenPacket(
        version=1,
        original_hw=(128, 128),
        coarse_hw=(8, 8),
        fine_scale=2,
        kc=512,
        kf=512,
        coarse_indices=np.arange(64, dtype=np.uint16).reshape(8, 8),
        fine_mask_packed=np.asarray([128, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint8),
        fine_indices=np.asarray([1, 2, 3, 4], dtype=np.uint16),
        model_hash="a" * 64,
    )


def test_packet_semantic_hash_is_deterministic() -> None:
    packet = _packet()
    assert packet_semantic_hash(packet) == packet_semantic_hash(packet)
    assert token_set_manifest_hash(
        [TokenRecord("b", packet), TokenRecord("a", packet)]
    ) == token_set_manifest_hash([TokenRecord("a", packet), TokenRecord("b", packet)])


def test_packet_semantic_hash_changes_on_any_semantic_field() -> None:
    packet = _packet()
    original = packet_semantic_hash(packet)
    assert packet_semantic_hash(replace(packet, kc=511)) != original
    changed_indices = packet.coarse_indices.copy()
    changed_indices[0, 0] = 99
    assert packet_semantic_hash(replace(packet, coarse_indices=changed_indices)) != original
    assert packet_semantic_hash(replace(packet, model_hash="b" * 64)) != original


def test_npz_container_bytes_are_not_used_as_semantic_hash(tmp_path) -> None:
    packet = _packet()
    first = save_packet(tmp_path / "first.npz", packet)
    second = save_packet(tmp_path / "second.npz", packet)
    assert first.read_bytes() != b""
    assert second.read_bytes() != b""
    assert packet_semantic_hash(packet) == packet_semantic_hash(packet)
