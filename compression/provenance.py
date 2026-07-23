"""Content-addressed provenance for discrete packets and calibration artifacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .format import TokenPacket


@dataclass(frozen=True)
class TokenRecord:
    """Stable sample ID paired with an in-memory packet for set-level hashing."""

    sample_id: str
    packet: TokenPacket


def packet_semantic_hash(packet: TokenPacket) -> str:
    """Hash every semantic v1 TokenPacket field in an unambiguous fixed order.

    NPZ is a ZIP container whose timestamps and ordering are not an inference
    property.  This function instead binds scalar metadata plus array dtype,
    shape and C-order payload bytes, thereby detecting any change that affects
    a decoder while ignoring storage-container variation.
    """
    if not isinstance(packet, TokenPacket):
        raise TypeError("packet must be a TokenPacket")
    digest = hashlib.sha256()
    _update_scalar(digest, "version", packet.version)
    _update_sequence(digest, "original_hw", packet.original_hw)
    _update_sequence(digest, "coarse_hw", packet.coarse_hw)
    _update_scalar(digest, "fine_scale", packet.fine_scale)
    _update_scalar(digest, "kc", packet.kc)
    _update_scalar(digest, "kf", packet.kf)
    _update_array(digest, "coarse_indices", packet.coarse_indices)
    _update_array(digest, "fine_mask_packed", packet.fine_mask_packed)
    _update_array(digest, "fine_indices", packet.fine_indices)
    _update_scalar(digest, "model_hash", packet.model_hash)
    return digest.hexdigest()


def token_set_manifest_hash(records: Sequence[TokenRecord]) -> str:
    """Hash a sample-ID keyed packet set independently of caller iteration order."""
    if not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of TokenRecord values")
    normalized: list[tuple[str, str]] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, TokenRecord):
            raise TypeError("records must contain TokenRecord values")
        if not record.sample_id:
            raise ValueError("TokenRecord sample_id must be non-empty")
        if record.sample_id in seen:
            raise ValueError(f"duplicate TokenRecord sample_id '{record.sample_id}'")
        seen.add(record.sample_id)
        normalized.append((record.sample_id, packet_semantic_hash(record.packet)))
    digest = hashlib.sha256()
    for sample_id, packet_hash in sorted(normalized, key=lambda item: item[0]):
        _update_scalar(digest, "sample_id", sample_id)
        _update_scalar(digest, "packet_semantic_hash", packet_hash)
    return digest.hexdigest()


def file_sha256(path: str | Path) -> str:
    """Return SHA-256 for one existing regular file without exposing its path."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"cannot hash missing file '{source}'")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(payload: Mapping[str, Any] | object) -> str:
    """Hash JSON-compatible metadata with sorted keys and compact separators."""
    value: Any
    if is_dataclass(payload):
        value = asdict(payload)
    else:
        value = payload
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise TypeError(f"payload is not canonical JSON serializable: {error}") from error
    return hashlib.sha256(encoded).hexdigest()


def _update_scalar(digest: Any, name: str, value: object) -> None:
    encoded_name = name.encode("utf-8")
    encoded_value = str(value).encode("utf-8")
    digest.update(len(encoded_name).to_bytes(4, "big"))
    digest.update(encoded_name)
    digest.update(len(encoded_value).to_bytes(8, "big"))
    digest.update(encoded_value)


def _update_sequence(digest: Any, name: str, value: Sequence[object]) -> None:
    _update_scalar(digest, name, json.dumps(list(value), separators=(",", ":")))


def _update_array(digest: Any, name: str, value: np.ndarray) -> None:
    array = np.asarray(value)
    contiguous = np.ascontiguousarray(array)
    _update_scalar(digest, f"{name}.dtype", contiguous.dtype.str)
    _update_scalar(digest, f"{name}.shape", json.dumps(list(contiguous.shape), separators=(",", ":")))
    payload = contiguous.tobytes(order="C")
    encoded_name = f"{name}.bytes".encode("utf-8")
    digest.update(len(encoded_name).to_bytes(4, "big"))
    digest.update(encoded_name)
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


__all__ = [
    "TokenRecord",
    "canonical_json_sha256",
    "file_sha256",
    "packet_semantic_hash",
    "token_set_manifest_hash",
]
