"""Portable discrete CA-CFRVQ token packets and bitrate accounting."""

from .bitrate import (
    BitrateReport,
    adaptive_token_bitrate,
    fixed_token_bitrate,
    packet_bitrate,
    serialized_bits,
)
from .format import (
    TOKEN_VERSION,
    TokenFormatError,
    TokenPacket,
    load_packet,
    model_hash_for_adaptive,
    save_packet,
)

__all__ = [
    "BitrateReport",
    "TOKEN_VERSION",
    "TokenFormatError",
    "TokenPacket",
    "adaptive_token_bitrate",
    "fixed_token_bitrate",
    "load_packet",
    "model_hash_for_adaptive",
    "packet_bitrate",
    "save_packet",
    "serialized_bits",
]
"""Discrete token serialization, rates, and reproducibility provenance."""

from .format import TokenFormatError, TokenPacket
from .provenance import TokenRecord, packet_semantic_hash, token_set_manifest_hash

__all__ = [
    "TokenFormatError",
    "TokenPacket",
    "TokenRecord",
    "packet_semantic_hash",
    "token_set_manifest_hash",
]
