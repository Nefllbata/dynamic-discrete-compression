"""Logical token-cost accounting kept separate from NPZ container size."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path

from .format import TokenPacket, TokenFormatError, validate_packet


@dataclass(frozen=True)
class BitrateReport:
    """Logical and optional serialized cost of one validated token packet."""

    selected_groups: int
    token_count: int
    token_bits: int
    mask_bits: int
    core_bits: int
    metadata_bits: None
    bpp: float


def token_count(packet: TokenPacket) -> int:
    """Return 64 coarse IDs plus the variable number of stored fine IDs."""
    validate_packet(packet)
    return 64 + int(packet.fine_indices.size)


def selected_groups(packet: TokenPacket) -> int:
    """Return the number of active coarse groups represented by fine IDs."""
    validate_packet(packet)
    return int(packet.fine_indices.size) // 4


def packet_bitrate(packet: TokenPacket) -> BitrateReport:
    """Compute theoretical core bits without conflating them with NPZ bytes."""
    validate_packet(packet)
    groups = selected_groups(packet)
    count = token_count(packet)
    token_bits = 64 * _bits_per_index(packet.kc) + int(packet.fine_indices.size) * _bits_per_index(
        packet.kf
    )
    mask_bits = 64
    core_bits = token_bits + mask_bits
    pixels = packet.original_hw[0] * packet.original_hw[1]
    return BitrateReport(
        selected_groups=groups,
        token_count=count,
        token_bits=token_bits,
        mask_bits=mask_bits,
        core_bits=core_bits,
        metadata_bits=None,
        bpp=core_bits / pixels,
    )


def adaptive_token_bitrate(
    token_count_value: int,
    kc: int,
    kf: int,
    *,
    mask_bits: int,
    original_hw: tuple[int, int] = (128, 128),
) -> BitrateReport:
    """Return logical cost for one adaptive image without serializing a packet.

    ``token_count_value`` includes the fixed 64 coarse IDs and a multiple of
    four fine residual IDs.  ``mask_bits`` is an explicit side-information
    choice made by the caller: dynamic evaluation supplies 64, while coarse,
    full, and shared-static masks supply zero.
    """
    _validate_adaptive_token_count(token_count_value)
    _validate_codebook_size(kc, "kc")
    _validate_codebook_size(kf, "kf")
    _validate_nonnegative_int(mask_bits, "mask_bits")
    pixels = _pixel_count(original_hw)
    fine_count = token_count_value - 64
    token_bits = 64 * _bits_per_index(kc) + fine_count * _bits_per_index(kf)
    return BitrateReport(
        selected_groups=fine_count // 4,
        token_count=token_count_value,
        token_bits=token_bits,
        mask_bits=mask_bits,
        core_bits=token_bits + mask_bits,
        metadata_bits=None,
        bpp=(token_bits + mask_bits) / pixels,
    )


def fixed_token_bitrate(
    token_count_value: int,
    codebook_size: int,
    *,
    original_hw: tuple[int, int] = (128, 128),
) -> BitrateReport:
    """Return logical cost for fixed-grid VQ IDs with no mask side information."""
    _validate_positive_int(token_count_value, "token_count")
    _validate_codebook_size(codebook_size, "codebook_size")
    pixels = _pixel_count(original_hw)
    token_bits = token_count_value * _bits_per_index(codebook_size)
    return BitrateReport(
        selected_groups=0,
        token_count=token_count_value,
        token_bits=token_bits,
        mask_bits=0,
        core_bits=token_bits,
        metadata_bits=None,
        bpp=token_bits / pixels,
    )


def serialized_bits(path: str | Path) -> int:
    """Return the physical byte size of an existing NPZ container in bits."""
    if not isinstance(path, (str, Path)) or (isinstance(path, str) and not path):
        raise TokenFormatError("serialized token path must be a non-empty str or pathlib.Path")
    token_path = Path(path)
    if not token_path.exists():
        raise TokenFormatError(f"serialized token file does not exist: '{token_path}'")
    if not token_path.is_file():
        raise TokenFormatError(f"serialized token path must be a file, got '{token_path}'")
    try:
        return token_path.stat().st_size * 8
    except OSError as error:
        raise TokenFormatError(f"could not stat token file '{token_path}': {error}") from error


def _bits_per_index(codebook_size: int) -> int:
    """Return the fixed-width number of bits required for a codebook ID."""
    if codebook_size <= 0:  # Defensive after packet validation.
        raise TokenFormatError("codebook size must be positive")
    return math.ceil(math.log2(codebook_size))


def _validate_adaptive_token_count(value: int) -> None:
    """Require the 64-plus-four-times-groups adaptive token-count contract."""
    _validate_positive_int(value, "token_count")
    if value < 64 or (value - 64) % 4 != 0:
        raise TokenFormatError("adaptive token_count must equal 64 plus a multiple of 4")


def _validate_codebook_size(value: int, name: str) -> None:
    """Require an integer codebook cardinality for fixed-width accounting."""
    _validate_positive_int(value, name)


def _validate_nonnegative_int(value: int, name: str) -> None:
    """Require a non-boolean nonnegative integer field."""
    if type(value) is not int or value < 0:
        raise TokenFormatError(f"{name} must be a nonnegative integer")


def _validate_positive_int(value: int, name: str) -> None:
    """Require a non-boolean positive integer field."""
    if type(value) is not int or value <= 0:
        raise TokenFormatError(f"{name} must be a positive integer")


def _pixel_count(original_hw: tuple[int, int]) -> int:
    """Return a valid image-area denominator for reported bpp values."""
    if (
        not isinstance(original_hw, tuple)
        or len(original_hw) != 2
        or any(type(value) is not int or value <= 0 for value in original_hw)
    ):
        raise TokenFormatError("original_hw must be a pair of positive integers")
    return original_hw[0] * original_hw[1]


__all__ = [
    "BitrateReport",
    "adaptive_token_bitrate",
    "fixed_token_bitrate",
    "packet_bitrate",
    "selected_groups",
    "serialized_bits",
    "token_count",
]
