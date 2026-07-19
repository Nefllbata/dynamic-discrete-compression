"""Validated, pickle-free storage for variable-size CA-CFRVQ token packets."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING
import zipfile

import numpy as np
import torch

if TYPE_CHECKING:  # pragma: no cover - imported only for static type checking
    from models.adaptive_cfrvq import AdaptiveCFRVQ


TOKEN_VERSION = 1
_COARSE_HW = (8, 8)
_FINE_SCALE = 2
_ORIGINAL_HW = (128, 128)
_MASK_BITS = _COARSE_HW[0] * _COARSE_HW[1]
_MASK_PACKED_BYTES = _MASK_BITS // 8
_MODEL_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_PACKET_FIELDS = frozenset(
    {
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
)


class TokenFormatError(ValueError):
    """Raised when a discrete token packet or NPZ container violates the format."""


@dataclass(frozen=True)
class TokenPacket:
    """One CA-CFRVQ image represented only by discrete token data.

    The packet arrays use canonical unsigned integer dtypes and row-major
    layouts.  ``fine_indices`` contains four residual code IDs per selected
    coarse group, not a dense 16-by-16 index grid.
    """

    version: int
    original_hw: tuple[int, int]
    coarse_hw: tuple[int, int]
    fine_scale: int
    kc: int
    kf: int
    coarse_indices: np.ndarray
    fine_mask_packed: np.ndarray
    fine_indices: np.ndarray
    model_hash: str


def pack_fine_mask(group_mask: np.ndarray) -> np.ndarray:
    """Pack one binary 8-by-8 group mask in row-major, big-bit-order layout."""
    mask = np.asarray(group_mask)
    if mask.shape != _COARSE_HW:
        raise TokenFormatError(
            f"group mask must have shape {_COARSE_HW}, got {tuple(mask.shape)}"
        )
    if mask.dtype == np.bool_:
        binary = mask
    elif np.issubdtype(mask.dtype, np.integer):
        if not np.all((mask == 0) | (mask == 1)):
            raise TokenFormatError("group mask must contain only 0 or 1")
        binary = mask.astype(np.bool_, copy=False)
    else:
        raise TokenFormatError("group mask must be a boolean or integer array")
    return np.packbits(binary.reshape(-1), bitorder="big").astype(np.uint8, copy=False)


def unpack_fine_mask(fine_mask_packed: np.ndarray) -> np.ndarray:
    """Unpack the canonical eight-byte mask to a boolean 8-by-8 group grid."""
    packed = np.asarray(fine_mask_packed)
    if packed.dtype != np.dtype(np.uint8) or packed.shape != (_MASK_PACKED_BYTES,):
        raise TokenFormatError(
            "fine_mask_packed must be a uint8 array with shape "
            f"({_MASK_PACKED_BYTES},)"
        )
    return np.unpackbits(packed, bitorder="big", count=_MASK_BITS).reshape(_COARSE_HW).astype(
        np.bool_,
        copy=False,
    )


def validate_packet(
    packet: TokenPacket,
    *,
    expected_model_hash: str | None = None,
) -> None:
    """Validate all packet metadata, array dtypes, lengths, and optional hash.

    Args:
        packet: Packet to validate.
        expected_model_hash: When supplied, require an exact SHA-256 match.

    Raises:
        TokenFormatError: If any field cannot be decoded safely or is not
            compatible with the requested model.
    """
    if not isinstance(packet, TokenPacket):
        raise TokenFormatError("packet must be a TokenPacket")
    if type(packet.version) is not int or packet.version != TOKEN_VERSION:
        raise TokenFormatError(
            f"unsupported token version {packet.version!r}; supported version is {TOKEN_VERSION}"
        )
    _validate_hw(packet.original_hw, "original_hw", expected=_ORIGINAL_HW)
    _validate_hw(packet.coarse_hw, "coarse_hw", expected=_COARSE_HW)
    if type(packet.fine_scale) is not int or packet.fine_scale != _FINE_SCALE:
        raise TokenFormatError(f"fine_scale must be {_FINE_SCALE}")
    _validate_codebook_size(packet.kc, "kc")
    _validate_codebook_size(packet.kf, "kf")
    _validate_exact_array(
        packet.coarse_indices,
        "coarse_indices",
        dtype=np.uint16,
        shape=_COARSE_HW,
    )
    _validate_exact_array(
        packet.fine_mask_packed,
        "fine_mask_packed",
        dtype=np.uint8,
        shape=(_MASK_PACKED_BYTES,),
    )
    _validate_exact_array(
        packet.fine_indices,
        "fine_indices",
        dtype=np.uint16,
        shape=None,
    )
    if packet.fine_indices.ndim != 1:
        raise TokenFormatError("fine_indices must be a one-dimensional uint16 array")
    if packet.fine_indices.size % 4 != 0:
        raise TokenFormatError("fine_indices length must be divisible by 4")
    if packet.coarse_indices.size and int(packet.coarse_indices.max()) >= packet.kc:
        raise TokenFormatError("coarse_indices contain values outside [0, kc)")
    if packet.fine_indices.size and int(packet.fine_indices.max()) >= packet.kf:
        raise TokenFormatError("fine_indices contain values outside [0, kf)")
    selected_groups = int(unpack_fine_mask(packet.fine_mask_packed).sum())
    expected_fine_length = 4 * selected_groups
    if packet.fine_indices.size != expected_fine_length:
        raise TokenFormatError(
            "fine_indices length must equal 4 times the selected mask groups; "
            f"got {packet.fine_indices.size} IDs for {selected_groups} groups"
        )
    if not isinstance(packet.model_hash, str) or not _MODEL_HASH_RE.fullmatch(packet.model_hash):
        raise TokenFormatError("model_hash must be a lowercase 64-character SHA-256 hex string")
    if expected_model_hash is not None:
        if not isinstance(expected_model_hash, str) or not _MODEL_HASH_RE.fullmatch(
            expected_model_hash
        ):
            raise TokenFormatError("expected model_hash must be a SHA-256 hex string")
        if packet.model_hash != expected_model_hash:
            raise TokenFormatError(
                "packet model_hash does not match the loaded model; use a compatible "
                "checkpoint or explicitly allow the mismatch in the CLI"
            )


def save_packet(path: str | Path, packet: TokenPacket) -> Path:
    """Write one validated packet to a pickle-free ``.npz`` file.

    The fields are deliberately written as simple numeric arrays and a Unicode
    scalar.  No object arrays, feature maps, embeddings, or source image bytes
    can enter this format through this function.
    """
    target = _validate_npz_path(path, must_exist=False)
    validate_packet(packet)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise TokenFormatError(
            f"could not create token directory '{target.parent}': {error}"
        ) from error
    if target.exists() and target.is_dir():
        raise TokenFormatError(f"token path must be a file, got directory '{target}'")
    try:
        np.savez(
            target,
            version=np.asarray(packet.version, dtype=np.uint16),
            original_hw=np.asarray(packet.original_hw, dtype=np.uint16),
            coarse_hw=np.asarray(packet.coarse_hw, dtype=np.uint8),
            fine_scale=np.asarray(packet.fine_scale, dtype=np.uint8),
            kc=np.asarray(packet.kc, dtype=np.uint16),
            kf=np.asarray(packet.kf, dtype=np.uint16),
            coarse_indices=packet.coarse_indices,
            fine_mask_packed=packet.fine_mask_packed,
            fine_indices=packet.fine_indices,
            model_hash=np.asarray(packet.model_hash, dtype="<U64"),
        )
    except (OSError, ValueError, TypeError) as error:
        raise TokenFormatError(f"could not save token packet '{target}': {error}") from error
    return target


def load_packet(path: str | Path) -> TokenPacket:
    """Load one strict pickle-free NPZ token file and validate it fully."""
    source = _validate_npz_path(path, must_exist=True)
    if not source.is_file():
        raise TokenFormatError(f"token path must be a file, got '{source}'")
    try:
        with np.load(source, allow_pickle=False) as archive:
            fields = frozenset(archive.files)
            missing = sorted(_PACKET_FIELDS.difference(fields))
            unexpected = sorted(fields.difference(_PACKET_FIELDS))
            if missing or unexpected:
                details: list[str] = []
                if missing:
                    details.append(f"missing fields: {', '.join(missing)}")
                if unexpected:
                    details.append(f"unexpected fields: {', '.join(unexpected)}")
                raise TokenFormatError("invalid token fields: " + "; ".join(details))
            arrays = {name: archive[name].copy() for name in _PACKET_FIELDS}
    except TokenFormatError:
        raise
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise TokenFormatError(f"could not load token packet '{source}': {error}") from error

    try:
        packet = TokenPacket(
            version=_load_scalar(arrays["version"], "version", np.uint16),
            original_hw=_load_tuple(arrays["original_hw"], "original_hw", np.uint16),
            coarse_hw=_load_tuple(arrays["coarse_hw"], "coarse_hw", np.uint8),
            fine_scale=_load_scalar(arrays["fine_scale"], "fine_scale", np.uint8),
            kc=_load_scalar(arrays["kc"], "kc", np.uint16),
            kf=_load_scalar(arrays["kf"], "kf", np.uint16),
            coarse_indices=arrays["coarse_indices"],
            fine_mask_packed=arrays["fine_mask_packed"],
            fine_indices=arrays["fine_indices"],
            model_hash=_load_hash(arrays["model_hash"]),
        )
        validate_packet(packet)
    except TokenFormatError:
        raise
    except (TypeError, ValueError) as error:
        raise TokenFormatError(f"invalid token packet '{source}': {error}") from error
    return packet


def model_hash_for_adaptive(model: AdaptiveCFRVQ) -> str:
    """Fingerprint the adaptive decoder-side structure and checkpoint parameters.

    Only the parameters needed by token decoding participate: decoder,
    coarse-upsample path, and both codebook embeddings.  The resulting hash is
    stable across machines and deliberately does not include a checkpoint path.
    """
    required_attributes = (
        "embedding_dim",
        "coarse_codebook_size",
        "fine_codebook_size",
        "state_dict",
    )
    if any(not hasattr(model, attribute) for attribute in required_attributes):
        raise TokenFormatError("model is not a compatible AdaptiveCFRVQ instance")
    embedding_dim = getattr(model, "embedding_dim")
    kc = getattr(model, "coarse_codebook_size")
    kf = getattr(model, "fine_codebook_size")
    if type(embedding_dim) is not int or type(kc) is not int or type(kf) is not int:
        raise TokenFormatError("adaptive model has invalid structural attributes")
    _validate_codebook_size(kc, "model coarse_codebook_size")
    _validate_codebook_size(kf, "model fine_codebook_size")

    try:
        state = model.state_dict()
    except Exception as error:  # pragma: no cover - defensive for custom modules
        raise TokenFormatError(f"could not read model state for model_hash: {error}") from error
    selected_names = sorted(
        name
        for name in state
        if name.startswith("decoder.")
        or name.startswith("coarse_upsampler.")
        or name in {
            "coarse_quantizer.embedding.weight",
            "fine_quantizer.embedding.weight",
        }
    )
    required_state_names = {
        "coarse_quantizer.embedding.weight",
        "fine_quantizer.embedding.weight",
    }
    if not required_state_names.issubset(selected_names) or not any(
        name.startswith("decoder.") for name in selected_names
    ):
        raise TokenFormatError("adaptive model lacks required decoder-side state for model_hash")

    digest = hashlib.sha256()
    structure = {
        "codec": "ca-cfrvq-token-v1",
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "embedding_dim": embedding_dim,
        "coarse_codebook_size": kc,
        "fine_codebook_size": kf,
        "coarse_hw": _COARSE_HW,
        "fine_scale": _FINE_SCALE,
        "original_hw": _ORIGINAL_HW,
    }
    digest.update(json.dumps(structure, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for name in selected_names:
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise TokenFormatError(f"model state '{name}' must be a tensor for model_hash")
        tensor = value.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(tuple(tensor.shape)).encode("ascii"))
        try:
            digest.update(tensor.view(torch.uint8).numpy().tobytes(order="C"))
        except (RuntimeError, TypeError) as error:
            raise TokenFormatError(
                f"could not serialize model tensor '{name}' for model_hash: {error}"
            ) from error
    return digest.hexdigest()


def _validate_npz_path(path: str | Path, *, must_exist: bool) -> Path:
    """Normalize one NPZ path and retain user-facing format errors."""
    if not isinstance(path, (str, Path)) or (isinstance(path, str) and not path):
        raise TokenFormatError("token path must be a non-empty str or pathlib.Path")
    resolved = Path(path)
    if resolved.name in {"", "."} or resolved.suffix.lower() != ".npz":
        raise TokenFormatError("token path must end in '.npz'")
    if must_exist and not resolved.exists():
        raise TokenFormatError(f"token file does not exist: '{resolved}'")
    return resolved


def _validate_hw(
    value: tuple[int, int],
    name: str,
    *,
    expected: tuple[int, int],
) -> None:
    """Require the exact fixed CA-CFRVQ packet geometry."""
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(type(item) is not int or item <= 0 for item in value)
    ):
        raise TokenFormatError(f"{name} must be a pair of positive Python integers")
    if value != expected:
        raise TokenFormatError(f"{name} must equal {expected}, got {value}")


def _validate_codebook_size(value: int, name: str) -> None:
    """Check a codebook size representable by uint16 token IDs."""
    if type(value) is not int or not 1 <= value <= int(np.iinfo(np.uint16).max):
        raise TokenFormatError(f"{name} must be an integer in [1, 65535]")


def _validate_exact_array(
    value: object,
    name: str,
    *,
    dtype: type[np.generic],
    shape: tuple[int, ...] | None,
) -> None:
    """Reject noncanonical packet arrays before their data are interpreted."""
    if not isinstance(value, np.ndarray):
        raise TokenFormatError(f"{name} must be a numpy.ndarray")
    if value.dtype != np.dtype(dtype):
        raise TokenFormatError(f"{name} must have dtype {np.dtype(dtype).name}")
    if shape is not None and value.shape != shape:
        raise TokenFormatError(f"{name} must have shape {shape}, got {value.shape}")


def _load_scalar(array: np.ndarray, name: str, dtype: type[np.generic]) -> int:
    """Read one canonical scalar array from an NPZ field."""
    if array.dtype != np.dtype(dtype) or array.shape != ():
        raise TokenFormatError(f"{name} must be a scalar {np.dtype(dtype).name} array")
    return int(array.item())


def _load_tuple(array: np.ndarray, name: str, dtype: type[np.generic]) -> tuple[int, int]:
    """Read one two-element canonical integer vector from an NPZ field."""
    if array.dtype != np.dtype(dtype) or array.shape != (2,):
        raise TokenFormatError(f"{name} must be a {np.dtype(dtype).name} array with shape (2,)")
    return (int(array[0]), int(array[1]))


def _load_hash(array: np.ndarray) -> str:
    """Read a fixed-width Unicode or byte SHA-256 scalar without pickle support."""
    if array.shape != () or array.dtype.kind not in {"U", "S"}:
        raise TokenFormatError("model_hash must be a scalar fixed-width Unicode or bytes array")
    raw = array.item()
    if isinstance(raw, bytes):
        try:
            return raw.decode("ascii")
        except UnicodeDecodeError as error:
            raise TokenFormatError("model_hash bytes must be ASCII") from error
    if not isinstance(raw, str):  # pragma: no cover - NumPy kind check above
        raise TokenFormatError("model_hash must decode to str")
    return raw


__all__ = [
    "TOKEN_VERSION",
    "TokenFormatError",
    "TokenPacket",
    "load_packet",
    "model_hash_for_adaptive",
    "pack_fine_mask",
    "save_packet",
    "unpack_fine_mask",
    "validate_packet",
]
