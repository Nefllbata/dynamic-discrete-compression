"""Versioned provenance metadata for reproducible experiment checkpoints.

The historic checkpoint payload remains readable.  New training checkpoints add
this contract under ``metadata.checkpoint_contract``; formal evaluation paths
can require it without making old exploratory artifacts unloadable.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import torch


CHECKPOINT_CONTRACT_VERSION = 1
CANONICAL_PROFILE_VERSION = "canonical-v1"
REQUIRED_CONTRACT_FIELDS = (
    "schema_version",
    "model_name",
    "experiment_name",
    "phase",
    "epoch",
    "global_step",
    "git_commit",
    "git_dirty",
    "config_sha256",
    "train_manifest_sha256",
    "val_manifest_sha256",
    "model_state_sha256",
    "coarse_checkpoint_sha256",
    "fine_initial_centers_sha256",
    "fine_initialization_mode",
    "fine_recycling_enabled",
    "canonical_profile_version",
    "random_seed",
)


def config_sha256(config: Mapping[str, Any]) -> str:
    """Hash a resolved plain configuration with a stable JSON representation."""
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    return _json_sha256(_normalise_json(dict(config)))


def model_state_sha256(model_state: Mapping[str, Any]) -> str:
    """Hash state keys, tensor dtypes/shapes, and C-order CPU bytes deterministically."""
    if not isinstance(model_state, Mapping):
        raise TypeError("model_state must be a mapping")
    digest = hashlib.sha256()
    for name in sorted(model_state):
        value = model_state[name]
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise TypeError("model_state must map string names to torch.Tensor values")
        tensor = value.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(b"\0")
        digest.update(tensor.numpy().tobytes(order="C"))
        digest.update(b"\0")
    return digest.hexdigest()


def build_checkpoint_contract(
    *,
    config: Mapping[str, Any],
    model_state: Mapping[str, Any],
    epoch: int,
    global_step: int,
    phase: str | None,
    metadata: Mapping[str, Any],
) -> dict[str, object]:
    """Build the additive metadata written by every new trainer checkpoint."""
    if type(epoch) is not int or epoch < 0:
        raise ValueError("epoch must be a non-negative int")
    if type(global_step) is not int or global_step < 0:
        raise ValueError("global_step must be a non-negative int")
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    model = _mapping(config, "model")
    data = _mapping(config, "data")
    train = _mapping(config, "train")
    quantizer = config.get("quantizer")
    fine: Mapping[str, Any] = {}
    if isinstance(quantizer, Mapping):
        candidate = quantizer.get("fine")
        if isinstance(candidate, Mapping):
            fine = candidate
    initialization = fine.get("initialization")
    recycling = fine.get("recycling")
    initialization_mapping = initialization if isinstance(initialization, Mapping) else {}
    recycling_mapping = recycling if isinstance(recycling, Mapping) else {}
    lifecycle = metadata.get("codebook_lifecycle")
    lifecycle_mapping = lifecycle if isinstance(lifecycle, Mapping) else {}
    experiment = config.get("experiment")
    experiment_mapping = experiment if isinstance(experiment, Mapping) else {}
    manifest_dir = data.get("manifest_dir")
    if not isinstance(manifest_dir, str):
        raise ValueError("config.data.manifest_dir must be a string")
    seed = train.get("seed")
    if type(seed) is not int:
        raise ValueError("config.train.seed must be an int")
    mode = initialization_mapping.get("mode", "random")
    if not isinstance(mode, str):
        raise ValueError("quantizer.fine.initialization.mode must be a string")
    recycling_enabled = recycling_mapping.get("enabled", False)
    if not isinstance(recycling_enabled, bool):
        raise ValueError("quantizer.fine.recycling.enabled must be bool")
    model_name = model.get("name")
    if not isinstance(model_name, str):
        raise ValueError("config.model.name must be a string")
    experiment_name = experiment_mapping.get("name", model_name)
    if not isinstance(experiment_name, str):
        raise ValueError("config.experiment.name must be a string")
    resolved_phase = phase if phase is not None else ("fixed" if model_name == "fixed_vq" else "unknown")
    if not isinstance(resolved_phase, str):
        raise ValueError("phase must be a string or None")
    coarse_hash = metadata.get("coarse_checkpoint_sha256")
    fine_hash = lifecycle_mapping.get("fine_initialization_hash")
    return {
        "schema_version": CHECKPOINT_CONTRACT_VERSION,
        "model_name": model_name,
        "experiment_name": experiment_name,
        "phase": resolved_phase,
        "epoch": epoch,
        "global_step": global_step,
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "config_sha256": config_sha256(config),
        "train_manifest_sha256": _manifest_sha256(manifest_dir, "train.jsonl"),
        "val_manifest_sha256": _manifest_sha256(manifest_dir, "val.jsonl"),
        "model_state_sha256": model_state_sha256(model_state),
        "coarse_checkpoint_sha256": _optional_sha256(coarse_hash, "coarse_checkpoint_sha256"),
        "fine_initial_centers_sha256": _optional_sha256(fine_hash, "fine_initialization_hash"),
        "fine_initialization_mode": mode,
        "fine_recycling_enabled": recycling_enabled,
        "canonical_profile_version": CANONICAL_PROFILE_VERSION,
        "random_seed": seed,
    }


def validate_checkpoint_contract(
    checkpoint: Mapping[str, Any],
    *,
    expected_config: Mapping[str, Any] | None = None,
    require_current_schema: bool = False,
) -> Mapping[str, object] | None:
    """Validate additive provenance and optionally require a formal new checkpoint.

    Legacy payloads deliberately return ``None`` unless the caller is creating
    official output, where the missing schema is a clear rejection.
    """
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint must be a mapping")
    metadata = checkpoint.get("metadata")
    contract = metadata.get("checkpoint_contract") if isinstance(metadata, Mapping) else None
    if contract is None:
        if require_current_schema:
            raise ValueError("legacy checkpoint lacks checkpoint_contract required for formal runs")
        return None
    if not isinstance(contract, Mapping):
        raise ValueError("checkpoint metadata.checkpoint_contract must be a mapping")
    missing = [field for field in REQUIRED_CONTRACT_FIELDS if field not in contract]
    if missing:
        raise ValueError("checkpoint_contract missing required field(s): " + ", ".join(missing))
    if contract["schema_version"] != CHECKPOINT_CONTRACT_VERSION:
        raise ValueError(
            "checkpoint_contract schema_version is unsupported: "
            f"{contract['schema_version']!r}"
        )
    _validate_contract_types(contract)
    if expected_config is not None:
        expected_hash = config_sha256(expected_config)
        if contract["config_sha256"] != expected_hash:
            raise ValueError("checkpoint_contract config_sha256 does not match the active config")
    model_state = checkpoint.get("model")
    if isinstance(model_state, Mapping):
        actual_model_hash = model_state_sha256(model_state)
        if contract["model_state_sha256"] != actual_model_hash:
            raise ValueError("checkpoint_contract model_state_sha256 does not match checkpoint.model")
    return dict(contract)


def checkpoint_stage_filename(model_name: str, phase: str | None) -> str:
    """Return the frozen externally documented best-checkpoint filename."""
    if model_name == "fixed_vq" and phase is None:
        return "fixed_best.pt"
    if model_name != "adaptive_cfrvq":
        raise ValueError("unsupported model_name for checkpoint stage naming")
    names = {
        "full": "shared_full_best.pt",
        "static": "static_best.pt",
        "dynamic": "dynamic_best_budget.pt",
    }
    if phase not in names:
        raise ValueError("adaptive checkpoint phase must be full, static, or dynamic")
    return names[phase]


def _mapping(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"config.{name} must be a mapping")
    return value


def _manifest_sha256(manifest_dir: str, name: str) -> str | None:
    path = Path(manifest_dir).expanduser() / name
    if not path.is_file():
        return None
    return _file_sha256(path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_sha256(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character SHA256 string or None")
    if any(char not in "0123456789abcdef" for char in value.lower()):
        raise ValueError(f"{name} must be a hexadecimal SHA256 string")
    return value.lower()


def _validate_contract_types(contract: Mapping[str, Any]) -> None:
    for field in ("model_name", "experiment_name", "phase", "git_commit", "config_sha256", "model_state_sha256", "fine_initialization_mode", "canonical_profile_version"):
        if not isinstance(contract[field], str) or not contract[field]:
            raise ValueError(f"checkpoint_contract.{field} must be a non-empty string")
    for field in ("epoch", "global_step", "random_seed"):
        if type(contract[field]) is not int or int(contract[field]) < 0:
            raise ValueError(f"checkpoint_contract.{field} must be a non-negative int")
    for field in ("git_dirty", "fine_recycling_enabled"):
        if not isinstance(contract[field], bool):
            raise ValueError(f"checkpoint_contract.{field} must be bool")
    for field in ("config_sha256", "model_state_sha256", "train_manifest_sha256", "val_manifest_sha256", "coarse_checkpoint_sha256", "fine_initial_centers_sha256"):
        _optional_sha256(contract[field], field)


def _normalise_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalise_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_normalise_json(item) for item in value]
    if isinstance(value, list):
        return [_normalise_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _json_sha256(value: Any) -> str:
    try:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"configuration is not JSON-serializable for hashing: {error}") from error
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_commit() -> str:
    try:
        result = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result or "unknown"


def _git_dirty() -> bool:
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        return True


__all__ = [
    "CANONICAL_PROFILE_VERSION",
    "CHECKPOINT_CONTRACT_VERSION",
    "REQUIRED_CONTRACT_FIELDS",
    "build_checkpoint_contract",
    "checkpoint_stage_filename",
    "config_sha256",
    "model_state_sha256",
    "validate_checkpoint_contract",
]
