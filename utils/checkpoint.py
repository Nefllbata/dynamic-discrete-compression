"""Checkpoint persistence and resume helpers for fixed-VQ training."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
from numbers import Real
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import torch
from torch import nn

from utils.checkpoint_contract import build_checkpoint_contract


_REQUIRED_CHECKPOINT_FIELDS = frozenset(
    {
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "epoch",
        "global_step",
        "config",
        "best_metric",
        "rng_state",
    }
)
_PHASE_STATE_FIELDS = (
    "phase_name",
    "epoch_in_phase",
    "target_rate_current",
    "lambda_budget_current",
    "gate_threshold",
)
_MODEL_COMPATIBILITY_FIELDS_BY_NAME: dict[str, tuple[str, ...]] = {
    "fixed_vq": (
        "name",
        "embedding_dim",
        "codebook_size",
        "ema_decay",
        "commitment_beta",
        "dead_code_threshold",
    ),
    "adaptive_cfrvq": (
        "name",
        "embedding_dim",
        "coarse_codebook_size",
        "fine_codebook_size",
        "ema_decay",
        "commitment_beta",
        "dead_code_threshold",
    ),
}


def capture_rng_state() -> dict[str, object]:
    """Capture Python, CPU Torch, and available CUDA RNG states.

    Tensor RNG state is cloned so later sampling cannot mutate the state stored in
    an in-memory checkpoint payload.
    """
    state: dict[str, object] = {
        "python": deepcopy(random.getstate()),
        "torch": torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [rng_state.clone() for rng_state in torch.cuda.get_rng_state_all()]
    return state


def restore_rng_state(state: Mapping[str, object]) -> None:
    """Restore a state returned by :func:`capture_rng_state`.

    CUDA state is restored only when CUDA is available on the current machine, so
    a GPU-generated checkpoint remains resumable on CPU.

    Args:
        state: Mapping holding ``python`` and ``torch`` RNG states and optionally
            a ``cuda`` list of RNG states.

    Raises:
        ValueError: If required state is absent or malformed.
    """
    if not isinstance(state, Mapping):
        raise ValueError("rng_state must be a mapping")
    python_state = _require_mapping_key(state, "python", "rng_state")
    torch_state = _require_mapping_key(state, "torch", "rng_state")
    if not isinstance(torch_state, torch.Tensor):
        raise ValueError("rng_state.torch must be a torch.Tensor")

    try:
        python_probe = random.Random()
        python_probe.setstate(deepcopy(python_state))
    except (TypeError, ValueError) as error:
        raise ValueError("rng_state.python is not a valid Python RNG state") from error
    try:
        cpu_torch_state = torch_state.detach().cpu()
        cpu_probe = torch.Generator(device="cpu")
        cpu_probe.set_state(cpu_torch_state)
    except Exception as error:
        raise ValueError("rng_state.torch is not a valid CPU Torch RNG state") from error

    cuda_states: list[torch.Tensor] | None = None
    if "cuda" in state and torch.cuda.is_available():
        cuda_state = state["cuda"]
        if not isinstance(cuda_state, (list, tuple)) or not all(
            isinstance(item, torch.Tensor) for item in cuda_state
        ):
            raise ValueError("rng_state.cuda must be a sequence of torch.Tensor values")
        cuda_device_count = torch.cuda.device_count()
        if len(cuda_state) != cuda_device_count:
            raise ValueError(
                "rng_state.cuda state count does not match current CUDA device count: "
                f"checkpoint={len(cuda_state)}, current={cuda_device_count}"
            )
        cuda_states = []
        for index, saved_cuda_state in enumerate(cuda_state):
            try:
                cuda_state_for_device = saved_cuda_state.detach().cpu()
                cuda_probe = torch.Generator(device=f"cuda:{index}")
                cuda_probe.set_state(cuda_state_for_device)
            except Exception as error:
                raise ValueError(
                    f"rng_state.cuda[{index}] is not a valid CUDA RNG state"
                ) from error
            cuda_states.append(cuda_state_for_device)

    previous_python_state = deepcopy(random.getstate())
    previous_torch_state = torch.get_rng_state().clone()
    previous_cuda_states: list[torch.Tensor] | None = None
    if cuda_states is not None:
        try:
            previous_cuda_states = [
                rng_state.clone() for rng_state in torch.cuda.get_rng_state_all()
            ]
        except Exception as error:
            raise ValueError("could not snapshot current CUDA RNG state before restore") from error

    cuda_application_started = False
    try:
        random.setstate(deepcopy(python_state))
        torch.set_rng_state(cpu_torch_state)
        if cuda_states is not None:
            cuda_application_started = True
            torch.cuda.set_rng_state_all(cuda_states)
    except Exception as error:
        _restore_rng_snapshot(
            python_state=previous_python_state,
            torch_state=previous_torch_state,
            cuda_states=previous_cuda_states,
        )
        if cuda_application_started:
            raise ValueError(
                "rng_state.cuda could not be applied; prior RNG states were restored"
            ) from error
        raise ValueError("rng_state could not be restored; prior RNG states were restored") from error


def _restore_rng_snapshot(
    *,
    python_state: object,
    torch_state: torch.Tensor,
    cuda_states: list[torch.Tensor] | None,
) -> None:
    """Best-effort rollback for a partially applied global RNG restore."""
    try:
        random.setstate(deepcopy(python_state))
    except Exception:
        pass
    try:
        torch.set_rng_state(torch_state)
    except Exception:
        pass
    if cuda_states is not None:
        try:
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    global_step: int,
    config: Mapping[str, Any],
    best_metric: float,
    dataloader_state: Mapping[str, Any] | None = None,
    phase_state: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save all state required to resume fixed-VQ training.

    Args:
        path: Destination checkpoint file. Its parent is created if necessary.
        model: Model whose strict ``state_dict`` will be saved.
        optimizer: Optimizer with a ``state_dict`` method.
        scheduler: Learning-rate scheduler with a ``state_dict`` method.
        scaler: GradScaler with a ``state_dict`` method.
        epoch: Completed epoch index, which must be nonnegative.
        global_step: Completed optimizer-step count, which must be nonnegative.
        config: Complete loaded configuration mapping.
        best_metric: Best validation total loss seen so far. ``+inf`` is accepted
            for an initial checkpoint, but ``NaN`` is rejected.
        dataloader_state: Optional private loader-generator state required by a
            trainer for exact epoch-boundary resume. It is stored as an additive
            checkpoint field and does not change the required checkpoint schema.
        phase_state: Optional validated adaptive phase snapshot. Its five values
            are saved as direct additive top-level checkpoint fields so schedule
            resume checks can inspect them without changing the historic schema.
        metadata: Optional additive trainer metadata, such as gate-reset and
            dynamic checkpoint-selection state.

    Returns:
        The normalized destination path.

    Raises:
        ValueError: If metadata or a component does not satisfy the checkpoint
            contract.
        OSError: If the destination cannot be created or written.
    """
    checkpoint_path = _validate_checkpoint_path(path)
    _validate_nonnegative_int(epoch, "epoch")
    _validate_nonnegative_int(global_step, "global_step")
    metric = _validate_metric(best_metric)
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    if dataloader_state is not None and not isinstance(dataloader_state, Mapping):
        raise ValueError("dataloader_state must be a mapping or None")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping or None")
    copied_phase_state = _validate_phase_state(phase_state, "phase_state")

    try:
        copied_config = deepcopy(dict(config))
        rng_state = deepcopy(capture_rng_state())
        copied_dataloader_state = (
            None
            if dataloader_state is None
            else deepcopy(dict(dataloader_state))
        )
        copied_phase_state = (
            None
            if copied_phase_state is None
            else deepcopy(copied_phase_state)
        )
        copied_metadata = None if metadata is None else deepcopy(dict(metadata))
    except Exception as error:  # pragma: no cover - defensive for exotic mappings
        raise ValueError(
            "config, rng_state, and dataloader_state must be deep-copyable"
        ) from error

    payload: dict[str, object] = {
        "model": _copy_state_dict(model, "model"),
        "optimizer": _copy_state_dict(optimizer, "optimizer"),
        "scheduler": _copy_state_dict(scheduler, "scheduler"),
        "scaler": _copy_state_dict(scaler, "scaler"),
        "epoch": epoch,
        "global_step": global_step,
        "config": copied_config,
        "best_metric": metric,
        "rng_state": rng_state,
    }
    if copied_dataloader_state is not None:
        payload["dataloader"] = copied_dataloader_state
    if copied_phase_state is not None:
        payload.update(copied_phase_state)
    # New checkpoints always carry provenance.  Existing readers still accept
    # legacy payloads without this additive metadata field.
    contract_metadata: dict[str, object] = (
        {} if copied_metadata is None else copied_metadata
    )
    phase_name = None if copied_phase_state is None else str(copied_phase_state["phase_name"])
    contract_metadata["checkpoint_contract"] = build_checkpoint_contract(
        config=copied_config,
        model_state=payload["model"],
        epoch=epoch,
        global_step=global_step,
        phase=phase_name,
        metadata=contract_metadata,
    )
    payload["metadata"] = contract_metadata

    try:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise OSError(
            f"Could not create checkpoint directory '{checkpoint_path.parent}': {error}"
        ) from error
    if checkpoint_path.exists() and checkpoint_path.is_dir():
        raise ValueError(f"Checkpoint path must name a file, got directory '{checkpoint_path}'")

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{checkpoint_path.name}.",
            suffix=".tmp",
            dir=checkpoint_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            torch.save(payload, temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, checkpoint_path)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise OSError(f"Could not save checkpoint '{checkpoint_path}': {error}") from error
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device | None = "cpu",
) -> dict[str, Any]:
    """Load and validate a checkpoint mapping without restoring it.

    Args:
        path: Existing checkpoint file.
        map_location: Location forwarded to :func:`torch.load`.

    Returns:
        A mutable dictionary containing the validated checkpoint payload.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: If the path or decoded payload violates the checkpoint format.
        RuntimeError: If PyTorch cannot deserialize the checkpoint.
    """
    checkpoint_path = _validate_checkpoint_path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file does not exist: '{checkpoint_path}'")
    if not checkpoint_path.is_file():
        raise ValueError(f"Checkpoint path must be a file, got '{checkpoint_path}'")

    try:
        try:
            loaded = torch.load(
                checkpoint_path,
                map_location=map_location,
                weights_only=False,
            )
        except TypeError:
            # ``weights_only`` was introduced after the minimum supported Torch.
            loaded = torch.load(checkpoint_path, map_location=map_location)
    except Exception as error:
        raise RuntimeError(f"Could not load checkpoint '{checkpoint_path}': {error}") from error

    if not isinstance(loaded, Mapping):
        raise ValueError(
            f"Checkpoint '{checkpoint_path}' must contain a mapping, got "
            f"{type(loaded).__name__}"
        )
    checkpoint = dict(loaded)
    _validate_checkpoint_mapping(checkpoint, source=f"Checkpoint '{checkpoint_path}'")
    return checkpoint


def validate_checkpoint_compatibility(
    checkpoint_config: Mapping[str, Any],
    current_config: Mapping[str, Any],
) -> None:
    """Reject a resume when a registered model's frozen structure differs.

    Optimizer and logging controls remain resume-compatible.  CA-CFRVQ gate
    execution settings are intentionally excluded: they change runtime token
    selection, not the serialized model structure.
    """
    checkpoint_model = _model_mapping(checkpoint_config, "checkpoint_config")
    current_model = _model_mapping(current_config, "current_config")
    checkpoint_name = _model_value(checkpoint_model, "name", "checkpoint_config")
    current_name = _model_value(current_model, "name", "current_config")
    if checkpoint_name != current_name:
        raise ValueError(
            "Checkpoint model configuration is incompatible at 'model.name': "
            f"checkpoint={checkpoint_name!r}, current={current_name!r}"
        )
    if not isinstance(current_name, str) or current_name not in _MODEL_COMPATIBILITY_FIELDS_BY_NAME:
        supported = ", ".join(sorted(_MODEL_COMPATIBILITY_FIELDS_BY_NAME))
        raise ValueError(
            "Checkpoint model configuration has unsupported 'model.name' "
            f"{current_name!r}; supported values are {supported}"
        )
    for field in _MODEL_COMPATIBILITY_FIELDS_BY_NAME[current_name]:
        checkpoint_value = _model_value(checkpoint_model, field, "checkpoint_config")
        current_value = _model_value(current_model, field, "current_config")
        if checkpoint_value != current_value:
            raise ValueError(
                "Checkpoint model configuration is incompatible at "
                f"'model.{field}': checkpoint={checkpoint_value!r}, "
                f"current={current_value!r}"
            )


def restore_training_state(
    checkpoint: Mapping[str, Any],
    *,
    model: nn.Module,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    current_config: Mapping[str, Any],
) -> tuple[int, int, float]:
    """Strictly restore all training state and return resume metadata.

    Compatibility is checked before mutating model or optimizer state.  The RNG
    state is restored last so resume continues from the saved random sequence.

    Args:
        checkpoint: Mapping returned by :func:`load_checkpoint`.
        model: Current fixed-VQ model.
        optimizer: Current optimizer.
        scheduler: Current scheduler.
        scaler: Current GradScaler.
        current_config: Active loaded configuration to compare with the checkpoint.

    Returns:
        ``(epoch, global_step, best_metric)`` from the checkpoint.

    Raises:
        ValueError: If the checkpoint format/configuration/state is incompatible.
    """
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint must be a mapping")
    _validate_checkpoint_mapping(checkpoint, source="checkpoint")
    checkpoint_config = checkpoint["config"]
    assert isinstance(checkpoint_config, Mapping)
    validate_checkpoint_compatibility(checkpoint_config, current_config)

    _load_state_dict(model, checkpoint["model"], "model", strict=True)
    _load_state_dict(optimizer, checkpoint["optimizer"], "optimizer")
    _load_state_dict(scheduler, checkpoint["scheduler"], "scheduler")
    _load_state_dict(scaler, checkpoint["scaler"], "scaler")
    rng_state = checkpoint["rng_state"]
    assert isinstance(rng_state, Mapping)
    restore_rng_state(rng_state)

    return (
        int(checkpoint["epoch"]),
        int(checkpoint["global_step"]),
        float(checkpoint["best_metric"]),
    )


def _validate_checkpoint_path(path: str | Path) -> Path:
    """Convert a checkpoint path to ``Path`` with a readable validation error."""
    if not isinstance(path, (str, Path)):
        raise ValueError("checkpoint path must be a str or pathlib.Path")
    if isinstance(path, str) and not path:
        raise ValueError("checkpoint path must not be empty")
    checkpoint_path = Path(path)
    if checkpoint_path.name in {"", "."}:
        raise ValueError("checkpoint path must name a file")
    return checkpoint_path


def _validate_nonnegative_int(value: int, name: str) -> None:
    """Validate non-boolean nonnegative checkpoint counters."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _validate_metric(value: float) -> float:
    """Return a real non-NaN checkpoint metric while retaining valid infinities."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("best_metric must be a real number")
    metric = float(value)
    if math.isnan(metric):
        raise ValueError("best_metric must not be NaN")
    return metric


def _copy_state_dict(component: Any, name: str) -> object:
    """Return a deep-copied component state dictionary."""
    state_dict = _component_state_dict(component, name)
    try:
        return deepcopy(state_dict)
    except Exception as error:  # pragma: no cover - exotic custom state objects
        raise ValueError(f"{name}.state_dict() must be deep-copyable") from error


def _component_state_dict(component: Any, name: str) -> object:
    """Call ``state_dict`` while naming malformed training components clearly."""
    state_dict_method = getattr(component, "state_dict", None)
    if not callable(state_dict_method):
        raise ValueError(f"{name} must provide a callable state_dict()")
    try:
        return state_dict_method()
    except Exception as error:
        raise ValueError(f"Could not read {name}.state_dict(): {error}") from error


def _load_state_dict(
    component: Any,
    state_dict: object,
    name: str,
    *,
    strict: bool = False,
) -> None:
    """Load one checkpoint state dictionary with contextual compatibility errors."""
    load_state_dict_method = getattr(component, "load_state_dict", None)
    if not callable(load_state_dict_method):
        raise ValueError(f"{name} must provide a callable load_state_dict()")
    try:
        if strict:
            load_state_dict_method(state_dict, strict=True)
        else:
            load_state_dict_method(state_dict)
    except Exception as error:
        raise ValueError(
            f"Checkpoint {name} state is incompatible with the current {name}: {error}"
        ) from error


def _validate_phase_state(
    phase_state: Mapping[str, Any] | None,
    source: str,
) -> dict[str, object] | None:
    """Validate the additive phase snapshot written by adaptive trainers."""
    if phase_state is None:
        return None
    if not isinstance(phase_state, Mapping):
        raise ValueError(f"{source} must be a mapping or None")
    missing = [field for field in _PHASE_STATE_FIELDS if field not in phase_state]
    if missing:
        raise ValueError(f"{source} is missing required field(s): {', '.join(missing)}")
    unexpected = sorted(set(phase_state).difference(_PHASE_STATE_FIELDS))
    if unexpected:
        raise ValueError(f"{source} has unexpected field(s): {', '.join(unexpected)}")

    phase_name = phase_state["phase_name"]
    if not isinstance(phase_name, str) or phase_name not in {
        "coarse",
        "full",
        "dynamic",
        "static",
    }:
        raise ValueError(
            f"{source}.phase_name must be coarse, full, dynamic, or static"
        )
    epoch_in_phase = phase_state["epoch_in_phase"]
    _validate_nonnegative_int(epoch_in_phase, f"{source}.epoch_in_phase")
    target_rate = phase_state["target_rate_current"]
    if target_rate is not None:
        target_rate = _validate_probability(target_rate, f"{source}.target_rate_current")
    lambda_budget = _validate_nonnegative_finite_real(
        phase_state["lambda_budget_current"],
        f"{source}.lambda_budget_current",
    )
    gate_threshold = _validate_probability(
        phase_state["gate_threshold"],
        f"{source}.gate_threshold",
    )
    return {
        "phase_name": phase_name,
        "epoch_in_phase": epoch_in_phase,
        "target_rate_current": target_rate,
        "lambda_budget_current": lambda_budget,
        "gate_threshold": gate_threshold,
    }


def _validate_probability(value: object, name: str) -> float:
    """Return a finite unit-interval checkpoint value."""
    parsed = _validate_nonnegative_finite_real(value, name)
    if parsed > 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return parsed


def _validate_nonnegative_finite_real(value: object, name: str) -> float:
    """Return a finite non-boolean nonnegative real checkpoint value."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative real number")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{name} must be a finite non-negative real number")
    return parsed


def _validate_checkpoint_mapping(checkpoint: Mapping[str, Any], source: str) -> None:
    """Validate required checkpoint fields and their broad structural types."""
    missing = sorted(_REQUIRED_CHECKPOINT_FIELDS.difference(checkpoint))
    if missing:
        raise ValueError(f"{source} is missing required field(s): {', '.join(missing)}")
    for name in ("model", "optimizer", "scheduler", "scaler"):
        if not isinstance(checkpoint[name], Mapping):
            raise ValueError(f"{source} field '{name}' must be a state-dict mapping")
    if not isinstance(checkpoint["config"], Mapping):
        raise ValueError(f"{source} field 'config' must be a mapping")
    if not isinstance(checkpoint["rng_state"], Mapping):
        raise ValueError(f"{source} field 'rng_state' must be a mapping")
    if "metadata" in checkpoint and not isinstance(checkpoint["metadata"], Mapping):
        raise ValueError(f"{source} field 'metadata' must be a mapping")
    _validate_nonnegative_int(checkpoint["epoch"], "checkpoint.epoch")
    _validate_nonnegative_int(checkpoint["global_step"], "checkpoint.global_step")
    _validate_metric(checkpoint["best_metric"])
    phase_fields = set(_PHASE_STATE_FIELDS).intersection(checkpoint)
    if phase_fields:
        _validate_phase_state(
            {field: checkpoint[field] for field in _PHASE_STATE_FIELDS if field in checkpoint},
            f"{source} phase state",
        )


def _require_mapping_key(mapping: Mapping[str, object], key: str, name: str) -> object:
    """Return a required mapping value with a fully qualified error path."""
    if key not in mapping:
        raise ValueError(f"{name} is missing required field '{name}.{key}'")
    return mapping[key]


def _model_mapping(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """Read a configuration's model mapping with a source-specific error."""
    if not isinstance(config, Mapping):
        raise ValueError(f"{name} must be a mapping")
    model_config = config.get("model")
    if not isinstance(model_config, Mapping):
        raise ValueError(f"{name}.model must be a mapping")
    return model_config


def _model_value(
    model_config: Mapping[str, Any],
    field: str,
    source_name: str,
) -> Any:
    """Read a required frozen model field with its full configuration path."""
    if field not in model_config:
        raise ValueError(f"{source_name} is missing required field 'model.{field}'")
    return model_config[field]


__all__ = [
    "capture_rng_state",
    "load_checkpoint",
    "restore_rng_state",
    "restore_training_state",
    "save_checkpoint",
    "validate_checkpoint_compatibility",
]
