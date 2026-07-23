"""Explicit numerical profiles for exploratory and official CA-CFRVQ inference."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal
import os

import torch
from torch import nn


CANONICAL_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


@dataclass(frozen=True)
class InferenceProfile:
    """Fully specified numeric behavior for one inference artifact class."""

    name: Literal["canonical", "fast"]
    dtype: str
    autocast_enabled: bool
    allow_tf32: bool
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    deterministic_algorithms: bool
    canonical_microbatch_size: int | None


def canonical_profile() -> InferenceProfile:
    """Return the immutable FP32 single-image official inference profile."""
    return InferenceProfile(
        name="canonical",
        dtype="float32",
        autocast_enabled=False,
        allow_tf32=False,
        cudnn_benchmark=False,
        cudnn_deterministic=True,
        deterministic_algorithms=True,
        canonical_microbatch_size=1,
    )


def fast_profile(*, autocast_enabled: bool = False) -> InferenceProfile:
    """Return a non-official profile for throughput-oriented exploration."""
    return InferenceProfile(
        name="fast",
        dtype="float32",
        autocast_enabled=autocast_enabled,
        allow_tf32=True,
        cudnn_benchmark=True,
        cudnn_deterministic=False,
        deterministic_algorithms=False,
        canonical_microbatch_size=None,
    )


def validate_inference_config(config: Mapping[str, object]) -> None:
    """Validate optional inference configuration without changing legacy configs.

    A present canonical profile is intentionally strict: official token output
    cannot select an alternate internal microbatch because that reintroduces the
    observed batch-dependent convolution rounding behavior.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    section = config.get("inference")
    if section is None:
        return
    if not isinstance(section, Mapping):
        raise TypeError("Configuration field 'inference' must be a mapping")
    profile = section.get("profile")
    if profile not in {"canonical", "fast"}:
        raise ValueError("Configuration field 'inference.profile' must be 'canonical' or 'fast'")
    microbatch = section.get("canonical_microbatch_size")
    if profile == "canonical" and microbatch != 1:
        raise ValueError(
            "Configuration field 'inference.canonical_microbatch_size' must be 1 "
            "for canonical inference; use inference.profile=fast for other values"
        )
    if profile == "fast" and microbatch is not None and (type(microbatch) is not int or microbatch <= 0):
        raise TypeError("Configuration field 'inference.canonical_microbatch_size' must be a positive int or null")
    for name in ("require_float32_model", "allow_legacy_threshold_file", "official_metrics_from_packets"):
        value = section.get(name)
        if not isinstance(value, bool):
            raise TypeError(f"Configuration field 'inference.{name}' must be bool")


def profile_from_config(config: Mapping[str, object]) -> InferenceProfile:
    """Resolve a validated profile, defaulting dynamic official use to canonical."""
    validate_inference_config(config)
    section = config.get("inference") if isinstance(config, Mapping) else None
    if not isinstance(section, Mapping) or section.get("profile", "canonical") == "canonical":
        return canonical_profile()
    train = config.get("train") if isinstance(config, Mapping) else None
    use_amp = bool(train.get("amp", False)) if isinstance(train, Mapping) else False
    return fast_profile(autocast_enabled=use_amp)


def require_canonical_cuda_environment(device: torch.device) -> None:
    """Require cuBLAS's deterministic workspace before official CUDA inference."""
    if device.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError("canonical CUDA inference was requested but CUDA is unavailable")
    current = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if current != CANONICAL_CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            "canonical CUDA inference requires "
            f"CUBLAS_WORKSPACE_CONFIG={CANONICAL_CUBLAS_WORKSPACE_CONFIG}; "
            "export it before launching Python"
        )


def canonicalize_images(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return contiguous float32 NCHW input on the model device for official use."""
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0:
        raise ValueError("canonical inference requires a nonempty rank-four image tensor")
    if not images.is_floating_point():
        raise ValueError("canonical inference requires floating image tensors")
    return images.to(device=device, dtype=torch.float32).contiguous()


@contextmanager
def canonical_inference_context(model: nn.Module, device: torch.device) -> Iterator[nn.Module]:
    """Temporarily enforce and then restore the canonical numerical environment.

    This context never writes parameters or buffers.  It uses inference mode,
    forces model eval state, rejects compiled/non-FP32 models, and restores all
    modified global backends even if the encoder or decoder raises an exception.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(device, torch.device):
        raise TypeError("device must be a torch.device")
    require_canonical_cuda_environment(device)
    _validate_canonical_model(model, device)
    state = _capture_backend_state()
    prior_training = model.training
    try:
        model.eval()
        _apply_canonical_backends()
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            yield model
    finally:
        _restore_backend_state(state)
        model.train(prior_training)


def _validate_canonical_model(model: nn.Module, device: torch.device) -> None:
    if hasattr(model, "_orig_mod"):
        raise ValueError("canonical inference does not allow torch.compile wrapped models")
    expected_device = _normalise_cuda_device(device)
    for name, value in list(model.named_parameters()) + list(model.named_buffers()):
        if value.is_floating_point() and value.dtype != torch.float32:
            raise ValueError(f"canonical inference requires float32 model state; '{name}' is {value.dtype}")
        if value.device != expected_device:
            raise ValueError(f"canonical inference model state '{name}' is on {value.device}, expected {expected_device}")


def _normalise_cuda_device(device: torch.device) -> torch.device:
    """Resolve user-facing ``cuda`` to the concrete active CUDA index."""
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


@dataclass(frozen=True)
class _BackendState:
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    deterministic_algorithms: bool
    deterministic_warn_only: bool
    matmul_precision: str
    precision_api: str
    tf32_values: tuple[bool, bool] | None
    ieee_values: tuple[str, str, str] | None


def _capture_backend_state() -> _BackendState:
    new_api = _has_new_fp32_precision_api()
    if new_api:
        return _BackendState(
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
            matmul_precision=torch.get_float32_matmul_precision(),
            precision_api="new",
            tf32_values=None,
            ieee_values=(
                str(torch.backends.fp32_precision),
                str(torch.backends.cuda.matmul.fp32_precision),
                str(torch.backends.cudnn.fp32_precision),
            ),
        )
    return _BackendState(
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        matmul_precision=torch.get_float32_matmul_precision(),
        precision_api="legacy",
        tf32_values=(torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32),
        ieee_values=None,
    )


def _apply_canonical_backends() -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision("highest")
    if _has_new_fp32_precision_api():
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def _restore_backend_state(state: _BackendState) -> None:
    torch.backends.cudnn.benchmark = state.cudnn_benchmark
    torch.backends.cudnn.deterministic = state.cudnn_deterministic
    torch.use_deterministic_algorithms(state.deterministic_algorithms, warn_only=state.deterministic_warn_only)
    torch.set_float32_matmul_precision(state.matmul_precision)
    if state.precision_api == "new":
        assert state.ieee_values is not None
        torch.backends.fp32_precision = state.ieee_values[0]
        torch.backends.cuda.matmul.fp32_precision = state.ieee_values[1]
        torch.backends.cudnn.fp32_precision = state.ieee_values[2]
    else:
        assert state.tf32_values is not None
        torch.backends.cuda.matmul.allow_tf32 = state.tf32_values[0]
        torch.backends.cudnn.allow_tf32 = state.tf32_values[1]


def _has_new_fp32_precision_api() -> bool:
    return all(
        hasattr(owner, "fp32_precision")
        for owner in (torch.backends, torch.backends.cuda.matmul, torch.backends.cudnn)
    )


__all__ = [
    "CANONICAL_CUBLAS_WORKSPACE_CONFIG",
    "InferenceProfile",
    "canonical_inference_context",
    "canonical_profile",
    "canonicalize_images",
    "fast_profile",
    "profile_from_config",
    "require_canonical_cuda_environment",
    "validate_inference_config",
]
