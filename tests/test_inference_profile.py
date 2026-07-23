"""Contracts for reproducible canonical inference profiles."""

from __future__ import annotations

import os

import pytest
import torch
from torch import nn

from inference.profile import (
    CANONICAL_CUBLAS_WORKSPACE_CONFIG,
    canonical_inference_context,
    canonical_profile,
    fast_profile,
    require_canonical_cuda_environment,
    validate_inference_config,
)


def test_canonical_profile_has_frozen_official_values() -> None:
    """Canonical profile has no AMP/TF32 or caller-selected microbatch behavior."""
    profile = canonical_profile()
    assert profile.name == "canonical"
    assert profile.dtype == "float32"
    assert profile.autocast_enabled is False
    assert profile.allow_tf32 is False
    assert profile.cudnn_benchmark is False
    assert profile.cudnn_deterministic is True
    assert profile.deterministic_algorithms is True
    assert profile.canonical_microbatch_size == 1
    assert fast_profile().name == "fast"


def test_canonical_config_rejects_any_microbatch_other_than_one() -> None:
    """Official packets must not silently accept a batch-dependent microbatch."""
    with pytest.raises(ValueError, match="inference.canonical_microbatch_size"):
        validate_inference_config(
            {
                "inference": {
                    "profile": "canonical",
                    "canonical_microbatch_size": 8,
                    "require_float32_model": True,
                    "allow_legacy_threshold_file": False,
                    "official_metrics_from_packets": True,
                }
            }
        )


def test_inference_profile_restores_backend_state_after_exception() -> None:
    """The global numeric state and module mode are restored on every exit path."""
    model = nn.Conv2d(3, 3, 1).train()
    before = {
        "benchmark": torch.backends.cudnn.benchmark,
        "deterministic": torch.backends.cudnn.deterministic,
        "algorithms": torch.are_deterministic_algorithms_enabled(),
        "precision": torch.get_float32_matmul_precision(),
        "training": model.training,
    }
    with pytest.raises(RuntimeError, match="deliberate"):
        with canonical_inference_context(model, torch.device("cpu")):
            assert model.training is False
            assert torch.are_deterministic_algorithms_enabled() is True
            raise RuntimeError("deliberate")
    assert torch.backends.cudnn.benchmark == before["benchmark"]
    assert torch.backends.cudnn.deterministic == before["deterministic"]
    assert torch.are_deterministic_algorithms_enabled() == before["algorithms"]
    assert torch.get_float32_matmul_precision() == before["precision"]
    assert model.training == before["training"]


def test_canonical_rejects_non_float32_model() -> None:
    """An AMP/half model cannot accidentally enter the official path."""
    model = nn.Conv2d(3, 3, 1).half()
    with pytest.raises(ValueError, match="float32"):
        with canonical_inference_context(model, torch.device("cpu")):
            pass


def test_canonical_disables_tf32() -> None:
    """Canonical context forces legacy TF32 backend flags off and restores them."""
    model = nn.Conv2d(3, 3, 1)
    prior = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        with canonical_inference_context(model, torch.device("cpu")):
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.allow_tf32 is False
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prior


@pytest.mark.cuda
def test_canonical_requires_cublas_workspace_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA canonical execution rejects the missing cuBLAS deterministic workspace."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        require_canonical_cuda_environment(torch.device("cuda"))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", CANONICAL_CUBLAS_WORKSPACE_CONFIG)
    require_canonical_cuda_environment(torch.device("cuda"))


@pytest.mark.cuda
def test_canonical_accepts_unindexed_cuda_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    """A user-facing ``cuda`` device aliases the parameter's ``cuda:0`` device."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", CANONICAL_CUBLAS_WORKSPACE_CONFIG)
    model = nn.Conv2d(3, 3, 1).cuda()
    with canonical_inference_context(model, torch.device("cuda")):
        pass
