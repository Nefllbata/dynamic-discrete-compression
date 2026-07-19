"""Reproducibility helpers for Python and PyTorch."""

from __future__ import annotations

import os
import random
from typing import Final

import torch


_MAX_SEED: Final[int] = 2**64 - 1


def _validate_seed(seed: int, name: str) -> None:
    """Validate an unsigned 64-bit integer seed without accepting booleans."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"{name} must be int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"{name} must be non-negative, got {seed}")
    if seed > _MAX_SEED:
        raise ValueError(f"{name} must be at most {_MAX_SEED}, got {seed}")


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch RNGs and request deterministic cuDNN behavior."""
    _validate_seed(seed, "seed")
    os.environ["PYTHONHASHSEED"] = str(seed % (2**32))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Seed Python's RNG from the deterministic seed assigned to a data worker.

    PyTorch seeds its own RNG before invoking this callback. The worker identifier is
    validated for clearer failures, while :func:`torch.initial_seed` supplies the full
    generator-derived worker seed.
    """
    _validate_seed(worker_id, "worker_id")
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
