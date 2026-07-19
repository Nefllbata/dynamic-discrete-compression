"""Training orchestration and phase controls for VQ compression models."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .phase_schedule import PhaseSchedule, PhaseState

if TYPE_CHECKING:
    from .trainer import FixedVQTrainer, TrainingResult


def __getattr__(name: str) -> object:
    """Load the torch-dependent trainer only when a caller requests it."""
    if name in {"FixedVQTrainer", "TrainingResult"}:
        from .trainer import FixedVQTrainer, TrainingResult

        return {"FixedVQTrainer": FixedVQTrainer, "TrainingResult": TrainingResult}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["FixedVQTrainer", "PhaseSchedule", "PhaseState", "TrainingResult"]
