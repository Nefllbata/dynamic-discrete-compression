"""Epoch-level gate and budget controls for adaptive compression training."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Real
from typing import Any


_PHASE_LENGTH_KEYS = (
    "coarse_epochs",
    "full_epochs",
    "dynamic_epochs",
    "dynamic_ramp_epochs",
)


@dataclass(frozen=True)
class PhaseState:
    """The model gate mode and budget controls for one zero-based global epoch."""

    phase_name: str
    epoch_in_phase: int
    gate_mode: str
    target_rate_current: float | None
    lambda_budget_current: float

    def as_checkpoint_fields(
        self,
        gate_threshold: float,
    ) -> dict[str, str | int | float | None]:
        """Return the serializable phase fields stored alongside a checkpoint."""
        return {
            "phase_name": self.phase_name,
            "epoch_in_phase": self.epoch_in_phase,
            "target_rate_current": self.target_rate_current,
            "lambda_budget_current": self.lambda_budget_current,
            "gate_threshold": gate_threshold,
        }


@dataclass(frozen=True)
class PhaseSchedule:
    """Validated three-phase schedule derived from train and budget mappings."""

    epochs: int
    coarse_epochs: int
    full_epochs: int
    dynamic_epochs: int
    dynamic_ramp_epochs: int
    budget_mode: str
    target_rate_final: float | None
    lambda_budget_final: float | None

    @classmethod
    def from_config(
        cls,
        train_config: Mapping[str, Any],
        budget_config: Mapping[str, Any],
    ) -> PhaseSchedule:
        """Create a schedule after validating its configuration boundary."""
        train = _require_mapping(train_config, "train")
        budget = _require_mapping(budget_config, "budget")
        epochs = _require_nonnegative_int(train.get("epochs"), "train.epochs")
        phases = _require_mapping(train.get("phases"), "train.phases")
        lengths = {
            key: _require_nonnegative_int(phases.get(key), f"train.phases.{key}")
            for key in _PHASE_LENGTH_KEYS
        }
        if lengths["dynamic_epochs"] == 0 and lengths["dynamic_ramp_epochs"] != 0:
            raise ValueError(
                "train.phases.dynamic_ramp_epochs must be 0 when "
                "train.phases.dynamic_epochs is 0"
            )
        if lengths["dynamic_epochs"] > 0 and lengths["dynamic_ramp_epochs"] == 1:
            raise ValueError(
                "train.phases.dynamic_ramp_epochs must be 0 or at least 2"
            )
        if lengths["dynamic_ramp_epochs"] > lengths["dynamic_epochs"]:
            raise ValueError(
                "train.phases.dynamic_ramp_epochs must not exceed "
                "train.phases.dynamic_epochs"
            )
        if sum(lengths[key] for key in _PHASE_LENGTH_KEYS[:-1]) != epochs:
            raise ValueError(
                "train.phases.coarse_epochs + train.phases.full_epochs + "
                "train.phases.dynamic_epochs must equal train.epochs"
            )

        budget_mode = budget.get("mode")
        if budget_mode == "target":
            if "lambda_rate" in budget:
                raise ValueError("budget.lambda_rate is not allowed when budget.mode is 'target'")
            target_rate_final = _require_probability(
                budget.get("target_rate_final"),
                "budget.target_rate_final",
            )
            lambda_budget_final = _require_nonnegative_real(
                budget.get("lambda_budget_final"),
                "budget.lambda_budget_final",
            )
        elif budget_mode == "lagrangian":
            if "target_rate_final" in budget:
                raise ValueError(
                    "budget.target_rate_final is not allowed when budget.mode is "
                    "'lagrangian'"
                )
            if "lambda_budget_final" in budget:
                raise ValueError(
                    "budget.lambda_budget_final is not allowed when budget.mode is "
                    "'lagrangian'"
                )
            _require_nonnegative_real(budget.get("lambda_rate"), "budget.lambda_rate")
            target_rate_final = None
            lambda_budget_final = None
        else:
            raise ValueError("budget.mode must be either 'target' or 'lagrangian'")

        return cls(
            epochs=epochs,
            coarse_epochs=lengths["coarse_epochs"],
            full_epochs=lengths["full_epochs"],
            dynamic_epochs=lengths["dynamic_epochs"],
            dynamic_ramp_epochs=lengths["dynamic_ramp_epochs"],
            budget_mode=budget_mode,
            target_rate_final=target_rate_final,
            lambda_budget_final=lambda_budget_final,
        )

    def state_for_epoch(self, global_epoch: int) -> PhaseState:
        """Return controls for a zero-based epoch within this schedule's range."""
        if type(global_epoch) is not int or not 0 <= global_epoch < self.epochs:
            raise ValueError("global_epoch must be within the configured epoch range")
        if global_epoch < self.coarse_epochs:
            return PhaseState(
                phase_name="coarse",
                epoch_in_phase=global_epoch,
                gate_mode="coarse",
                target_rate_current=None,
                lambda_budget_current=0.0,
            )
        if global_epoch < self.coarse_epochs + self.full_epochs:
            return PhaseState(
                phase_name="full",
                epoch_in_phase=global_epoch - self.coarse_epochs,
                gate_mode="full",
                target_rate_current=None,
                lambda_budget_current=0.0,
            )

        epoch_in_phase = global_epoch - self.coarse_epochs - self.full_epochs
        target_rate_current, lambda_budget_current = self._dynamic_budget_controls(
            epoch_in_phase
        )
        return PhaseState(
            phase_name="dynamic",
            epoch_in_phase=epoch_in_phase,
            gate_mode="dynamic",
            target_rate_current=target_rate_current,
            lambda_budget_current=lambda_budget_current,
        )

    def _dynamic_budget_controls(self, epoch_in_phase: int) -> tuple[float | None, float]:
        """Return target and outer budget multiplier for a dynamic-phase epoch."""
        if self.budget_mode == "lagrangian":
            return None, 1.0

        assert self.target_rate_final is not None
        assert self.lambda_budget_final is not None
        if self.dynamic_ramp_epochs <= 1:
            return self.target_rate_final, self.lambda_budget_final
        if epoch_in_phase >= self.dynamic_ramp_epochs - 1:
            return self.target_rate_final, self.lambda_budget_final

        progress = float(epoch_in_phase) / float(self.dynamic_ramp_epochs - 1)
        return (
            1.0 + progress * (self.target_rate_final - 1.0),
            progress * self.lambda_budget_final,
        )


def _require_mapping(value: object, path: str) -> Mapping[str, Any]:
    """Return a configuration mapping or a path-specific validation error."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    return value


def _require_nonnegative_int(value: object, path: str) -> int:
    """Return a non-boolean non-negative integer or raise ``ValueError``."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{path} must be a non-negative integer")
    return value


def _require_probability(value: object, path: str) -> float:
    """Return a finite real probability or raise a path-specific error."""
    parsed = _require_nonnegative_real(value, path)
    if parsed > 1.0:
        raise ValueError(f"{path} must be in [0, 1]")
    return parsed


def _require_nonnegative_real(value: object, path: str) -> float:
    """Return a finite non-boolean non-negative real or raise ``ValueError``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{path} must be a finite non-negative real number")
    return float(value)


__all__ = ["PhaseSchedule", "PhaseState"]
