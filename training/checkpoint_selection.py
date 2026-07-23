"""Budget-aware best-checkpoint selection for dynamic CA-CFRVQ phases."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from training.phase_schedule import PhaseState


_STATE_VERSION = 1
_SUPPORTED_METRIC = "reconstruction_loss"


@dataclass(frozen=True)
class SelectionCandidate:
    """One eligible post-ramp validation epoch and its rate constraint status."""

    epoch: int
    rate_error: float
    target_rate: float
    soft_rate: float
    hard_rate: float
    reconstruction_loss: float
    constraint_satisfied: bool

    def public_record(self, *, fallback_used: bool) -> dict[str, int | float | bool]:
        """Return the documented JSON payload for a selected checkpoint."""
        return {
            "selected_epoch": self.epoch,
            "rate_error": self.rate_error,
            "target_rate": self.target_rate,
            "soft_rate": self.soft_rate,
            "hard_rate": self.hard_rate,
            "reconstruction_loss": self.reconstruction_loss,
            "constraint_satisfied": self.constraint_satisfied,
            "fallback_used": fallback_used,
        }


class DynamicCheckpointSelector:
    """Keep the valid final-budget checkpoint candidate across resumed training.

    The selector is intentionally independent of model/checkpoint I/O.  It only
    interprets validated epoch reports and serializes enough state for a trainer
    to resume without reopening the pre-ramp global-loss competition.
    """

    def __init__(
        self,
        *,
        target_rate_final: float,
        lambda_budget_final: float,
        dynamic_ramp_epochs: int,
        max_soft_rate_error: float,
        metric: str = _SUPPORTED_METRIC,
    ) -> None:
        """Create a selector whose eligibility matches one dynamic schedule."""
        self.target_rate_final = _probability(target_rate_final, "target_rate_final")
        self.lambda_budget_final = _nonnegative_real(
            lambda_budget_final,
            "lambda_budget_final",
        )
        if type(dynamic_ramp_epochs) is not int or dynamic_ramp_epochs < 0:
            raise ValueError("dynamic_ramp_epochs must be a non-negative integer")
        self.dynamic_ramp_epochs = dynamic_ramp_epochs
        self.max_soft_rate_error = _probability(
            max_soft_rate_error,
            "max_soft_rate_error",
        )
        if metric != _SUPPORTED_METRIC:
            raise ValueError(
                "dynamic_selection_metric must be 'reconstruction_loss'"
            )
        self.metric = metric
        self._best_feasible: SelectionCandidate | None = None
        self._best_fallback: SelectionCandidate | None = None

    @property
    def selected(self) -> SelectionCandidate | None:
        """Return a feasible candidate when available, otherwise best fallback."""
        return self._best_feasible or self._best_fallback

    @property
    def fallback_used(self) -> bool:
        """Whether the selected candidate exists only because none was feasible."""
        return self._best_feasible is None and self._best_fallback is not None

    def consider(
        self,
        *,
        epoch: int,
        phase_state: PhaseState,
        validation: Mapping[str, object],
    ) -> bool:
        """Consider one epoch and return whether it changes the selected result.

        Pre-ramp/non-final-control epochs are ignored before validation values are
        inspected.  This prevents an early high-rate, low-total-loss epoch from
        ever being promoted to ``best_budget.pt``.
        """
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if not isinstance(phase_state, PhaseState):
            raise TypeError("phase_state must be a PhaseState")
        if not self._is_eligible_phase(phase_state):
            return False
        if not isinstance(validation, Mapping):
            raise TypeError("validation must be a mapping")

        soft_rate = _finite_real(validation.get("soft_rate"), "validation.soft_rate")
        hard_rate = _finite_real(validation.get("hard_rate"), "validation.hard_rate")
        reconstruction_loss = _finite_real(
            validation.get(self.metric),
            f"validation.{self.metric}",
        )
        rate_error = abs(soft_rate - self.target_rate_final)
        candidate = SelectionCandidate(
            epoch=epoch,
            rate_error=rate_error,
            target_rate=self.target_rate_final,
            soft_rate=soft_rate,
            hard_rate=hard_rate,
            reconstruction_loss=reconstruction_loss,
            constraint_satisfied=rate_error <= self.max_soft_rate_error,
        )
        if candidate.constraint_satisfied:
            if self._best_feasible is None or _feasible_key(candidate) < _feasible_key(
                self._best_feasible
            ):
                self._best_feasible = candidate
                return True
            return False
        if self._best_fallback is None or _fallback_key(candidate) < _fallback_key(
            self._best_fallback
        ):
            self._best_fallback = candidate
            return self._best_feasible is None
        return False

    def selection_record(self) -> dict[str, int | float | bool] | None:
        """Return the documented selected result, or ``None`` before eligibility."""
        selected = self.selected
        if selected is None:
            return None
        return selected.public_record(fallback_used=self.fallback_used)

    def state_dict(self) -> dict[str, object]:
        """Return every selector control and candidate needed for exact resume."""
        return {
            "version": _STATE_VERSION,
            "target_rate_final": self.target_rate_final,
            "lambda_budget_final": self.lambda_budget_final,
            "dynamic_ramp_epochs": self.dynamic_ramp_epochs,
            "max_soft_rate_error": self.max_soft_rate_error,
            "metric": self.metric,
            "best_feasible": _candidate_state(self._best_feasible),
            "best_fallback": _candidate_state(self._best_fallback),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore a state only when all current schedule controls agree exactly."""
        if not isinstance(state, Mapping):
            raise TypeError("checkpoint selector state must be a mapping")
        expected = self.state_dict()
        for key in (
            "version",
            "target_rate_final",
            "lambda_budget_final",
            "dynamic_ramp_epochs",
            "max_soft_rate_error",
            "metric",
        ):
            if state.get(key) != expected[key]:
                raise ValueError(
                    f"checkpoint selector state is incompatible at '{key}': "
                    f"checkpoint={state.get(key)!r}, current={expected[key]!r}"
                )
        self._best_feasible = _candidate_from_state(
            state.get("best_feasible"),
            "best_feasible",
        )
        self._best_fallback = _candidate_from_state(
            state.get("best_fallback"),
            "best_fallback",
        )
        if self._best_feasible is not None and not self._best_feasible.constraint_satisfied:
            raise ValueError("best_feasible must satisfy the soft-rate constraint")
        if self._best_fallback is not None and self._best_fallback.constraint_satisfied:
            raise ValueError("best_fallback must violate the soft-rate constraint")

    def write_selection(self, path: str | Path) -> Path:
        """Atomically write the selected dynamic decision for downstream evaluation."""
        record = self.selection_record()
        if record is None:
            raise ValueError("cannot write checkpoint selection before a post-ramp candidate")
        destination = Path(path).expanduser().resolve()
        if destination.exists() and not destination.is_file():
            raise ValueError("checkpoint selection path must be a file")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                json.dump(record, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, destination)
        except OSError as error:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise OSError(
                f"could not write checkpoint selection '{destination}': {error}"
            ) from error
        return destination

    def _is_eligible_phase(self, phase_state: PhaseState) -> bool:
        """Return whether the phase has passed ramp and reached final controls."""
        return (
            phase_state.phase_name == "dynamic"
            and phase_state.epoch_in_phase >= self.dynamic_ramp_epochs
            and phase_state.target_rate_current == self.target_rate_final
            and phase_state.lambda_budget_current == self.lambda_budget_final
        )


def _candidate_state(candidate: SelectionCandidate | None) -> dict[str, object] | None:
    """Serialize one optional immutable candidate with only JSON primitives."""
    return None if candidate is None else asdict(candidate)


def _candidate_from_state(value: object, name: str) -> SelectionCandidate | None:
    """Validate one optional candidate state while preserving exact float values."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"checkpoint selector state '{name}' must be a mapping or None")
    expected_fields = {
        "epoch",
        "rate_error",
        "target_rate",
        "soft_rate",
        "hard_rate",
        "reconstruction_loss",
        "constraint_satisfied",
    }
    if set(value) != expected_fields:
        raise ValueError(f"checkpoint selector state '{name}' has invalid fields")
    epoch = value["epoch"]
    if type(epoch) is not int or epoch < 0:
        raise ValueError(f"checkpoint selector state '{name}.epoch' is invalid")
    constraint_satisfied = value["constraint_satisfied"]
    if type(constraint_satisfied) is not bool:
        raise ValueError(
            f"checkpoint selector state '{name}.constraint_satisfied' must be bool"
        )
    return SelectionCandidate(
        epoch=epoch,
        rate_error=_nonnegative_real(value["rate_error"], f"{name}.rate_error"),
        target_rate=_probability(value["target_rate"], f"{name}.target_rate"),
        soft_rate=_finite_real(value["soft_rate"], f"{name}.soft_rate"),
        hard_rate=_finite_real(value["hard_rate"], f"{name}.hard_rate"),
        reconstruction_loss=_finite_real(
            value["reconstruction_loss"],
            f"{name}.reconstruction_loss",
        ),
        constraint_satisfied=constraint_satisfied,
    )


def _feasible_key(candidate: SelectionCandidate) -> tuple[float, int]:
    """Rank valid rate candidates by reconstruction and deterministic epoch tie-break."""
    return candidate.reconstruction_loss, candidate.epoch


def _fallback_key(candidate: SelectionCandidate) -> tuple[float, float, int]:
    """Rank invalid candidates by stated rate-error then reconstruction rule."""
    return candidate.rate_error, candidate.reconstruction_loss, candidate.epoch


def _finite_real(value: object, name: str) -> float:
    """Return a finite non-boolean real scalar with a full diagnostic name."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite real number")
    return parsed


def _nonnegative_real(value: object, name: str) -> float:
    """Return a finite non-negative scalar."""
    parsed = _finite_real(value, name)
    if parsed < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return parsed


def _probability(value: object, name: str) -> float:
    """Return a finite closed-unit-interval scalar."""
    parsed = _nonnegative_real(value, name)
    if parsed > 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return parsed


__all__ = ["DynamicCheckpointSelector", "SelectionCandidate"]
