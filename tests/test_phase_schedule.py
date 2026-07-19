"""Contracts for the adaptive training phase and budget schedule."""

from __future__ import annotations

import math
from typing import Any

import pytest

from training.phase_schedule import PhaseSchedule, PhaseState


def _target_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a valid three-phase target-budget configuration."""
    return (
        {
            "epochs": 9,
            "phases": {
                "coarse_epochs": 2,
                "full_epochs": 1,
                "dynamic_epochs": 6,
                "dynamic_ramp_epochs": 5,
            },
        },
        {
            "mode": "target",
            "target_rate_final": 0.5,
            "lambda_budget_final": 2.0,
        },
    )


def _target_schedule() -> PhaseSchedule:
    """Build the standard target-budget schedule used by these tests."""
    train_config, budget_config = _target_configs()
    return PhaseSchedule.from_config(train_config, budget_config)


def test_target_schedule_transitions_between_all_gate_modes() -> None:
    """Coarse, full, and dynamic phases expose their exact local epoch indices."""
    schedule = _target_schedule()

    assert schedule.state_for_epoch(0) == PhaseState(
        phase_name="coarse",
        epoch_in_phase=0,
        gate_mode="coarse",
        target_rate_current=None,
        lambda_budget_current=0.0,
    )
    assert schedule.state_for_epoch(1).epoch_in_phase == 1
    assert schedule.state_for_epoch(2) == PhaseState(
        phase_name="full",
        epoch_in_phase=0,
        gate_mode="full",
        target_rate_current=None,
        lambda_budget_current=0.0,
    )
    assert schedule.state_for_epoch(3) == PhaseState(
        phase_name="dynamic",
        epoch_in_phase=0,
        gate_mode="dynamic",
        target_rate_current=1.0,
        lambda_budget_current=0.0,
    )


def test_target_schedule_ramp_reaches_final_values_at_its_last_epoch() -> None:
    """A five-epoch ramp starts at full rate and ends at the final controls."""
    schedule = _target_schedule()

    midpoint = schedule.state_for_epoch(5)
    endpoint = schedule.state_for_epoch(7)
    after_ramp = schedule.state_for_epoch(8)

    assert midpoint.epoch_in_phase == 2
    assert midpoint.target_rate_current == pytest.approx(0.75)
    assert midpoint.lambda_budget_current == pytest.approx(1.0)
    assert endpoint.epoch_in_phase == 4
    assert endpoint.target_rate_current == pytest.approx(0.5)
    assert endpoint.lambda_budget_current == pytest.approx(2.0)
    assert after_ramp.epoch_in_phase == 5
    assert after_ramp.target_rate_current == pytest.approx(0.5)
    assert after_ramp.lambda_budget_current == pytest.approx(2.0)


def test_target_schedule_returns_the_stored_final_rate_at_the_ramp_endpoint() -> None:
    """The final ramp epoch preserves the exact configured target-rate float."""
    train_config, budget_config = _target_configs()
    budget_config["target_rate_final"] = 0.3

    endpoint = PhaseSchedule.from_config(train_config, budget_config).state_for_epoch(7)

    assert endpoint.target_rate_current == 0.3


def test_zero_length_ramp_applies_target_controls_immediately() -> None:
    """The dynamic phase uses final target controls from its first epoch when unramped."""
    train_config, budget_config = _target_configs()
    train_config["epochs"] = 1
    train_config["phases"] = {
        "coarse_epochs": 0,
        "full_epochs": 0,
        "dynamic_epochs": 1,
        "dynamic_ramp_epochs": 0,
    }

    state = PhaseSchedule.from_config(train_config, budget_config).state_for_epoch(0)

    assert state.target_rate_current == pytest.approx(0.5)
    assert state.lambda_budget_current == pytest.approx(2.0)


@pytest.mark.parametrize("global_epoch", [-1, 9])
def test_schedule_rejects_epochs_outside_its_configured_range(global_epoch: int) -> None:
    """Callers cannot query negative or post-training phase states."""
    with pytest.raises(ValueError, match="epoch"):
        _target_schedule().state_for_epoch(global_epoch)


def test_schedule_rejects_negative_phase_lengths() -> None:
    """All phase lengths must be non-negative integers."""
    train_config, budget_config = _target_configs()
    phases = train_config["phases"]
    assert isinstance(phases, dict)
    phases["coarse_epochs"] = -1

    with pytest.raises(ValueError, match="coarse_epochs"):
        PhaseSchedule.from_config(train_config, budget_config)


def test_schedule_rejects_phase_lengths_that_disagree_with_total_epochs() -> None:
    """Configured phase lengths are an exact partition of training epochs."""
    train_config, budget_config = _target_configs()
    train_config["epochs"] = 10

    with pytest.raises(
        ValueError,
        match=(
            r"train\.phases\.coarse_epochs \+ train\.phases\.full_epochs \+ "
            r"train\.phases\.dynamic_epochs must equal train\.epochs"
        ),
    ):
        PhaseSchedule.from_config(train_config, budget_config)


def test_schedule_rejects_one_epoch_dynamic_ramp() -> None:
    """A one-epoch ramp cannot represent distinct starting and final controls."""
    train_config, budget_config = _target_configs()
    phases = train_config["phases"]
    assert isinstance(phases, dict)
    phases["dynamic_ramp_epochs"] = 1

    with pytest.raises(ValueError, match="dynamic_ramp_epochs"):
        PhaseSchedule.from_config(train_config, budget_config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target_rate_final", -0.1),
        ("target_rate_final", 1.1),
        ("target_rate_final", math.nan),
        ("lambda_budget_final", -0.1),
        ("lambda_budget_final", math.nan),
    ],
)
def test_target_schedule_rejects_invalid_final_budget_controls(
    field: str,
    value: float,
) -> None:
    """Target schedules require bounded final rate and finite non-negative weight."""
    train_config, budget_config = _target_configs()
    budget_config[field] = value

    with pytest.raises(ValueError, match=field):
        PhaseSchedule.from_config(train_config, budget_config)


def test_target_schedule_rejects_lagrangian_lambda_rate() -> None:
    """A target schedule cannot also select the lagrangian rate formulation."""
    train_config, budget_config = _target_configs()
    budget_config["lambda_rate"] = 0.3

    with pytest.raises(ValueError, match="lambda_rate"):
        PhaseSchedule.from_config(train_config, budget_config)


@pytest.mark.parametrize("lambda_rate", (0.0, 0.3))
def test_lagrangian_schedule_allows_nonnegative_rate_and_keeps_unit_budget_weight(
    lambda_rate: float,
) -> None:
    """The lagrangian loss accepts zero and owns its own rate multiplier."""
    train_config, _ = _target_configs()
    budget_config = {"mode": "lagrangian", "lambda_rate": lambda_rate}

    state = PhaseSchedule.from_config(train_config, budget_config).state_for_epoch(3)

    assert state.phase_name == "dynamic"
    assert state.gate_mode == "dynamic"
    assert state.target_rate_current is None
    assert state.lambda_budget_current == pytest.approx(1.0)


@pytest.mark.parametrize(
    "budget_config",
    [
        {"mode": "lagrangian"},
        {"mode": "lagrangian", "lambda_rate": -0.1},
        {"mode": "lagrangian", "lambda_rate": math.nan},
        {"mode": "lagrangian", "lambda_rate": math.inf},
        {"mode": "lagrangian", "lambda_rate": -math.inf},
        {
            "mode": "lagrangian",
            "lambda_rate": 0.3,
            "target_rate_final": 0.5,
        },
        {
            "mode": "lagrangian",
            "lambda_rate": 0.3,
            "lambda_budget_final": 2.0,
        },
    ],
)
def test_lagrangian_schedule_rejects_invalid_or_target_only_controls(
    budget_config: dict[str, Any],
) -> None:
    """Lagrangian mode needs one valid rate multiplier and no target controls."""
    train_config, _ = _target_configs()

    with pytest.raises(ValueError):
        PhaseSchedule.from_config(train_config, budget_config)


def test_phase_snapshot_is_checkpoint_ready() -> None:
    """One phase state produces the precise serializable checkpoint field set."""
    state = _target_schedule().state_for_epoch(7)

    assert state.as_checkpoint_fields(gate_threshold=0.5) == {
        "phase_name": "dynamic",
        "epoch_in_phase": 4,
        "target_rate_current": 0.5,
        "lambda_budget_current": 2.0,
        "gate_threshold": 0.5,
    }
