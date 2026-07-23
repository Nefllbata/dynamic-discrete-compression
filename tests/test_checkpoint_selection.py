"""Budget-aware dynamic checkpoint selection contracts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from training.checkpoint_selection import DynamicCheckpointSelector
from training.phase_schedule import PhaseState


ROOT = Path(__file__).parents[1]


def _dynamic_state(
    epoch_in_phase: int,
    *,
    target_rate: float = 0.5,
    lambda_budget: float = 10.0,
) -> PhaseState:
    """Return a final-control dynamic phase snapshot for one test epoch."""
    return PhaseState(
        phase_name="dynamic",
        epoch_in_phase=epoch_in_phase,
        gate_mode="dynamic",
        target_rate_current=target_rate,
        lambda_budget_current=lambda_budget,
    )


def _selector() -> DynamicCheckpointSelector:
    """Return the r050-style selector with a five-epoch ramp."""
    return DynamicCheckpointSelector(
        target_rate_final=0.5,
        lambda_budget_final=10.0,
        dynamic_ramp_epochs=5,
        max_soft_rate_error=0.03,
        metric="reconstruction_loss",
    )


def _validation(*, soft_rate: float, reconstruction_loss: float) -> dict[str, float]:
    """Return the exact validation fields the selector consumes."""
    return {
        "soft_rate": soft_rate,
        "hard_rate": soft_rate,
        "reconstruction_loss": reconstruction_loss,
    }


def test_pre_ramp_epoch_never_becomes_a_budget_best_checkpoint() -> None:
    """A low-capacity-objective pre-ramp epoch is ineligible even if loss is lower."""
    selector = _selector()

    selected = selector.consider(
        epoch=4,
        phase_state=_dynamic_state(4),
        validation=_validation(soft_rate=0.5, reconstruction_loss=0.001),
    )

    assert selected is False
    assert selector.selected is None
    assert selector.selection_record() is None


def test_feasible_post_ramp_candidate_uses_lowest_reconstruction_loss() -> None:
    """Among rate-feasible final-budget epochs, reconstruction loss wins."""
    selector = _selector()
    assert selector.consider(
        epoch=5,
        phase_state=_dynamic_state(5),
        validation=_validation(soft_rate=0.52, reconstruction_loss=0.40),
    )
    assert selector.consider(
        epoch=6,
        phase_state=_dynamic_state(6),
        validation=_validation(soft_rate=0.49, reconstruction_loss=0.30),
    )
    assert not selector.consider(
        epoch=7,
        phase_state=_dynamic_state(7),
        validation=_validation(soft_rate=0.70, reconstruction_loss=0.01),
    )

    record = selector.selection_record()
    assert record is not None
    assert record["selected_epoch"] == 6
    assert record["constraint_satisfied"] is True
    assert record["fallback_used"] is False
    assert record["reconstruction_loss"] == pytest.approx(0.30)


def test_infeasible_post_ramp_candidates_fall_back_by_rate_then_reconstruction() -> None:
    """No feasible rate selects lexicographic `(rate_error, reconstruction_loss)`."""
    selector = _selector()
    assert selector.consider(
        epoch=5,
        phase_state=_dynamic_state(5),
        validation=_validation(soft_rate=0.56, reconstruction_loss=0.10),
    )
    assert selector.consider(
        epoch=6,
        phase_state=_dynamic_state(6),
        validation=_validation(soft_rate=0.54, reconstruction_loss=0.90),
    )
    assert selector.consider(
        epoch=7,
        phase_state=_dynamic_state(7),
        validation=_validation(soft_rate=0.54, reconstruction_loss=0.20),
    )

    record = selector.selection_record()
    assert record is not None
    assert record["selected_epoch"] == 7
    assert record["rate_error"] == pytest.approx(0.04)
    assert record["reconstruction_loss"] == pytest.approx(0.20)
    assert record["constraint_satisfied"] is False
    assert record["fallback_used"] is True


def test_selector_state_restores_exactly_and_writes_machine_readable_record(
    tmp_path: Path,
) -> None:
    """Resume keeps the selected candidate and JSON decision intact."""
    selector = _selector()
    selector.consider(
        epoch=5,
        phase_state=_dynamic_state(5),
        validation=_validation(soft_rate=0.52, reconstruction_loss=0.40),
    )
    selector.consider(
        epoch=6,
        phase_state=_dynamic_state(6),
        validation=_validation(soft_rate=0.49, reconstruction_loss=0.30),
    )
    state = selector.state_dict()
    restored = _selector()

    restored.load_state_dict(state)
    path = restored.write_selection(tmp_path / "checkpoint_selection.json")

    assert restored.state_dict() == state
    assert json.loads(path.read_text(encoding="utf-8")) == restored.selection_record()


def test_evaluation_dry_run_uses_budget_best_for_dynamic_branches(tmp_path: Path) -> None:
    """Fixed/static retain best.pt while dynamic branches never use global best.pt."""
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    for split in ("train", "val", "test"):
        (manifests / f"{split}.jsonl").write_text("{}\n", encoding="utf-8")
    images = tmp_path / "images"
    images.mkdir()
    environment = dict(os.environ)
    environment.update(
        {
            "PYTHON": sys.executable,
            "DATA_ROOT": str(images),
            "MANIFEST_DIR": str(manifests),
            "OUTPUT_ROOT": str(tmp_path / "outputs"),
            "DEVICE": "cpu",
            "DRY_RUN": "1",
            "RESUME": "0",
        }
    )

    completed = subprocess.run(
        ["bash", str(ROOT / "scripts" / "evaluate_all.sh")],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.count("dynamic_cfrvq_r050/checkpoints/best_budget.pt") >= 2
    assert "fixed_vq/checkpoints/best.pt" in completed.stdout
    assert "static_cfrvq_192/checkpoints/best.pt" in completed.stdout
