"""Portable experiment shell and shared-pretraining schedule contracts."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import torch

from models.adaptive_cfrvq import AdaptiveCFRVQ
from train import build_model
from training.phase_schedule import PhaseSchedule
from training.trainer import FixedVQTrainer
from utils.config import load_config


ROOT = Path(__file__).parents[1]
SCRIPTS = (
    "smoke_test.sh",
    "train_fixed.sh",
    "train_dynamic.sh",
    "run_budget_sweep.sh",
    "evaluate_all.sh",
    "render_all_figures.sh",
)


def _dry_run_environment(tmp_path: Path) -> dict[str, str]:
    """Create only path preconditions needed by dry-run validation."""
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    for split in ("train", "val", "test"):
        (manifests / f"{split}.jsonl").write_text("{}\n", encoding="utf-8")
    data_root = tmp_path / "images"
    data_root.mkdir()
    environment = dict(os.environ)
    environment.update(
        {
            "PYTHON": sys.executable,
            "DATA_ROOT": str(data_root),
            "MANIFEST_DIR": str(manifests),
            "OUTPUT_ROOT": str(tmp_path / "outputs"),
            "DEVICE": "cpu",
            "DRY_RUN": "1",
            "RESUME": "0",
        }
    )
    return environment


def test_shell_entry_points_are_safe_and_complete_in_dry_run(tmp_path: Path) -> None:
    """Every public experiment script prints commands and creates no outputs."""
    environment = _dry_run_environment(tmp_path)
    for filename in SCRIPTS:
        script = ROOT / "scripts" / filename
        assert script.is_file(), filename
        completed = subprocess.run(
            ["bash", str(script)],
            cwd=tmp_path,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        assert completed.returncode == 0, f"{filename}: {completed.stderr}"
        assert "DRY_RUN=1" in completed.stdout
    assert not (tmp_path / "outputs").exists()


def test_common_config_printer_runs_as_a_repo_module(tmp_path: Path) -> None:
    """Shell helpers retain package imports when invoked outside the repository."""
    environment = dict(os.environ)
    environment["PYTHON"] = sys.executable
    completed = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{ROOT / "scripts" / "common.sh"}"; '
            f'print_config "{ROOT / "configs" / "base.yaml"}"',
        ],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert '"name": "base_data"' in completed.stdout


def test_shared_pretrain_schedule_stops_after_coarse_and_full() -> None:
    """Shared initialization can end before any dynamic gate optimization."""
    schedule = PhaseSchedule.from_config(
        {
            "epochs": 20,
            "phases": {
                "coarse_epochs": 8,
                "full_epochs": 12,
                "dynamic_epochs": 0,
                "dynamic_ramp_epochs": 0,
            },
        },
        {
            "mode": "target",
            "target_rate_final": 0.5,
            "lambda_budget_final": 10.0,
        },
    )

    assert schedule.state_for_epoch(0).gate_mode == "coarse"
    assert schedule.state_for_epoch(19).gate_mode == "full"


def test_static_experiment_uses_a_deterministic_frozen_gate(tmp_path: Path) -> None:
    """Static experiment configs train a fixed mask without a dynamic schedule."""
    config = load_config(str(ROOT / "configs" / "static_cfrvq_192.yaml"))
    config["project"]["output_dir"] = str(tmp_path / "static-output")
    model = build_model(config)
    assert isinstance(model, AdaptiveCFRVQ)

    trainer = FixedVQTrainer(config, model, device=torch.device("cpu"))
    phase = trainer._phase_state_for_epoch(0)

    assert phase is not None
    assert phase.phase_name == "static"
    assert phase.gate_mode == "static"
    assert trainer._adaptive_static_mask is not None
    assert int(trainer._adaptive_static_mask.sum().item()) == 32
