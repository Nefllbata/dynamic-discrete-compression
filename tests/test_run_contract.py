"""Tests for the no-training experiment run-contract CLI and registry."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).parents[1]


def test_train_contract_accepts_frozen_tiny_pilot_config() -> None:
    """Train preflight validates the selected K-means-only pilot without training."""
    result = subprocess.run(
        [
            sys.executable,
            "scripts/validate_run_contract.py",
            "--config",
            "configs/pilot_tinyimagenet/shared.yaml",
            "--mode",
            "train",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "run contract valid" in result.stdout.lower()


def test_official_run_contract_requires_checkpoint() -> None:
    """Official eval cannot silently operate without checkpoint provenance."""
    result = subprocess.run(
        [
            sys.executable,
            "scripts/validate_run_contract.py",
            "--config",
            "configs/pilot_tinyimagenet/shared.yaml",
            "--mode",
            "official-eval",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "checkpoint" in result.stderr.lower()


def test_calibration_contract_rejects_fast_profile(tmp_path: Path) -> None:
    """Calibration cannot take a fast/AMP shortcut through the frozen CLI."""
    config = (ROOT / "configs" / "pilot_tinyimagenet" / "shared.yaml").read_text(encoding="utf-8")
    fast = tmp_path / "fast.yaml"
    fast.write_text(config.replace("profile: canonical", "profile: fast"), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "scripts/validate_run_contract.py",
            "--config",
            str(fast),
            "--mode",
            "calibrate",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "canonical" in result.stderr.lower()


def test_registry_is_intent_only_and_all_required_statuses_are_not_run() -> None:
    """Registry cannot represent pilot intent as fabricated completed results."""
    registry = yaml.safe_load((ROOT / "experiments" / "registry.yaml").read_text(encoding="utf-8"))
    entries = registry["experiments"]
    expected = {
        "tiny_dynamic_codebook_pilot",
        "target_compatibility_pilot",
        "submission_fixed256",
        "submission_shared",
        "submission_static192",
        "submission_static200",
        "submission_dynamic_r050",
        "submission_dynamic_r025",
        "submission_dynamic_r075",
        "submission_codebook_random_ablation",
        "submission_seed_repeat",
    }
    assert {entry["experiment_id"] for entry in entries} == expected
    for entry in entries:
        assert entry["status"] == "not_run"
        assert entry["selected_for_report"] is False
        assert entry["required_outputs"]
        assert set(entry).issuperset(
            {
                "experiment_id",
                "purpose",
                "dataset_name",
                "config_path",
                "parent_checkpoint",
                "expected_phase",
                "required_outputs",
                "optional_outputs",
                "status",
                "selected_for_report",
                "notes",
            }
        )
