"""Focused health-rule and artifact-output tests for real-data pilot inspection."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys

from PIL import Image
import pytest

from datasets.split_manifest import create_manifests
from scripts.inspect_pilot import evaluate_health, write_inspection_outputs
from utils.config import load_config


def _healthy_evidence() -> dict[str, object]:
    """Return finite pilot evidence satisfying every non-optional gate."""
    return {
        "numeric_finite": True,
        "loss_decreased": True,
        "checkpoint_complete": True,
        "selected_epoch": 2,
        "dynamic_ramp_epochs": 2,
        "constraint_satisfied": True,
        "full_psnr": 25.0,
        "coarse_psnr": 24.5,
        "full_mse": 0.020,
        "coarse_mse": 0.025,
        "calibrated_hard_rate": 0.5,
        "test_token_mean": 192.0,
        "test_token_std": 8.0,
        "test_token_mode_fraction": 0.4,
        "all_zero_fraction": 0.0,
        "all_one_fraction": 0.0,
        "gate_probabilities_collapsed": False,
        "gate_gradient_seen": True,
        "coarse_perplexity": 10.0,
        "fine_perplexity": 2.0,
        "fine_dead_code_fraction": 0.5,
        "codec_max_abs_error": 0.0,
        "codec_token_match": True,
        "codec_core_bits_match": True,
        "codec_has_only_discrete_arrays": True,
        "codec_mask_bits": 64,
        "dynamic_endpoint_only": False,
    }


def test_healthy_evidence_is_a_pass() -> None:
    """The health classifier keeps a valid pilot separate from warning policy."""
    report = evaluate_health(_healthy_evidence())

    assert report["status"] == "pass"
    assert report["blockers"] == []
    assert report["metrics"]["test_token_mean"] == pytest.approx(192.0)


def test_full_regression_and_pre_ramp_checkpoint_are_failures() -> None:
    """Two non-negotiable pilot regressions remain hard failures."""
    evidence = _healthy_evidence()
    evidence.update(
        {
            "full_psnr": 24.0,
            "full_mse": 0.026,
            "selected_epoch": 1,
        }
    )

    report = evaluate_health(evidence)

    assert report["status"] == "fail"
    assert any("full endpoint" in reason for reason in report["blockers"])
    assert any("post-ramp" in reason for reason in report["blockers"])


def test_inspection_outputs_are_machine_readable_and_include_all_plots(
    tmp_path: Path,
) -> None:
    """Output writing creates the promised JSON/CSV/text and four plot files."""
    report = evaluate_health(_healthy_evidence())
    outputs = write_inspection_outputs(
        tmp_path,
        report=report,
        summary_rows=[{"name": "dynamic_r050", "psnr": 25.0, "token_mean": 192.0}],
        token_values=[180.0, 192.0, 204.0],
        gate_probabilities=[0.35, 0.50, 0.65],
        training_series={"train_total": [1.0, 0.8], "val_total": [1.1, 0.9]},
    )

    for path in outputs.values():
        assert path.is_file()
        assert path.stat().st_size > 0


@pytest.mark.parametrize(
    ("filename", "expected_epochs"),
    [
        ("fixed_vq.yaml", 8),
        ("shared_adaptive_pretrain.yaml", 8),
        ("dynamic_cfrvq_r050.yaml", 8),
        ("static_cfrvq_192.yaml", 5),
    ],
)
def test_pilot_configs_preserve_model_geometry_and_bound_real_data(
    filename: str,
    expected_epochs: int,
) -> None:
    """Pilot presets vary duration/data caps, not the frozen VQ architecture."""
    root = Path(__file__).resolve().parents[1]
    config = load_config(str(root / "configs/pilot" / filename))

    assert config["data"]["num_classes"] == 20
    assert config["data"]["class_limit"] == 20
    assert config["data"]["max_train_per_class"] == 100
    assert config["data"]["max_val_per_class"] == 20
    assert config["data"]["max_test_per_class"] == 20
    assert config["data"]["image_size"] == 128
    assert config["data"]["seed"] == config["train"]["seed"] == 42
    assert config["train"]["epochs"] == expected_epochs
    model = config["model"]
    assert model["embedding_dim"] == 128
    if model["name"] == "fixed_vq":
        assert model["codebook_size"] == 512
    else:
        assert model["coarse_codebook_size"] == model["fine_codebook_size"] == 512


def test_manifest_class_limit_selects_a_stable_first_twenty_style_subset(
    tmp_path: Path,
) -> None:
    """The pilot class cap deterministically limits the manifest, not just a warning."""
    image_root = tmp_path / "images"
    for name in ("alpha", "beta", "gamma"):
        directory = image_root / name
        directory.mkdir(parents=True)
        for index in range(3):
            Image.new("RGB", (8, 8), color=(index, 0, 0)).save(directory / f"{index}.png")
    config = {
        "data": {
            "root": str(image_root),
            "manifest_dir": str(tmp_path / "manifests"),
            "seed": 42,
            "num_classes": 2,
            "class_limit": 2,
            "max_train_per_class": 1,
            "max_val_per_class": 1,
            "max_test_per_class": 1,
        }
    }

    paths = create_manifests(config)

    assert paths["classes"].read_text(encoding="utf-8").splitlines() == ["alpha", "beta"]


def test_pilot_runner_requires_explicit_existing_real_data_root() -> None:
    """The public pilot runner cannot silently fall back to synthetic or default data."""
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    for key in ("DATA_ROOT", "MANIFEST_DIR", "OUTPUT_ROOT", "DEVICE"):
        environment.pop(key, None)
    environment["PYTHON"] = sys.executable

    completed = subprocess.run(
        ["bash", "scripts/run_pilot.sh"],
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "DATA_ROOT must be explicitly set" in completed.stderr


def test_pilot_runner_stages_environment_snapshot_through_repository_audit() -> None:
    """Pilot outputs outside the repository retain a portable environment record."""
    root = Path(__file__).resolve().parents[1]
    runner = (root / "scripts" / "run_pilot.sh").read_text(encoding="utf-8")

    assert (
        'capture_environment.py" --output "${REPO_ROOT}/audit/pilot_environment.json" '
        '--root "${REPO_ROOT}"'
    ) in runner
    assert (
        'cp "${REPO_ROOT}/audit/pilot_environment.json" "${PILOT_ROOT}/environment.json"'
    ) in runner


def test_pilot_inspector_direct_cli_can_import_project_modules() -> None:
    """The documented direct script invocation must not require package installation."""
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"

    completed = subprocess.run(
        [sys.executable, "scripts/inspect_pilot.py", "--help"],
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "Inspect a completed" in completed.stdout
