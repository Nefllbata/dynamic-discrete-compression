"""Machine-readable submission-audit and environment-capture contracts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from scripts.capture_environment import capture_environment
from scripts.check_submission import audit_repository
from scripts.preflight_audit import _safe_environment


_REQUIRED_FILES = (
    "README.md",
    "requirements.txt",
    "pyproject.toml",
    "train.py",
    "evaluate.py",
    "encode.py",
    "decode.py",
    ".github/workflows/ci.yml",
    ".gitignore",
    "models/adaptive_cfrvq.py",
    "models/gating.py",
    "quantizers/ema_vq.py",
    "compression/format.py",
    "scripts/smoke_test.sh",
    "scripts/train_fixed.sh",
    "scripts/train_dynamic.sh",
    "scripts/run_budget_sweep.sh",
    "scripts/evaluate_all.sh",
    "scripts/render_all_figures.sh",
    "scripts/capture_environment.py",
    "scripts/preflight_audit.py",
    "scripts/check_submission.py",
    "tests/test_codec_roundtrip.py",
    "tests/test_decode_without_encoder.py",
    "tests/test_submission_audit.py",
    "audit/README.md",
    "SUBMISSION_CHECKLIST.md",
)


def _write_project(root: Path) -> None:
    """Create the smallest package layout accepted by the static audit."""
    for relative_path in _REQUIRED_FILES:
        destination = root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix == ".py":
            destination.write_text("def test_placeholder():\n    assert True\n", encoding="utf-8")
        else:
            destination.write_text("placeholder\n", encoding="utf-8")
    (root / "README.md").write_text(
        "bash scripts/smoke_test.sh\npython scripts/check_submission.py --root . --strict\n",
        encoding="utf-8",
    )
    for filename in (
        "base.yaml",
        "fixed_vq.yaml",
        "shared_adaptive_pretrain.yaml",
        "dynamic_cfrvq_r025.yaml",
        "dynamic_cfrvq_r050.yaml",
        "dynamic_cfrvq_r075.yaml",
        "static_cfrvq_192.yaml",
        "static_cfrvq_200.yaml",
    ):
        model = {"name": "fixed_vq"}
        if filename.startswith("dynamic"):
            model = {"name": "adaptive_cfrvq", "gate": {"initial_rate": 0.5}}
        destination = root / "configs" / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(yaml.safe_dump({"model": model}), encoding="utf-8")
    (root / "configs" / "ablations").mkdir(parents=True)
    for filename in ("lambda_budget_2.yaml", "lambda_budget_10.yaml", "lambda_budget_50.yaml"):
        (root / "configs" / "ablations" / filename).write_text(
            yaml.safe_dump(
                {"model": {"name": "adaptive_cfrvq", "gate": {"initial_rate": 0.5}}}
            ),
            encoding="utf-8",
        )
    (root / "scripts" / "evaluate_all.sh").write_text(
        "dynamic/checkpoints/best_budget.pt\n", encoding="utf-8"
    )
    (root / "experiments").mkdir()
    (root / "experiments" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "experiments": [
                    {
                        "id": "fixed",
                        "status": "not_run",
                        "required_outputs": ["metrics.json", "per_image.csv"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_not_run_manifest_is_not_ready_but_not_a_strict_package_failure(
    tmp_path: Path,
) -> None:
    """Absent formal results remain a readiness notice, not a fabricated pass/fail."""
    _write_project(tmp_path)

    report, exit_code = audit_repository(tmp_path, strict=True)

    assert exit_code == 0
    assert report["submission_ready"] is False
    assert report["blocking_errors"] == []
    assert report["readiness_notices"]
    assert (tmp_path / "audit" / "submission_audit.json").is_file()


def test_completed_manifest_without_required_outputs_is_a_strict_blocker(
    tmp_path: Path,
) -> None:
    """A claimed completed experiment cannot omit its declared required artifacts."""
    _write_project(tmp_path)
    manifest_path = tmp_path / "experiments" / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["experiments"][0]["status"] = "completed"
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")

    report, exit_code = audit_repository(tmp_path, strict=True)

    assert exit_code != 0
    assert any("completed experiment" in item for item in report["blocking_errors"])


def test_incomplete_results_directory_is_reported_as_a_blocker(tmp_path: Path) -> None:
    """A present results directory must contain parseable metric, CSV, and image evidence."""
    _write_project(tmp_path)
    result_dir = tmp_path / "results" / "run_a"
    result_dir.mkdir(parents=True)
    (result_dir / "metrics.json").write_text(json.dumps({"image_count": 1}), encoding="utf-8")

    report, exit_code = audit_repository(tmp_path, strict=True)

    assert exit_code != 0
    assert any("results" in item for item in report["blocking_errors"])


def test_environment_capture_is_json_safe_and_omits_local_paths(tmp_path: Path) -> None:
    """The environment record exposes reproducibility facts without local identity data."""
    destination = tmp_path / "environment.json"

    payload = capture_environment(output_path=destination, repository_root=tmp_path)

    assert destination.is_file()
    assert json.loads(destination.read_text(encoding="utf-8")) == payload
    assert payload["utc_timestamp"].endswith("Z")
    assert "torch" in payload["packages"]
    assert "cuda" in payload
    serialized = json.dumps(payload, sort_keys=True)
    assert str(Path.home()) not in serialized
    assert str(tmp_path) not in serialized


def test_preflight_passes_its_selected_python_to_nested_shell_scripts(tmp_path: Path) -> None:
    """Smoke/dry-run shell commands must not silently fall back to system Python."""
    environment = _safe_environment(tmp_path, python_executable="/opt/test-python")

    assert environment["PYTHON"] == "/opt/test-python"


def test_preflight_direct_cli_does_not_create_a_scripts_pycache(tmp_path: Path) -> None:
    """Running the audit itself must not introduce a packaging violation."""
    source_root = Path(__file__).resolve().parents[1]
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    for filename in ("preflight_audit.py", "capture_environment.py"):
        (scripts_dir / filename).write_text(
            (source_root / "scripts" / filename).read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    environment = dict(os.environ)
    environment.pop("PYTHONDONTWRITEBYTECODE", None)
    environment.pop("PYTHONPYCACHEPREFIX", None)

    completed = subprocess.run(
        [
            sys.executable,
            str(scripts_dir / "preflight_audit.py"),
            "--root",
            str(tmp_path),
            "--timeout-seconds",
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert completed.returncode in {0, 1}
    assert not (scripts_dir / "__pycache__").exists()
