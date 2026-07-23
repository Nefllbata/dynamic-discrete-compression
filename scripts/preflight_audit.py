"""Run reproducible repository preflight commands and preserve their evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

# This script is often run directly just before packaging.  Prevent its local
# helper import below from creating the very cache artifact the audit rejects.
sys.dont_write_bytecode = True

try:  # Supports both ``python -m`` and ``python scripts/...`` invocation.
    from scripts.capture_environment import capture_environment
except ModuleNotFoundError:  # pragma: no cover - exercised by direct CLI use.
    from capture_environment import capture_environment


_SCHEMA_VERSION = 1


def run_preflight(
    *,
    repository_root: str | Path = ".",
    audit_dir: str | Path = "audit",
    python_executable: str | None = None,
    timeout_seconds: int = 1_200,
) -> tuple[dict[str, Any], int]:
    """Run core tests/smoke/dry-runs and write `preflight.json` plus raw logs.

    Every core command is attempted even after a prior failure, making the audit
    useful for triage.  The return status is nonzero when any core command fails.
    Temporary ImageFolder/manifest inputs are created outside the repository for
    dry-run shell commands that otherwise require local user data.
    """
    root = Path(repository_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("repository_root must be an existing directory")
    destination = _resolve_audit_dir(root, audit_dir)
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    python = python_executable or sys.executable
    logs_dir = destination / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    capture_environment(output_path=destination / "environment.json", repository_root=root)

    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="dynamic-discrete-compression-preflight-") as temporary:
        temporary_root = Path(temporary)
        fixture_root = temporary_root / "fixture"
        common_environment = _safe_environment(
            temporary_root,
            python_executable=python,
        )
        setup_argv = [
            python,
            "-m",
            "scripts.smoke_fixture",
            "--data-root",
            str(fixture_root / "images"),
            "--manifest-dir",
            str(fixture_root / "manifests"),
        ]
        records.append(
            _run_record(
                name="fixture_setup",
                argv=setup_argv,
                root=root,
                logs_dir=logs_dir,
                environment=common_environment,
                timeout_seconds=timeout_seconds,
                core=False,
            )
        )
        dry_environment = dict(common_environment)
        dry_environment.update(
            {
                "DATA_ROOT": str(fixture_root / "images"),
                "MANIFEST_DIR": str(fixture_root / "manifests"),
                "OUTPUT_ROOT": str(temporary_root / "outputs"),
                "DEVICE": "cpu",
                "DRY_RUN": "1",
                "RESUME": "0",
                "PYTHON": python,
            }
        )
        core_commands = (
            ("compileall", [python, "-m", "compileall", "-q", "."], common_environment),
            ("pytest", [python, "-m", "pytest", "-q"], common_environment),
            ("cpu_smoke", ["bash", "scripts/smoke_test.sh"], common_environment),
            ("dry_train_fixed", ["bash", "scripts/train_fixed.sh"], dry_environment),
            ("dry_train_dynamic", ["bash", "scripts/train_dynamic.sh"], dry_environment),
            ("dry_budget_sweep", ["bash", "scripts/run_budget_sweep.sh"], dry_environment),
            ("dry_evaluate_all", ["bash", "scripts/evaluate_all.sh"], dry_environment),
            ("dry_render_figures", ["bash", "scripts/render_all_figures.sh"], dry_environment),
        )
        for name, argv, environment in core_commands:
            records.append(
                _run_record(
                    name=name,
                    argv=argv,
                    root=root,
                    logs_dir=logs_dir,
                    environment=environment,
                    timeout_seconds=timeout_seconds,
                    core=True,
                )
            )

    core_records = [record for record in records if record["core"]]
    report: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "working_directory": ".",
        "commands": records,
        "core_command_count": len(core_records),
        "core_failure_count": sum(not bool(record["passed"]) for record in core_records),
        "passed": all(bool(record["passed"]) for record in core_records),
    }
    _write_json(destination / "preflight.json", report)
    return report, (0 if report["passed"] else 1)


def _resolve_audit_dir(root: Path, audit_dir: str | Path) -> Path:
    """Require audit output to remain under the requested repository root."""
    supplied = Path(audit_dir)
    destination = supplied.resolve() if supplied.is_absolute() else (root / supplied).resolve()
    try:
        destination.relative_to(root)
    except ValueError as error:
        raise ValueError("audit_dir must be inside repository_root") from error
    return destination


def _safe_environment(
    temporary_root: Path,
    *,
    python_executable: str,
) -> dict[str, str]:
    """Prevent audit commands from leaving cache/bytecode artifacts in the repository."""
    environment = dict(os.environ)
    environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": str(temporary_root / "pycache"),
            "PYTEST_ADDOPTS": "-p no:cacheprovider",
            "DEVICE": "cpu",
            "PYTHON": python_executable,
        }
    )
    return environment


def _run_record(
    *,
    name: str,
    argv: Sequence[str],
    root: Path,
    logs_dir: Path,
    environment: Mapping[str, str],
    timeout_seconds: int,
    core: bool,
) -> dict[str, Any]:
    """Run one command and preserve both streams even if it fails or times out."""
    stdout_path = logs_dir / f"{name}.stdout.log"
    stderr_path = logs_dir / f"{name}.stderr.log"
    started_at = _utc_now()
    return_code: int | None
    timed_out = False
    try:
        completed = subprocess.run(
            list(argv),
            cwd=root,
            env=dict(environment),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        stdout = completed.stdout
        stderr = completed.stderr
        return_code = completed.returncode
    except subprocess.TimeoutExpired as error:
        stdout = _decode_stream(error.stdout)
        stderr = _decode_stream(error.stderr) + f"\nTimed out after {timeout_seconds} seconds.\n"
        return_code = None
        timed_out = True
    except OSError as error:
        stdout = ""
        stderr = f"Could not execute command: {error}\n"
        return_code = None
    finished_at = _utc_now()
    stdout_path.write_text(stdout, encoding="utf-8")
    stderr_path.write_text(stderr, encoding="utf-8")
    return {
        "name": name,
        "core": core,
        "argv": list(argv),
        "working_directory": ".",
        "started_at": started_at,
        "finished_at": finished_at,
        "return_code": return_code,
        "timed_out": timed_out,
        "stdout_log": f"audit/logs/{stdout_path.name}",
        "stderr_log": f"audit/logs/{stderr_path.name}",
        "passed": return_code == 0 and not timed_out,
    }


def _decode_stream(value: str | bytes | None) -> str:
    """Normalize subprocess timeout stream values into UTF-8 log text."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _utc_now() -> str:
    """Return a compact UTC timestamp suitable for JSON audit records."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write deterministic JSON, replacing only this generated audit record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the public preflight command line."""
    parser = argparse.ArgumentParser(description="Run reproducible test and shell preflight")
    parser.add_argument("--root", default=".", help="repository root")
    parser.add_argument("--audit-dir", default="audit", help="repository-relative audit directory")
    parser.add_argument("--timeout-seconds", type=int, default=1_200)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run preflight and print the final core-command count and status."""
    args = _parse_args(argv)
    try:
        report, exit_code = run_preflight(
            repository_root=args.root,
            audit_dir=args.audit_dir,
            timeout_seconds=args.timeout_seconds,
        )
    except (OSError, ValueError) as error:
        print(f"preflight audit failed: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "core_command_count": report["core_command_count"],
                "core_failure_count": report["core_failure_count"],
                "passed": report["passed"],
            },
            sort_keys=True,
        )
    )
    return exit_code


if __name__ == "__main__":  # pragma: no cover - exercised by end-to-end audit.
    raise SystemExit(main())
