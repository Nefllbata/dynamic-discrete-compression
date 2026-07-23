"""Static repository checks for an auditable Dynamic Discrete Compression submission.

The checker intentionally does not run training or infer image quality.  It
separates package blockers from the expected absence of formal experiments, so a
clean codebase can be audited before results exist.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence

import yaml


_SCHEMA_VERSION = 1
_REQUIRED_SOURCE_FILES = (
    "README.md",
    "requirements.txt",
    "pyproject.toml",
    ".gitignore",
    ".github/workflows/ci.yml",
    "train.py",
    "evaluate.py",
    "encode.py",
    "decode.py",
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
    "experiments/manifest.yaml",
)
_REQUIRED_CONFIG_FILES = (
    "configs/base.yaml",
    "configs/fixed_vq.yaml",
    "configs/shared_adaptive_pretrain.yaml",
    "configs/dynamic_cfrvq_r025.yaml",
    "configs/dynamic_cfrvq_r050.yaml",
    "configs/dynamic_cfrvq_r075.yaml",
    "configs/static_cfrvq_192.yaml",
    "configs/static_cfrvq_200.yaml",
    "configs/ablations/lambda_budget_2.yaml",
    "configs/ablations/lambda_budget_10.yaml",
    "configs/ablations/lambda_budget_50.yaml",
)
_DYNAMIC_CONFIG_FILES = (
    "configs/dynamic_cfrvq_r025.yaml",
    "configs/dynamic_cfrvq_r050.yaml",
    "configs/dynamic_cfrvq_r075.yaml",
    "configs/ablations/lambda_budget_2.yaml",
    "configs/ablations/lambda_budget_10.yaml",
    "configs/ablations/lambda_budget_50.yaml",
)
_IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".ppm", ".pgm"}
)
_CHECKPOINT_SUFFIXES = frozenset({".pt", ".pth", ".ckpt", ".bin", ".safetensors"})
_IGNORED_TOP_LEVEL = frozenset({".git"})
_ALLOWED_AUDIT_PATHS = frozenset({"audit/README.md", "audit/environment.json", "audit/preflight.json", "audit/submission_audit.json"})
_PER_IMAGE_FIELDS = frozenset(
    {
        "id",
        "path",
        "split",
        "model_name",
        "gate_mode",
        "mse",
        "psnr",
        "ssim",
        "token_count",
        "token_bits",
        "mask_bits",
        "core_bits",
        "core_bpp",
    }
)
_METRIC_FIELDS = frozenset(
    {"image_count", "mse_mean", "psnr_mean", "ssim_mean", "core_bits_mean", "core_bpp_mean"}
)


def audit_repository(root: str | Path, *, strict: bool = False) -> tuple[dict[str, Any], int]:
    """Inspect one repository and write a privacy-safe machine-readable report.

    Args:
        root: Repository root to inspect.
        strict: Return a nonzero status for blocking packaging violations.  A
            normal ``not_run`` experiment is a readiness notice, not a blocker.

    Returns:
        ``(report, exit_code)``.  ``report`` is also written to
        ``audit/submission_audit.json`` below ``root``.
    """
    repository = _validate_root(root)
    blocking_errors: list[str] = []
    readiness_notices: list[str] = []
    checks: dict[str, Any] = {}

    checks["required_files"] = _check_required_files(repository, blocking_errors)
    checks["test_discovery"] = _check_test_discovery(repository, blocking_errors)
    checks["readme_commands"] = _check_readme_commands(repository, blocking_errors)
    checks["dynamic_configuration"] = _check_dynamic_configuration(
        repository, blocking_errors
    )
    checks["dynamic_evaluation"] = _check_dynamic_evaluation(repository, blocking_errors)
    checks["artifacts"] = _check_prohibited_artifacts(repository, blocking_errors)
    checks["results"] = _check_results(repository, blocking_errors)
    checks["report_pdf"] = _check_report_pdf(repository, blocking_errors)
    checks["experiment_manifest"] = _check_experiment_manifest(
        repository,
        blocking_errors,
        readiness_notices,
    )

    report: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "root": ".",
        "strict": strict,
        "blocking_errors": blocking_errors,
        "readiness_notices": readiness_notices,
        "submission_ready": not blocking_errors and not readiness_notices,
        "checks": checks,
    }
    _write_json(repository / "audit" / "submission_audit.json", report)
    return report, (1 if strict and blocking_errors else 0)


def _validate_root(root: str | Path) -> Path:
    """Resolve a directory root without exposing it in audit report values."""
    repository = Path(root).expanduser().resolve()
    if not repository.is_dir():
        raise ValueError("submission audit root must be an existing directory")
    return repository


def _check_required_files(repository: Path, errors: list[str]) -> dict[str, list[str]]:
    """Check required source/configuration entries exist as regular files."""
    required = _REQUIRED_SOURCE_FILES + _REQUIRED_CONFIG_FILES
    missing = [relative for relative in required if not (repository / relative).is_file()]
    for relative in missing:
        errors.append(f"missing required file: {relative}")
    return {"required": list(required), "missing": missing}


def _check_test_discovery(repository: Path, errors: list[str]) -> dict[str, list[str]]:
    """Require pytest-style test modules and the codec/decoder regressions."""
    test_root = repository / "tests"
    discovered = sorted(
        _relative(repository, path)
        for path in test_root.glob("test_*.py")
        if path.is_file()
    ) if test_root.is_dir() else []
    if not discovered:
        errors.append("pytest-style tests are not discoverable under tests/test_*.py")
    required = ["tests/test_codec_roundtrip.py", "tests/test_decode_without_encoder.py"]
    missing = [relative for relative in required if relative not in discovered]
    for relative in missing:
        errors.append(f"missing required codec/decode test: {relative}")
    return {"discovered": discovered, "missing_required": missing}


def _check_readme_commands(repository: Path, errors: list[str]) -> dict[str, list[str]]:
    """Verify README references only scripts that are present in the package."""
    readme = repository / "README.md"
    if not readme.is_file():
        return {"referenced_scripts": [], "missing": []}
    references = sorted(
        set(re.findall(r"(?<![\w.-])(scripts/[\w./-]+\.(?:sh|py))", readme.read_text(encoding="utf-8")))
    )
    missing = [relative for relative in references if not (repository / relative).is_file()]
    for relative in missing:
        errors.append(f"README references missing script: {relative}")
    return {"referenced_scripts": references, "missing": missing}


def _check_dynamic_configuration(repository: Path, errors: list[str]) -> dict[str, list[str]]:
    """Require every production dynamic branch to begin at the non-saturated rate."""
    invalid: list[str] = []
    for relative in _DYNAMIC_CONFIG_FILES:
        path = repository / relative
        if not path.is_file():
            continue
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as error:
            invalid.append(f"{relative}: invalid YAML ({error})")
            continue
        rate = _nested_value(payload, ("model", "gate", "initial_rate"))
        if rate != 0.5:
            invalid.append(f"{relative}: model.gate.initial_rate must equal 0.5")
    errors.extend(invalid)
    return {"checked": list(_DYNAMIC_CONFIG_FILES), "invalid": invalid}


def _check_dynamic_evaluation(repository: Path, errors: list[str]) -> dict[str, bool]:
    """Ensure the formal dynamic evaluation entry point selects budget-aware weights."""
    script = repository / "scripts" / "evaluate_all.sh"
    uses_budget_best = script.is_file() and "best_budget.pt" in script.read_text(encoding="utf-8")
    if not uses_budget_best:
        errors.append("scripts/evaluate_all.sh must reference best_budget.pt for dynamic evaluation")
    return {"uses_best_budget": uses_budget_best}


def _check_prohibited_artifacts(repository: Path, errors: list[str]) -> dict[str, list[str]]:
    """Find caches, temporary files, datasets, and oversized local checkpoints."""
    cache_directories: list[str] = []
    temporary_files: list[str] = []
    images: list[str] = []
    large_checkpoints: list[str] = []
    virtual_environments: list[str] = []
    for path in _repository_paths(repository):
        relative = _relative(repository, path)
        if path.is_dir():
            if path.name in {"__pycache__", ".pytest_cache"}:
                cache_directories.append(relative)
            if path.name in {".venv", "venv"}:
                virtual_environments.append(relative)
            continue
        if "/__pycache__/" in f"/{relative}" or "/.pytest_cache/" in f"/{relative}":
            # The containing forbidden directory is already reported once.
            continue
        if path.suffix.lower() in _IMAGE_SUFFIXES:
            images.append(relative)
        if path.suffix.lower() in _CHECKPOINT_SUFFIXES and path.stat().st_size >= 1_000_000:
            large_checkpoints.append(relative)
        if path.suffix.lower() in {".pyc", ".pyo", ".tmp", ".temp"} or path.name.endswith("~"):
            temporary_files.append(relative)
    for relative in cache_directories:
        errors.append(f"cache directory must not be submitted: {relative}")
    for relative in virtual_environments:
        errors.append(f"virtual environment must not be submitted: {relative}")
    for relative in temporary_files:
        errors.append(f"temporary file must not be submitted: {relative}")
    for relative in images:
        errors.append(f"dataset image must not be submitted: {relative}")
    for relative in large_checkpoints:
        errors.append(f"unauthorized large checkpoint must not be submitted: {relative}")
    return {
        "cache_directories": cache_directories,
        "virtual_environments": virtual_environments,
        "temporary_files": temporary_files,
        "images": images,
        "large_checkpoints": large_checkpoints,
    }


def _check_results(repository: Path, errors: list[str]) -> dict[str, Any]:
    """Validate any committed formal ``results/`` directory when it exists."""
    results_root = repository / "results"
    if not results_root.exists():
        return {"present": False, "runs": []}
    if not results_root.is_dir():
        errors.append("results must be a directory when present")
        return {"present": True, "runs": []}
    metric_paths = sorted(path for path in results_root.rglob("metrics.json") if path.is_file())
    if not metric_paths:
        errors.append("results exists but contains no metrics.json files")
        return {"present": True, "runs": []}
    runs: list[dict[str, Any]] = []
    for metrics_path in metric_paths:
        run_dir = metrics_path.parent
        run_errors = _validate_result_run(repository, run_dir)
        errors.extend(run_errors)
        runs.append({"path": _relative(repository, run_dir), "errors": run_errors})
    return {"present": True, "runs": runs}


def _validate_result_run(repository: Path, run_dir: Path) -> list[str]:
    """Validate one results run's required JSON, CSV, and report image fields."""
    relative = _relative(repository, run_dir)
    errors: list[str] = []
    metrics_path = run_dir / "metrics.json"
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"results run {relative} has unreadable metrics.json: {error}"]
    if not isinstance(metrics, Mapping):
        errors.append(f"results run {relative} metrics.json must contain an object")
    else:
        missing = sorted(_METRIC_FIELDS.difference(metrics))
        if missing:
            errors.append(f"results run {relative} metrics.json is missing fields: {', '.join(missing)}")
    csv_path = run_dir / "per_image.csv"
    if not csv_path.is_file():
        errors.append(f"results run {relative} is missing per_image.csv")
    else:
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                fields = set(reader.fieldnames or ())
        except OSError as error:
            errors.append(f"results run {relative} has unreadable per_image.csv: {error}")
        else:
            missing = sorted(_PER_IMAGE_FIELDS.difference(fields))
            if missing:
                errors.append(f"results run {relative} per_image.csv is missing fields: {', '.join(missing)}")
            if not rows:
                errors.append(f"results run {relative} per_image.csv must not be empty")
    if not any(path.is_file() for path in run_dir.rglob("*.png")):
        errors.append(f"results run {relative} is missing PNG reconstruction or figure evidence")
    return errors


def _check_report_pdf(repository: Path, errors: list[str]) -> dict[str, int | None]:
    """Validate the requested four-to-eight page count if a report PDF is supplied."""
    path = repository / "report" / "report.pdf"
    if not path.exists():
        return {"page_count": None}
    if not path.is_file():
        errors.append("report/report.pdf must be a file when present")
        return {"page_count": None}
    try:
        data = path.read_bytes()
    except OSError as error:
        errors.append(f"report/report.pdf cannot be read: {error}")
        return {"page_count": None}
    page_count = len(re.findall(rb"/Type\s*/Page(?!s)\b", data))
    if not 4 <= page_count <= 8:
        errors.append(f"report/report.pdf must contain 4 to 8 pages, found {page_count}")
    return {"page_count": page_count}


def _check_experiment_manifest(
    repository: Path,
    errors: list[str],
    notices: list[str],
) -> dict[str, list[str]]:
    """Reject false completion claims while reporting genuine not-run experiments."""
    manifest_path = repository / "experiments" / "manifest.yaml"
    if not manifest_path.is_file():
        return {"completed": [], "not_run": []}
    try:
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        errors.append(f"experiments/manifest.yaml is invalid: {error}")
        return {"completed": [], "not_run": []}
    experiments = payload.get("experiments") if isinstance(payload, Mapping) else None
    if not isinstance(experiments, list):
        errors.append("experiments/manifest.yaml must contain an experiments list")
        return {"completed": [], "not_run": []}
    completed: list[str] = []
    not_run: list[str] = []
    for entry in experiments:
        if not isinstance(entry, Mapping):
            errors.append("experiments/manifest.yaml contains a non-mapping entry")
            continue
        identifier = entry.get("id")
        status = entry.get("status")
        required_outputs = entry.get("required_outputs")
        if not isinstance(identifier, str) or not identifier:
            errors.append("experiments/manifest.yaml entry has no non-empty id")
            continue
        if not isinstance(required_outputs, list) or not all(
            isinstance(item, str) and item for item in required_outputs
        ):
            errors.append(f"experiment {identifier} must define string required_outputs")
            continue
        output_dir = _experiment_output_dir(repository, entry, identifier)
        if status == "completed":
            completed.append(identifier)
            missing = [item for item in required_outputs if not (output_dir / item).exists()]
            if missing:
                errors.append(
                    f"completed experiment {identifier} is missing required outputs: "
                    + ", ".join(missing)
                )
        elif status == "not_run":
            not_run.append(identifier)
            notices.append(f"experiment {identifier} is not_run; formal outputs are absent")
        else:
            errors.append(f"experiment {identifier} has unsupported status: {status!r}")
    return {"completed": completed, "not_run": not_run}


def _experiment_output_dir(repository: Path, entry: Mapping[str, Any], identifier: str) -> Path:
    """Resolve a manifest experiment's declared configuration output directory."""
    config_value = entry.get("config")
    if isinstance(config_value, str) and (repository / config_value).is_file():
        try:
            config = yaml.safe_load((repository / config_value).read_text(encoding="utf-8"))
        except yaml.YAMLError:
            config = None
        project = config.get("project") if isinstance(config, Mapping) else None
        output_dir = project.get("output_dir") if isinstance(project, Mapping) else None
        if isinstance(output_dir, str) and output_dir:
            candidate = (repository / output_dir).resolve()
            if _is_within(candidate, repository):
                return candidate
    return repository / "outputs" / identifier


def _repository_paths(repository: Path) -> Iterable[Path]:
    """Yield repository paths while excluding Git internals and allowed audit logs."""
    for path in repository.rglob("*"):
        relative = _relative(repository, path)
        if not relative or relative.split("/", 1)[0] in _IGNORED_TOP_LEVEL:
            continue
        if relative.startswith("audit/logs/") or relative in _ALLOWED_AUDIT_PATHS:
            continue
        yield path


def _nested_value(value: object, keys: Sequence[str]) -> object:
    """Read a nested mapping value without accepting malformed YAML structures."""
    current = value
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _relative(repository: Path, path: Path) -> str:
    """Return a forward-slash repository-relative name for JSON-safe reports."""
    return path.resolve().relative_to(repository).as_posix()


def _is_within(candidate: Path, root: Path) -> bool:
    """Return whether a resolved candidate remains inside the repository root."""
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write deterministic UTF-8 JSON without serializing local absolute paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the public audit command line."""
    parser = argparse.ArgumentParser(description="Check repository submission hygiene")
    parser.add_argument("--root", default=".", help="repository root to inspect")
    parser.add_argument("--strict", action="store_true", help="fail on blocking package violations")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the audit and emit a concise machine-readable status line."""
    args = _parse_args(argv)
    try:
        report, exit_code = audit_repository(args.root, strict=args.strict)
    except (OSError, ValueError) as error:
        print(f"submission audit failed: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "submission_ready": report["submission_ready"],
                "blocking_error_count": len(report["blocking_errors"]),
                "readiness_notice_count": len(report["readiness_notices"]),
            },
            sort_keys=True,
        )
    )
    return exit_code


if __name__ == "__main__":  # pragma: no cover - exercised through CLI smoke.
    raise SystemExit(main())
