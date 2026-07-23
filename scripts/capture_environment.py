"""Capture privacy-safe reproducibility facts for a local audit record."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Mapping, Sequence

import torch
import yaml


_PACKAGE_DISTRIBUTIONS = {
    "torch": "torch",
    "torchvision": "torchvision",
    "numpy": "numpy",
    "Pillow": "Pillow",
    "PyYAML": "PyYAML",
    "matplotlib": "matplotlib",
    "pytorch_msssim": "pytorch-msssim",
    "pytest": "pytest",
}


def capture_environment(
    *,
    output_path: str | Path = "audit/environment.json",
    repository_root: str | Path = ".",
) -> dict[str, Any]:
    """Write and return a portable environment snapshot without private paths.

    The output deliberately stores only device/version facts and configuration
    seed values.  It never stores the current working directory, a home path,
    environment variables, account names, or Python executable locations.
    """
    root = Path(repository_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("repository_root must be an existing directory")
    destination = _resolve_output(root, output_path)
    cuda_available = bool(torch.cuda.is_available())
    payload: dict[str, Any] = {
        "schema_version": 1,
        "utc_timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git_commit": _git_commit(root),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": {name: _package_version(distribution) for name, distribution in _PACKAGE_DISTRIBUTIONS.items()},
        "cuda": _cuda_facts(cuda_available),
        "randomness": {
            "torch_initial_seed": int(torch.initial_seed()),
            "deterministic_algorithms_enabled": bool(torch.are_deterministic_algorithms_enabled()),
            "configured_seeds": _configured_seeds(root),
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _resolve_output(root: Path, output_path: str | Path) -> Path:
    """Resolve an output inside the requested repository root."""
    supplied = Path(output_path)
    destination = supplied.resolve() if supplied.is_absolute() else (root / supplied).resolve()
    try:
        destination.relative_to(root)
    except ValueError as error:
        raise ValueError("output_path must be inside repository_root") from error
    return destination


def _git_commit(root: Path) -> str:
    """Return the current revision hash without embedding repository location."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = completed.stdout.strip()
    return commit if commit else "unknown"


def _package_version(distribution: str) -> str | None:
    """Return installed package metadata without importing optional packages."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cuda_facts(cuda_available: bool) -> dict[str, Any]:
    """Return CUDA/cuDNN/GPU facts only when CUDA can be queried safely."""
    facts: dict[str, Any] = {
        "available": cuda_available,
        "runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "devices": [],
    }
    if not cuda_available:
        return facts
    devices: list[dict[str, int | str]] = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "name": properties.name,
                "total_memory_bytes": int(properties.total_memory),
            }
        )
    facts["devices"] = devices
    return facts


def _configured_seeds(root: Path) -> dict[str, int | None]:
    """Read declared seed defaults if the project configuration is available."""
    config_path = root / "configs" / "base.yaml"
    if not config_path.is_file():
        return {"data_seed": None, "train_seed": None}
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {"data_seed": None, "train_seed": None}
    data = payload.get("data") if isinstance(payload, Mapping) else None
    train = payload.get("train") if isinstance(payload, Mapping) else None
    data_seed = data.get("seed") if isinstance(data, Mapping) else None
    train_seed = train.get("seed") if isinstance(train, Mapping) else None
    return {
        "data_seed": data_seed if type(data_seed) is int else None,
        "train_seed": train_seed if type(train_seed) is int else None,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the public environment-capture command line."""
    parser = argparse.ArgumentParser(description="Write a privacy-safe environment audit JSON")
    parser.add_argument("--output", default="audit/environment.json", help="repository-relative JSON destination")
    parser.add_argument("--root", default=".", help="repository root")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the environment record and print its repository-relative destination."""
    args = _parse_args(argv)
    try:
        capture_environment(output_path=args.output, repository_root=args.root)
    except (OSError, ValueError) as error:
        print(f"environment capture failed: {error}", file=sys.stderr)
        return 2
    print("audit/environment.json" if args.output == "audit/environment.json" else args.output)
    return 0


if __name__ == "__main__":  # pragma: no cover - command line path.
    raise SystemExit(main())
