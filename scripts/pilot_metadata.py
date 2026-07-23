"""Record local pilot provenance without copying images or inventing results."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Sequence


_MANIFEST_FILES = ("train.jsonl", "val.jsonl", "test.jsonl", "classes.txt")


def write_pilot_metadata(
    *,
    pilot_root: str | Path,
    data_root: str | Path,
    manifest_dir: str | Path,
    repo_root: str | Path,
    device: str,
    batch_size: int,
    started_at: str,
    completed_at: str | None = None,
) -> Path:
    """Write exact pilot manifest provenance and runtime controls as JSON."""
    root = Path(pilot_root).expanduser().resolve()
    manifests = Path(manifest_dir).expanduser().resolve()
    repository = Path(repo_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"pilot_root must exist as a directory: '{root}'")
    if not Path(data_root).expanduser().is_dir():
        raise ValueError("data_root must exist as a directory")
    if type(batch_size) is not int or batch_size not in {16, 32}:
        raise ValueError("batch_size must be either 16 or 32")
    files = [manifests / name for name in _MANIFEST_FILES]
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"pilot manifests are incomplete: {missing}")
    split_counts = {
        name.removesuffix(".jsonl"): sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        for name, path in (("train.jsonl", manifests / "train.jsonl"), ("val.jsonl", manifests / "val.jsonl"), ("test.jsonl", manifests / "test.jsonl"))
    }
    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "data_root": str(Path(data_root).expanduser().resolve()),
        "manifest_dir": str(manifests),
        "classes": (manifests / "classes.txt").read_text(encoding="utf-8").splitlines(),
        "split_counts": split_counts,
        "manifest_hash": _manifest_hash(manifests),
        "commit_hash": _git_commit(repository),
        "device": device,
        "batch_size": batch_size,
        "started_at": started_at,
        "completed_at": completed_at,
        "duration_seconds": _duration_seconds(started_at, completed_at),
    }
    destination = root / "pilot_run.json"
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


def _manifest_hash(directory: Path) -> str:
    """Hash exact manifest/class bytes in a labeled, deterministic order."""
    digest = hashlib.sha256()
    for name in _MANIFEST_FILES:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update((directory / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _duration_seconds(started_at: str, completed_at: str | None) -> float | None:
    """Return wall-clock duration when both runner timestamps are available."""
    if completed_at is None:
        return None
    try:
        start = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        end = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("started_at and completed_at must be ISO-8601 timestamps") from error
    duration = (end - start).total_seconds()
    if duration < 0.0:
        raise ValueError("completed_at must not precede started_at")
    return duration


def _git_commit(repository: Path) -> str:
    """Return a source commit hash without serializing the repository path."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unknown"
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else "unknown"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write real-data pilot provenance metadata")
    parser.add_argument("--pilot-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--started-at", required=True)
    parser.add_argument("--completed-at")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    path = write_pilot_metadata(
        pilot_root=args.pilot_root,
        data_root=args.data_root,
        manifest_dir=args.manifest_dir,
        repo_root=args.repo_root,
        device=args.device,
        batch_size=args.batch_size,
        started_at=args.started_at,
        completed_at=args.completed_at,
    )
    print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
