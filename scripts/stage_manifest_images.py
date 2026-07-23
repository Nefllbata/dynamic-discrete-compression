"""Create a temporary symlink view of one manifest split for codec CLI input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def stage_manifest_images(manifest_path: str | Path, destination: str | Path) -> Path:
    """Symlink every manifest image into a new flat directory without copying pixels."""
    manifest = Path(manifest_path).expanduser().resolve()
    target = Path(destination).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"manifest does not exist: '{manifest}'")
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"staging directory is not empty: '{target}'")
    target.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"manifest has no records: '{manifest}'")
    for index, record in enumerate(records):
        path_value = record.get("path") if isinstance(record, dict) else None
        if not isinstance(path_value, str):
            raise ValueError(f"manifest row {index + 1} has no string path")
        source = Path(path_value).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"manifest source image is unavailable: '{source}'")
        link = target / f"{index:06d}{source.suffix.lower()}"
        link.symlink_to(source)
    return target


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage one manifest as image symlinks")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    print(stage_manifest_images(args.manifest, args.output))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
