"""Create a tiny local ImageFolder and deterministic manifests for shell smoke runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from collections.abc import Sequence

from PIL import Image

from datasets.split_manifest import create_manifests


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest-dir", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    root = Path(args.data_root).expanduser().resolve()
    manifests = Path(args.manifest_dir).expanduser().resolve()
    if root.exists() or manifests.exists():
        raise FileExistsError("smoke fixture root and manifest directory must not already exist")
    for class_index, class_name in enumerate(("alpha", "beta", "gamma")):
        directory = root / class_name
        directory.mkdir(parents=True, exist_ok=False)
        for image_index in range(3):
            Image.new(
                "RGB",
                (32, 32),
                (30 * class_index, 40 * image_index, 90),
            ).save(directory / f"{image_index}.png")
    create_manifests(
        {
            "data": {
                "root": str(root),
                "manifest_dir": str(manifests),
                "num_classes": 3,
                "max_train_per_class": 1,
                "max_val_per_class": 1,
                "max_test_per_class": 1,
                "seed": 42,
            }
        }
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
