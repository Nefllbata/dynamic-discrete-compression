"""Create deterministic train, validation, and test manifests from local images."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import shutil
from tempfile import mkdtemp
from typing import Any, Final

from utils.config import load_config


_LOGGER = logging.getLogger(__name__)
_MAX_SEED: Final[int] = 2**64 - 1
SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".ppm",
        ".bmp",
        ".pgm",
        ".tif",
        ".tiff",
        ".webp",
    }
)
SPLITS: Final[tuple[str, ...]] = ("train", "val", "test")


@dataclass(frozen=True, slots=True)
class _ManifestRecord:
    """One fully materialized JSONL manifest row."""

    path: str
    class_name: str
    class_index: int
    split: str

    def as_dict(self) -> dict[str, str | int]:
        """Return fields in the stable order used for JSON serialization."""
        return {
            "path": self.path,
            "class_name": self.class_name,
            "class_index": self.class_index,
            "split": self.split,
        }


def _require_data_mapping(config: dict[str, Any]) -> Mapping[str, Any]:
    """Extract the data configuration with a readable failure mode."""
    data = config.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("config['data'] must be a mapping")
    return data


def _require_non_negative_int(
    data: Mapping[str, Any],
    key: str,
    *,
    maximum: int | None = None,
) -> int:
    """Read a non-negative integer with an optional inclusive upper bound."""
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"data.{key} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"data.{key} must be a non-negative integer, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"data.{key} must be at most {maximum}, got {value}")
    return value


def _optional_class_limit(data: Mapping[str, Any]) -> int | None:
    """Read an optional positive deterministic cap on sorted class directories."""
    if "class_limit" not in data:
        return None
    value = _require_non_negative_int(data, "class_limit")
    if value == 0:
        raise ValueError("data.class_limit must be positive when provided, got 0")
    return value


def _require_path(data: Mapping[str, Any], key: str) -> Path:
    """Read and resolve a filesystem path from the data configuration."""
    value = data.get(key)
    if not isinstance(value, (str, Path)):
        raise ValueError(f"data.{key} must be a filesystem path")
    return Path(value).expanduser().resolve()


def _discover_classes(root: Path) -> list[tuple[str, list[Path]]]:
    """Find sorted, resolved image paths grouped by immediate class directory."""
    discovered: list[tuple[str, list[Path]]] = []
    seen_paths: dict[Path, tuple[str, Path]] = {}
    seen_entities: dict[tuple[int, int], tuple[str, Path]] = {}
    class_dirs = sorted(
        (candidate for candidate in root.iterdir() if candidate.is_dir()),
        key=lambda candidate: candidate.name,
    )

    for class_dir in class_dirs:
        if "\n" in class_dir.name or "\r" in class_dir.name:
            raise ValueError(
                f"Invalid class name {class_dir.name!r}: carriage returns and "
                "newlines are not allowed"
            )
        images: list[Path] = []
        candidates = sorted(
            (
                candidate
                for candidate in class_dir.rglob("*")
                if candidate.is_file()
                and candidate.suffix.lower() in SUPPORTED_EXTENSIONS
            ),
            key=lambda candidate: str(candidate),
        )
        for candidate in candidates:
            resolved = candidate.resolve()
            previous = seen_paths.get(resolved)
            if previous is not None:
                previous_class, previous_path = previous
                raise ValueError(
                    "Duplicate or ambiguous image path after resolution: "
                    f"'{candidate}' in class '{class_dir.name}' and "
                    f"'{previous_path}' in class '{previous_class}' both resolve "
                    f"to '{resolved}'"
                )
            seen_paths[resolved] = (class_dir.name, candidate)

            stat_result = resolved.stat()
            entity = (stat_result.st_dev, stat_result.st_ino)
            previous_entity = seen_entities.get(entity)
            if previous_entity is not None:
                previous_class, previous_path = previous_entity
                raise ValueError(
                    "Duplicate or ambiguous image file entity: "
                    f"'{candidate}' in class '{class_dir.name}' and "
                    f"'{previous_path}' in class '{previous_class}' refer to "
                    "the same filesystem entity "
                    f"(device {entity[0]}, inode {entity[1]})"
                )
            seen_entities[entity] = (class_dir.name, candidate)
            images.append(resolved)

        discovered.append(
            (class_dir.name, sorted(images, key=lambda image: str(image)))
        )

    if not any(images for _, images in discovered):
        raise ValueError(
            f"data.root contains no class directories with supported images: {root}"
        )
    return discovered


def _class_seed(seed: int, class_name: str) -> int:
    """Derive a stable class-local seed from the configured seed and class name."""
    digest = hashlib.sha256(f"{seed}:{class_name}".encode("utf-8")).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def _build_records(
    classes: list[tuple[str, list[Path]]],
    seed: int,
    caps: Mapping[str, int],
) -> dict[str, list[_ManifestRecord]]:
    """Shuffle per class and slice disjoint split records in split order."""
    records: dict[str, list[_ManifestRecord]] = {split: [] for split in SPLITS}
    requested = sum(caps.values())

    for class_index, (class_name, sorted_paths) in enumerate(classes):
        available = len(sorted_paths)
        if available < requested:
            _LOGGER.warning(
                "Class %r has %d supported images, but %d were requested",
                class_name,
                available,
                requested,
            )

        shuffled = list(sorted_paths)
        random.Random(_class_seed(seed, class_name)).shuffle(shuffled)
        offset = 0
        for split in SPLITS:
            split_paths = shuffled[offset : offset + caps[split]]
            offset += caps[split]
            records[split].extend(
                _ManifestRecord(
                    path=str(path),
                    class_name=class_name,
                    class_index=class_index,
                    split=split,
                )
                for path in split_paths
            )
    return records


def _validate_record_paths(records: Mapping[str, list[_ManifestRecord]]) -> None:
    """Reject non-absolute, duplicate, or cross-split record paths."""
    path_sets: dict[str, set[Path]] = {}
    for split in SPLITS:
        paths = [Path(record.path) for record in records[split]]
        if any(not path.is_absolute() for path in paths):
            raise ValueError(f"Manifest split '{split}' contains a non-absolute path")
        unique_paths = set(paths)
        if len(unique_paths) != len(paths):
            raise ValueError(f"Manifest split '{split}' contains duplicate paths")
        path_sets[split] = unique_paths

    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            overlap = path_sets[left] & path_sets[right]
            if overlap:
                example = min(overlap, key=lambda path: str(path))
                raise ValueError(
                    f"Manifest splits '{left}' and '{right}' overlap at '{example}'"
                )


def _manifest_paths(directory: Path) -> dict[str, Path]:
    """Return the four fixed manifest paths below ``directory``."""
    return {
        "train": directory / "train.jsonl",
        "val": directory / "val.jsonl",
        "test": directory / "test.jsonl",
        "classes": directory / "classes.txt",
    }


def _write_manifest_files(
    paths: Mapping[str, Path],
    records: Mapping[str, list[_ManifestRecord]],
    class_names: list[str],
) -> None:
    """Write all four files with deterministic UTF-8 formatting."""
    for split in SPLITS:
        with paths[split].open("w", encoding="utf-8", newline="\n") as handle:
            for record in records[split]:
                line = json.dumps(
                    record.as_dict(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                handle.write(f"{line}\n")

    with paths["classes"].open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(f"{class_name}\n" for class_name in class_names))


def _path_entry_exists(path: Path) -> bool:
    """Return whether a directory entry exists, including a dangling symlink."""
    return os.path.lexists(path)


def _rollback_publication(
    backups: Mapping[Path, Path],
    published: list[Path],
) -> list[BaseException]:
    """Best-effort rollback and return every removal or restoration failure."""
    errors: list[BaseException] = []
    for target in reversed(published):
        try:
            if _path_entry_exists(target):
                target.unlink()
        except BaseException as exc:
            _LOGGER.exception("Failed to remove newly published manifest %s", target)
            errors.append(exc)

    for target, backup in reversed(tuple(backups.items())):
        try:
            if _path_entry_exists(backup):
                os.replace(backup, target)
        except BaseException as exc:
            _LOGGER.exception(
                "Failed to restore manifest backup %s to %s",
                backup,
                target,
            )
            errors.append(exc)
    return errors


def _write_manifests(
    manifest_dir: Path,
    records: Mapping[str, list[_ManifestRecord]],
    class_names: list[str],
) -> dict[str, Path]:
    """Stage and transactionally publish already-validated manifest contents."""
    if manifest_dir.exists() and not manifest_dir.is_dir():
        raise ValueError(f"data.manifest_dir is not a directory: {manifest_dir}")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    outputs = _manifest_paths(manifest_dir)

    staging_root = Path(
        mkdtemp(
            dir=manifest_dir,
            prefix=".manifest-recovery-",
        )
    )
    try:
        new_dir = staging_root / "new"
        backup_dir = staging_root / "backups"
        new_dir.mkdir()
        backup_dir.mkdir()
        staged = _manifest_paths(new_dir)

        _write_manifest_files(staged, records, class_names)

        for target in outputs.values():
            if target.is_dir() and not target.is_symlink():
                raise ValueError(
                    f"Manifest output path is an existing directory: {target}"
                )
    except BaseException:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise

    backups: dict[Path, Path] = {}
    published: list[Path] = []
    try:
        for target in outputs.values():
            if _path_entry_exists(target):
                backup = backup_dir / target.name
                backups[target] = backup
                os.replace(target, backup)

        for name, target in outputs.items():
            published.append(target)
            os.replace(staged[name], target)
    except BaseException as original_error:
        rollback_errors = _rollback_publication(backups, published)
        if rollback_errors:
            details = "; ".join(str(error) for error in rollback_errors)
            raise RuntimeError(
                "Manifest publication failed and rollback was incomplete; "
                f"recovery directory preserved at '{staging_root}'. "
                f"Rollback errors: {details}"
            ) from original_error
        shutil.rmtree(staging_root, ignore_errors=True)
        raise

    shutil.rmtree(staging_root)
    return outputs


def create_manifests(config: dict[str, Any]) -> dict[str, Path]:
    """Create fixed, deterministic manifests from an ImageFolder-style tree.

    The immediate child directories of ``data.root`` define classes. Supported
    images are found recursively inside each class, resolved to absolute paths,
    shuffled with a stable class-local RNG, and sliced without replacement in
    train, validation, then test order.

    Args:
        config: Configuration mapping containing ``data.root``,
            ``data.manifest_dir``, the three per-class maxima, ``data.seed``, and
            ``data.num_classes``.  Optional ``data.class_limit`` selects a stable
            lexicographic subset of class directories before splitting.

    Returns:
        Absolute paths keyed by ``train``, ``val``, ``test``, and ``classes``.

    Raises:
        ValueError: If configuration values, the image root, discovered paths,
            or split disjointness are invalid.
        RuntimeError: If publication fails and prior manifests cannot be fully
            restored; the error identifies the preserved recovery directory.
    """
    if not isinstance(config, dict):
        raise ValueError("config must be a dictionary")
    data = _require_data_mapping(config)
    root = _require_path(data, "root")
    manifest_dir = _require_path(data, "manifest_dir")
    if not root.exists() or not root.is_dir():
        raise ValueError(
            f"data.root must exist and be a directory, got: {root}"
        )

    seed = _require_non_negative_int(data, "seed", maximum=_MAX_SEED)
    num_classes = _require_non_negative_int(data, "num_classes")
    if num_classes == 0:
        raise ValueError("data.num_classes must be positive, got 0")
    caps = {
        "train": _require_non_negative_int(data, "max_train_per_class"),
        "val": _require_non_negative_int(data, "max_val_per_class"),
        "test": _require_non_negative_int(data, "max_test_per_class"),
    }

    discovered_classes = _discover_classes(root)
    class_limit = _optional_class_limit(data)
    if class_limit is not None:
        if len(discovered_classes) < class_limit:
            raise ValueError(
                f"data.class_limit requests {class_limit} classes, but data.root "
                f"contains only {len(discovered_classes)} class directories"
            )
        # _discover_classes sorts by name, so this subset is stable across
        # machines and needs no source-data copies or extra random sampling.
        classes = discovered_classes[:class_limit]
    else:
        classes = discovered_classes
    if len(classes) != num_classes:
        _LOGGER.warning(
            "Discovered %d classes, but data.num_classes requests %d",
            len(classes),
            num_classes,
        )

    records = _build_records(classes, seed, caps)
    _validate_record_paths(records)
    class_names = [class_name for class_name, _ in classes]
    outputs = _write_manifests(manifest_dir, records, class_names)

    _LOGGER.info(
        "Created manifests: classes=%d train=%d val=%d test=%d seed=%d output_dir=%s",
        len(classes),
        len(records["train"]),
        len(records["val"]),
        len(records["test"]),
        seed,
        manifest_dir,
    )
    return outputs


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for manifest generation."""
    parser = argparse.ArgumentParser(
        description="Create deterministic manifests from local class directories."
    )
    parser.add_argument("--config", required=True, help="Path to a YAML config file")
    parser.add_argument(
        "overrides",
        nargs="*",
        metavar="key=value",
        help="Optional dotted configuration overrides",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    """Run the split-manifest CLI and return the generated output paths."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
    config = load_config(args.config, args.overrides)
    return create_manifests(config)


if __name__ == "__main__":
    main()
