"""Manifest-backed image datasets and deterministic data-loader builders."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Final, Iterator

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as tv_transforms

from datasets.transforms import build_transforms
from utils.seed import seed_worker


_SPLITS: Final[tuple[str, ...]] = ("train", "val", "test")
_MAX_SEED: Final[int] = 2**64 - 1
_GENERATION_HINT: Final[str] = (
    "Run `python -m datasets.split_manifest --config configs/base.yaml` first."
)


@dataclass(frozen=True, slots=True)
class _ImageRecord:
    """One validated and normalized manifest row."""

    path: str
    class_name: str
    class_index: int
    split: str
    line_number: int


def _manifest_error(manifest_path: Path, line_number: int, detail: str) -> ValueError:
    """Build a consistent parse error naming its source file and line."""
    return ValueError(
        f"Invalid manifest '{manifest_path}' at line {line_number}: {detail}"
    )


def _normalize_record(
    value: Any,
    manifest_path: Path,
    line_number: int,
) -> _ImageRecord:
    """Validate and normalize one decoded JSONL value."""
    if not isinstance(value, dict):
        raise _manifest_error(
            manifest_path,
            line_number,
            f"each record must be a JSON object, got {type(value).__name__}",
        )

    required_fields = ("path", "class_name", "class_index", "split")
    missing = [field for field in required_fields if field not in value]
    if missing:
        raise _manifest_error(
            manifest_path,
            line_number,
            f"missing required field(s): {', '.join(missing)}",
        )

    raw_path = value["path"]
    if not isinstance(raw_path, str) or not raw_path:
        raise _manifest_error(
            manifest_path,
            line_number,
            "field 'path' must be a non-empty string",
        )
    try:
        normalized_path = str(Path(raw_path).expanduser().resolve())
    except (OSError, RuntimeError, ValueError) as exc:
        raise _manifest_error(
            manifest_path,
            line_number,
            f"field 'path' could not be normalized: {exc}",
        ) from exc

    class_name = value["class_name"]
    if not isinstance(class_name, str):
        raise _manifest_error(
            manifest_path,
            line_number,
            f"field 'class_name' must be a string, got {type(class_name).__name__}",
        )

    class_index = value["class_index"]
    if type(class_index) is not int:
        raise _manifest_error(
            manifest_path,
            line_number,
            f"field 'class_index' must be an int, got {type(class_index).__name__}",
        )
    if class_index < 0:
        raise _manifest_error(
            manifest_path,
            line_number,
            f"field 'class_index' must be non-negative, got {class_index}",
        )

    split = value["split"]
    if not isinstance(split, str):
        raise _manifest_error(
            manifest_path,
            line_number,
            f"field 'split' must be a string, got {type(split).__name__}",
        )
    if split not in _SPLITS:
        allowed = ", ".join(_SPLITS)
        raise _manifest_error(
            manifest_path,
            line_number,
            f"field 'split' must be one of {allowed}, got {split!r}",
        )

    return _ImageRecord(
        path=normalized_path,
        class_name=class_name,
        class_index=class_index,
        split=split,
        line_number=line_number,
    )


def _read_manifest(manifest_path: Path) -> tuple[_ImageRecord, ...]:
    """Parse all non-blank JSONL records with source-aware errors."""
    records: list[_ImageRecord] = []
    seen_paths: dict[str, _ImageRecord] = {}
    with manifest_path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise _manifest_error(
                    manifest_path,
                    line_number,
                    f"line is not valid UTF-8: {exc}",
                ) from exc
            if not line.strip():
                continue
            try:
                decoded = json.loads(line)
            except json.JSONDecodeError as exc:
                raise _manifest_error(
                    manifest_path,
                    line_number,
                    f"malformed JSON: {exc.msg}",
                ) from exc

            record = _normalize_record(decoded, manifest_path, line_number)
            previous = seen_paths.get(record.path)
            if previous is not None:
                raise _manifest_error(
                    manifest_path,
                    line_number,
                    "duplicate normalized path "
                    f"'{record.path}' in split '{record.split}'; first seen at "
                    f"line {previous.line_number} in split '{previous.split}'",
                )
            seen_paths[record.path] = record
            records.append(record)
    return tuple(records)


class ManifestImageDataset(Dataset[dict[str, torch.Tensor | int | str]]):
    """Load images described by a validated JSONL manifest.

    Every record is normalized when the dataset is constructed. Images are
    decoded lazily, converted to RGB, transformed, and returned with a stable
    identifier derived solely from the normalized absolute path.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        if not isinstance(manifest_path, (str, Path)):
            raise TypeError(
                "manifest_path must be a string or pathlib.Path, "
                f"got {type(manifest_path).__name__}"
            )
        normalized_manifest = Path(manifest_path).expanduser().resolve()
        if not normalized_manifest.exists():
            raise FileNotFoundError(
                f"Manifest file does not exist: {normalized_manifest}. "
                f"{_GENERATION_HINT}"
            )
        if not normalized_manifest.is_file():
            raise ValueError(f"Manifest path is not a file: {normalized_manifest}")
        if transform is not None and not callable(transform):
            raise TypeError(
                f"transform must be callable or None, got {type(transform).__name__}"
            )

        self.manifest_path = normalized_manifest
        self.transform: Callable[[Image.Image], torch.Tensor] = (
            tv_transforms.ToTensor() if transform is None else transform
        )
        self._records = _read_manifest(normalized_manifest)

    def __len__(self) -> int:
        """Return the number of manifest records."""
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | str]:
        """Decode, transform, and return one exact sample dictionary."""
        record = self._records[index]
        try:
            with Image.open(record.path) as source_image:
                source_image.load()
                image = source_image.convert("RGB")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to open, decode, or convert image '{record.path}'"
            ) from exc

        transformed = self.transform(image)
        if not isinstance(transformed, torch.Tensor):
            raise TypeError(
                "Image transform must return a torch.Tensor, "
                f"got {type(transformed).__name__} for '{record.path}'"
            )
        if transformed.ndim != 3:
            raise ValueError(
                "Image transform must return a CHW tensor with three dimensions, "
                f"got shape {tuple(transformed.shape)} for '{record.path}'"
            )

        sample_id = hashlib.sha256(record.path.encode("utf-8")).hexdigest()
        return {
            "image": transformed,
            "label": record.class_index,
            "path": record.path,
            "id": sample_id,
        }


def _require_mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Read a required nested configuration mapping."""
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"config['{key}'] must be a mapping")
    return value


def _require_int(
    mapping: Mapping[str, Any],
    key: str,
    dotted_name: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    """Read an exact integer configuration value within inclusive bounds."""
    value = mapping.get(key)
    if type(value) is not int:
        raise TypeError(
            f"{dotted_name} must be an int, got {type(value).__name__}"
        )
    if value < minimum:
        qualifier = "positive" if minimum == 1 else "non-negative"
        raise ValueError(f"{dotted_name} must be {qualifier}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{dotted_name} must be at most {maximum}, got {value}")
    return value


def _manifest_paths(manifest_dir: Path) -> dict[str, Path]:
    """Return resolved fixed manifest paths for all data splits."""
    return {
        split: (manifest_dir / f"{split}.jsonl").resolve() for split in _SPLITS
    }


def _check_manifest_files(manifest_paths: Mapping[str, Path]) -> None:
    """Check manifest availability and reject aliases to one file entity."""
    missing = [path for path in manifest_paths.values() if not path.is_file()]
    if missing:
        listed = ", ".join(f"'{path}'" for path in missing)
        raise FileNotFoundError(
            f"Required manifest file(s) do not exist: {listed}. {_GENERATION_HINT}"
        )

    for left_index, left in enumerate(_SPLITS):
        for right in _SPLITS[left_index + 1 :]:
            left_path = manifest_paths[left]
            right_path = manifest_paths[right]
            if left_path == right_path or left_path.samefile(right_path):
                raise ValueError(
                    f"Manifest splits '{left}' and '{right}' refer to the same "
                    f"file: '{left_path}' and '{right_path}'"
                )


def _validate_datasets(
    datasets: Mapping[str, ManifestImageDataset],
) -> None:
    """Validate split tags and path and filesystem-entity disjointness."""
    paths_by_split: dict[str, set[str]] = {}
    entities_by_split: dict[str, dict[tuple[int, int], _ImageRecord]] = {}
    for expected_split in _SPLITS:
        dataset = datasets[expected_split]
        split_paths: set[str] = set()
        split_entities: dict[tuple[int, int], _ImageRecord] = {}
        for record in dataset._records:
            if record.split != expected_split:
                raise ValueError(
                    f"Manifest '{dataset.manifest_path}' line {record.line_number} "
                    f"belongs to split '{record.split}', expected "
                    f"'{expected_split}' for path '{record.path}'"
                )
            split_paths.add(record.path)
            try:
                stat_result = Path(record.path).stat()
            except OSError:
                continue
            entity = (stat_result.st_dev, stat_result.st_ino)
            previous = split_entities.get(entity)
            if previous is not None:
                raise ValueError(
                    f"Manifest split '{expected_split}' contains paths "
                    f"'{previous.path}' and '{record.path}' that refer to the "
                    "same filesystem entity"
                )
            split_entities[entity] = record
        paths_by_split[expected_split] = split_paths
        entities_by_split[expected_split] = split_entities

    for left_index, left in enumerate(_SPLITS):
        for right in _SPLITS[left_index + 1 :]:
            entity_overlap = (
                entities_by_split[left].keys() & entities_by_split[right].keys()
            )
            if entity_overlap:
                entity = min(entity_overlap)
                left_record = entities_by_split[left][entity]
                right_record = entities_by_split[right][entity]
                raise ValueError(
                    f"Manifest splits '{left}' and '{right}' contain paths "
                    f"'{left_record.path}' and '{right_record.path}' that refer "
                    "to the same filesystem entity"
                )
            overlap = paths_by_split[left] & paths_by_split[right]
            if overlap:
                path = min(overlap)
                raise ValueError(
                    f"Manifest splits '{left}' and '{right}' overlap at '{path}'"
                )


class _IsolatedRNGIterator(Iterator[Any]):
    """Run each base-iterator step with private Python and CPU torch RNG state."""

    def __init__(self, base_iterator: Iterator[Any], seed: int) -> None:
        self._base_iterator = base_iterator
        self._python_state = random.Random(seed).getstate()
        torch_generator = torch.Generator()
        torch_generator.manual_seed(seed)
        self._torch_state = torch_generator.get_state().clone()

    def __iter__(self) -> _IsolatedRNGIterator:
        """Return this stateful iterator."""
        return self

    def __next__(self) -> Any:
        """Advance once while restoring caller RNG state before returning."""
        caller_python_state = random.getstate()
        caller_torch_state = torch.random.get_rng_state().clone()
        try:
            random.setstate(self._python_state)
            torch.random.set_rng_state(self._torch_state)
            try:
                return next(self._base_iterator)
            finally:
                self._python_state = random.getstate()
                self._torch_state = torch.random.get_rng_state().clone()
        finally:
            random.setstate(caller_python_state)
            torch.random.set_rng_state(caller_torch_state)


class _ReproducibleDataLoader(DataLoader[Any]):
    """Isolate main-process augmentation RNG state for zero-worker loading."""

    def __init__(
        self,
        *args: Any,
        main_process_seed: int,
        **kwargs: Any,
    ) -> None:
        self._main_process_seed = main_process_seed
        self._iteration_index = 0
        super().__init__(*args, **kwargs)

    def __iter__(self) -> Iterator[Any]:
        """Yield one deterministic epoch without leaking main-process RNG state."""
        base_iterator = super().__iter__()
        if self.num_workers > 0:
            return base_iterator

        iteration_seed = (
            self._main_process_seed + self._iteration_index
        ) % (_MAX_SEED + 1)
        self._iteration_index += 1
        return _IsolatedRNGIterator(base_iterator, iteration_seed)


def build_dataloaders(config: dict[str, Any]) -> dict[str, DataLoader[Any]]:
    """Build fixed, deterministic train, validation, and test data loaders."""
    if not isinstance(config, dict):
        raise TypeError(f"config must be a dict, got {type(config).__name__}")
    data = _require_mapping(config, "data")
    train = _require_mapping(config, "train")

    raw_manifest_dir = data.get("manifest_dir")
    if not isinstance(raw_manifest_dir, (str, Path)):
        raise TypeError(
            "data.manifest_dir must be a string or pathlib.Path, "
            f"got {type(raw_manifest_dir).__name__}"
        )
    manifest_dir = Path(raw_manifest_dir).expanduser().resolve()
    manifest_paths = _manifest_paths(manifest_dir)
    _check_manifest_files(manifest_paths)

    image_size = _require_int(
        data,
        "image_size",
        "data.image_size",
        minimum=1,
    )
    batch_size = _require_int(
        data,
        "batch_size",
        "data.batch_size",
        minimum=1,
    )
    num_workers = _require_int(
        data,
        "num_workers",
        "data.num_workers",
        minimum=0,
    )
    seed = _require_int(
        train,
        "seed",
        "train.seed",
        minimum=0,
        maximum=_MAX_SEED,
    )

    transforms_by_split = build_transforms(image_size)
    datasets = {
        split: ManifestImageDataset(
            manifest_paths[split],
            transform=transforms_by_split[split],
        )
        for split in _SPLITS
    }
    _validate_datasets(datasets)
    if not datasets["train"]:
        raise ValueError("The train manifest must contain at least one record")

    pin_memory = torch.cuda.is_available()
    loaders: dict[str, DataLoader[Any]] = {}
    for offset, split in enumerate(_SPLITS):
        split_seed = (seed + offset) % (_MAX_SEED + 1)
        generator = torch.Generator()
        generator.manual_seed(split_seed)
        loaders[split] = _ReproducibleDataLoader(
            datasets[split],
            main_process_seed=split_seed,
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            generator=generator,
        )
    return loaders


__all__ = ["ManifestImageDataset", "build_dataloaders"]
