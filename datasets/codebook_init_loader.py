"""Train-only deterministic loader used to seed fine residual codebooks."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from pathlib import Path
import random
from typing import Any, cast

from torch.utils.data import DataLoader

from datasets.image_folder import ManifestImageDataset
from datasets.transforms import build_eval_transform


def _mapping(value: object, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    return value


def _positive_int(value: object, path: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{path} must be a positive int")
    return value


def _initialization_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    quantizer = _mapping(config.get("quantizer"), "quantizer")
    fine = _mapping(quantizer.get("fine"), "quantizer.fine")
    return _mapping(fine.get("initialization"), "quantizer.fine.initialization")


def build_codebook_init_loader(
    config: Mapping[str, Any],
    manifest_path: str | Path,
) -> DataLoader[dict[str, object]]:
    """Build a zero-worker, train-only, reproducibly ordered init DataLoader.

    The loader deliberately has no randomized transform, sampler, or worker
    scheduling.  Audit metadata is attached to the returned standard
    :class:`~torch.utils.data.DataLoader` as immutable tuple/string attributes:
    ``codebook_init_sample_ids`` and ``codebook_init_manifest_hash``.
    """
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    data = _mapping(config.get("data"), "data")
    init = _initialization_config(config)
    image_size = _positive_int(data.get("image_size"), "data.image_size")
    batch_size = _positive_int(data.get("batch_size"), "data.batch_size")
    max_images = _positive_int(init.get("max_images", 512), "quantizer.fine.initialization.max_images")
    seed = init.get("seed", data.get("seed", 42))
    if type(seed) is not int or seed < 0:
        raise ValueError("quantizer.fine.initialization.seed must be a non-negative int")
    resolved = Path(manifest_path).expanduser().resolve()
    if resolved.name != "train.jsonl":
        raise ValueError("codebook initialization accepts only the train manifest")
    dataset = ManifestImageDataset(resolved, transform=build_eval_transform(image_size))
    if not dataset._records:  # noqa: SLF001 - this module owns deterministic ordering.
        raise ValueError("train manifest is empty for codebook initialization")
    if any(record.split != "train" for record in dataset._records):  # noqa: SLF001
        raise ValueError("codebook initialization may use only train records")
    ordered = list(dataset._records)  # noqa: SLF001
    ordered.sort(key=lambda record: hashlib.sha256(record.path.encode("utf-8")).hexdigest())
    random.Random(seed).shuffle(ordered)
    dataset._records = tuple(ordered[:max_images])  # noqa: SLF001
    sample_ids = tuple(
        hashlib.sha256(record.path.encode("utf-8")).hexdigest()
        for record in dataset._records  # noqa: SLF001
    )
    loader: DataLoader[dict[str, object]] = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    # DataLoader intentionally permits per-instance metadata; returning it
    # keeps the public function's natural loader interface unchanged.
    setattr(loader, "codebook_init_sample_ids", sample_ids)
    setattr(loader, "codebook_init_manifest_hash", hashlib.sha256(resolved.read_bytes()).hexdigest())
    setattr(loader, "codebook_init_source_image_count", len(dataset))
    return loader


__all__ = ["build_codebook_init_loader"]
