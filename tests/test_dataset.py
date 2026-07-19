"""Tests for image transforms and deterministic split manifests."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import random
import re
from typing import Any

from PIL import Image
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler
from torchvision import transforms as tv_transforms

from datasets.image_folder import ManifestImageDataset, build_dataloaders
import datasets.split_manifest as split_manifest_module
from datasets.split_manifest import create_manifests
from datasets.transforms import (
    build_eval_transform,
    build_train_transform,
    build_transforms,
)


CLASS_NAMES = ("zebra", "ant", "middle")
_MAX_SEED = 2**64 - 1


def _write_rgb_image(path: Path, color: tuple[int, int, int]) -> None:
    """Create one small RGB test image at ``path``."""
    Image.new("RGB", (18, 14), color).save(path)


def _write_patterned_rgb_image(path: Path, offset: int) -> None:
    """Create an asymmetric RGB texture that exposes random augmentation state."""
    width, height = 53, 41
    image = Image.new("RGB", (width, height))
    image.putdata(
        [
            (
                (x * 17 + y * 3 + offset * 29) % 256,
                (x * 5 + y * 19 + offset * 47) % 256,
                (x * x + y * 11 + offset * 13) % 256,
            )
            for y in range(height)
            for x in range(width)
        ]
    )
    image.save(path)


def _make_image_root(root: Path, images_per_class: int = 8) -> Path:
    """Build a three-class ImageFolder-style tree using only local images."""
    root.mkdir()
    for class_offset, class_name in enumerate(CLASS_NAMES):
        class_dir = root / class_name
        class_dir.mkdir()
        for image_index in range(images_per_class):
            suffix = ".JPG" if image_index == images_per_class - 1 else ".png"
            _write_rgb_image(
                class_dir / f"nested-{image_index:02d}{suffix}",
                (
                    class_offset * 50,
                    image_index * 20 % 256,
                    (class_offset + image_index) * 25 % 256,
                ),
            )
        nested = class_dir / "nested"
        nested.mkdir()
        _write_rgb_image(nested / "recursive.webp", (1, 2, 3))
        (class_dir / "ignored.gif").write_text("not selected", encoding="utf-8")
        (nested / "notes.txt").write_text("not selected", encoding="utf-8")
    return root


def _manifest_config(
    root: Path,
    manifest_dir: Path,
    *,
    train_cap: int = 3,
    val_cap: int = 2,
    test_cap: int = 1,
    seed: int = 17,
    num_classes: int = 3,
) -> dict[str, Any]:
    """Return the Task 2 configuration subset used by manifest creation."""
    return {
        "data": {
            "root": str(root),
            "manifest_dir": str(manifest_dir),
            "max_train_per_class": train_cap,
            "max_val_per_class": val_cap,
            "max_test_per_class": test_cap,
            "seed": seed,
            "num_classes": num_classes,
        }
    }


def _read_records(path: Path) -> list[dict[str, object]]:
    """Decode every non-empty JSONL line from one manifest."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> Path:
    """Write records as UTF-8 JSONL and return the manifest path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{json.dumps(record)}\n" for record in records),
        encoding="utf-8",
    )
    return path


def _loader_config(
    manifest_dir: Path,
    *,
    batch_size: int = 2,
    num_workers: int = 0,
    seed: int = 31,
) -> dict[str, Any]:
    """Return the minimal Task 3 configuration consumed by data loaders."""
    return {
        "data": {
            "manifest_dir": str(manifest_dir),
            "image_size": 128,
            "batch_size": batch_size,
            "num_workers": num_workers,
        },
        "train": {"seed": seed},
    }


def _make_loader_manifests(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Create two disjoint images and records for each fixed split."""
    manifest_dir = tmp_path / "loader-manifests"
    for split_offset, split in enumerate(("train", "val", "test")):
        records: list[dict[str, object]] = []
        for class_index in range(2):
            image_path = tmp_path / f"{split}-{class_index}.png"
            if split == "train":
                _write_patterned_rgb_image(image_path, class_index)
            else:
                _write_rgb_image(
                    image_path,
                    (split_offset * 50, class_index * 80, 25),
                )
            records.append(
                {
                    "path": str(image_path),
                    "class_name": f"class-{class_index}",
                    "class_index": class_index,
                    "split": split,
                }
            )
        _write_jsonl(manifest_dir / f"{split}.jsonl", records)
    return manifest_dir, _loader_config(manifest_dir)


def test_create_manifests_is_byte_stable_and_returns_expected_files(
    tmp_path: Path,
) -> None:
    root = _make_image_root(tmp_path / "images")
    config = _manifest_config(root, tmp_path / "manifests")

    first = create_manifests(config)
    first_bytes = {name: path.read_bytes() for name, path in first.items()}
    second = create_manifests(config)

    assert set(first) == {"train", "val", "test", "classes"}
    assert first_bytes == {name: path.read_bytes() for name, path in second.items()}
    assert all(path.is_file() for path in first.values())


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_manifest_publication_replaces_links_without_mutating_their_victim(
    tmp_path: Path,
    link_kind: str,
) -> None:
    root = _make_image_root(tmp_path / "images")
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    victim = tmp_path / "victim.txt"
    victim_text = "must remain untouched\n"
    victim.write_text(victim_text, encoding="utf-8")
    target = manifest_dir / "train.jsonl"
    if link_kind == "symlink":
        target.symlink_to(victim)
    else:
        os.link(victim, target)

    manifests = create_manifests(_manifest_config(root, manifest_dir))

    assert victim.read_text(encoding="utf-8") == victim_text
    assert manifests["train"] == target.resolve()
    assert target.is_file()
    assert not target.is_symlink()
    assert target.stat().st_ino != victim.stat().st_ino
    assert _read_records(target)


def test_manifest_records_are_absolute_complete_and_disjoint(tmp_path: Path) -> None:
    root = _make_image_root(tmp_path / "images")
    manifests = create_manifests(_manifest_config(root, tmp_path / "manifests"))

    records_by_split = {
        split: _read_records(manifests[split]) for split in ("train", "val", "test")
    }
    expected_class_indices = {"ant": 0, "middle": 1, "zebra": 2}
    expected_counts = {"train": 9, "val": 6, "test": 3}

    for split, records in records_by_split.items():
        assert len(records) == expected_counts[split]
        for record in records:
            assert set(record) == {"path", "class_name", "class_index", "split"}
            assert Path(str(record["path"])).is_absolute()
            assert record["class_index"] == expected_class_indices[record["class_name"]]
            assert record["split"] == split
            assert Path(str(record["path"])).suffix.lower() not in {".gif", ".txt"}

    path_sets = {
        split: {str(record["path"]) for record in records}
        for split, records in records_by_split.items()
    }
    assert path_sets["train"].isdisjoint(path_sets["val"])
    assert path_sets["train"].isdisjoint(path_sets["test"])
    assert path_sets["val"].isdisjoint(path_sets["test"])


def test_classes_file_is_lexicographically_sorted(tmp_path: Path) -> None:
    root = _make_image_root(tmp_path / "images")

    manifests = create_manifests(_manifest_config(root, tmp_path / "manifests"))

    assert manifests["classes"].read_text(encoding="utf-8").splitlines() == [
        "ant",
        "middle",
        "zebra",
    ]


def test_all_immediate_class_directories_keep_globally_fixed_indices(
    tmp_path: Path,
) -> None:
    root = tmp_path / "images"
    (root / "ant-empty").mkdir(parents=True)
    populated_class = root / "zebra-populated"
    populated_class.mkdir()
    _write_rgb_image(populated_class / "image.png", (1, 2, 3))
    config = _manifest_config(
        root,
        tmp_path / "manifests",
        train_cap=1,
        val_cap=0,
        test_cap=0,
        num_classes=2,
    )

    manifests = create_manifests(config)

    assert manifests["classes"].read_text(encoding="utf-8").splitlines() == [
        "ant-empty",
        "zebra-populated",
    ]
    record = _read_records(manifests["train"])[0]
    assert record["class_name"] == "zebra-populated"
    assert record["class_index"] == 1


@pytest.mark.parametrize("line_break", ["\n", "\r", "\r\n"])
def test_create_manifests_rejects_class_names_with_line_breaks_before_writing(
    tmp_path: Path,
    line_break: str,
) -> None:
    root = tmp_path / "images"
    class_dir = root / f"bad{line_break}class"
    class_dir.mkdir(parents=True)
    _write_rgb_image(class_dir / "image.png", (1, 2, 3))
    manifest_dir = tmp_path / "manifests"

    with pytest.raises(ValueError, match="class name"):
        create_manifests(
            _manifest_config(root, manifest_dir, num_classes=1)
        )

    assert not manifest_dir.exists()


def test_manifest_scan_filters_extensions_without_decoding(tmp_path: Path) -> None:
    root = tmp_path / "images"
    class_dir = root / "only-class"
    class_dir.mkdir(parents=True)
    corrupt_supported_image = class_dir / "accepted.JpEg"
    corrupt_supported_image.write_text("not actually an image", encoding="utf-8")
    (class_dir / "rejected.gif").write_text("validity is irrelevant", encoding="utf-8")
    config = _manifest_config(
        root,
        tmp_path / "manifests",
        train_cap=1,
        val_cap=0,
        test_cap=0,
        num_classes=1,
    )

    manifests = create_manifests(config)

    assert _read_records(manifests["train"])[0]["path"] == str(
        corrupt_supported_image.resolve()
    )
    assert _read_records(manifests["val"]) == []
    assert _read_records(manifests["test"]) == []


def test_shortage_and_class_count_mismatch_are_warnings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = tmp_path / "images"
    class_dir = root / "small"
    class_dir.mkdir(parents=True)
    for index in range(2):
        _write_rgb_image(class_dir / f"{index}.png", (index, 0, 0))
    config = _manifest_config(
        root,
        tmp_path / "manifests",
        train_cap=3,
        val_cap=2,
        test_cap=1,
        num_classes=7,
    )

    with caplog.at_level(logging.WARNING):
        manifests = create_manifests(config)

    messages = [record.getMessage() for record in caplog.records]
    assert any("small" in message and "2" in message and "6" in message for message in messages)
    assert any("1" in message and "7" in message for message in messages)
    assert {record.name for record in caplog.records} == {"datasets.split_manifest"}
    assert sum(len(_read_records(manifests[name])) for name in ("train", "val", "test")) == 2


@pytest.mark.parametrize("root_kind", ["missing", "file"])
def test_create_manifests_rejects_invalid_root(
    tmp_path: Path,
    root_kind: str,
) -> None:
    root = tmp_path / root_kind
    if root_kind == "file":
        root.write_text("not a directory", encoding="utf-8")

    with pytest.raises(ValueError, match="root"):
        create_manifests(_manifest_config(root, tmp_path / "manifests"))


def test_create_manifests_rejects_root_without_supported_images(tmp_path: Path) -> None:
    root = tmp_path / "images"
    (root / "empty-class").mkdir(parents=True)
    (root / "empty-class" / "readme.txt").write_text("empty", encoding="utf-8")

    with pytest.raises(ValueError, match="supported image"):
        create_manifests(_manifest_config(root, tmp_path / "manifests"))

    assert not (tmp_path / "manifests").exists()


def test_create_manifests_rejects_a_directory_at_an_output_path(
    tmp_path: Path,
) -> None:
    root = _make_image_root(tmp_path / "images")
    manifest_dir = tmp_path / "manifests"
    directory_target = manifest_dir / "train.jsonl"
    directory_target.mkdir(parents=True)

    with pytest.raises(ValueError, match="directory"):
        create_manifests(_manifest_config(root, manifest_dir))

    assert list(manifest_dir.iterdir()) == [directory_target]


def test_failed_publication_rolls_back_every_existing_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _make_image_root(tmp_path / "images")
    manifest_dir = tmp_path / "manifests"
    config = _manifest_config(
        root,
        manifest_dir,
        train_cap=1,
        val_cap=1,
        test_cap=1,
    )
    outputs = create_manifests(config)
    original_bytes = {name: path.read_bytes() for name, path in outputs.items()}
    config["data"]["max_train_per_class"] = 4
    config["data"]["max_val_per_class"] = 0
    config["data"]["max_test_per_class"] = 0

    real_replace = os.replace
    publication_count = 0
    injected_failure = False

    def fail_during_second_publication(
        source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        destination: str | bytes | os.PathLike[str] | os.PathLike[bytes],
    ) -> None:
        nonlocal publication_count, injected_failure
        destination_path = Path(destination)
        if not injected_failure and destination_path.parent == manifest_dir:
            publication_count += 1
            if publication_count == 2:
                injected_failure = True
                raise OSError("injected publication failure")
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_during_second_publication)

    with pytest.raises(OSError, match="injected publication failure"):
        create_manifests(config)

    assert injected_failure
    assert original_bytes == {name: path.read_bytes() for name, path in outputs.items()}
    assert {path.name for path in manifest_dir.iterdir()} == {
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "classes.txt",
    }


def test_keyboard_interrupt_during_publication_restores_all_existing_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _make_image_root(tmp_path / "images")
    manifest_dir = tmp_path / "manifests"
    config = _manifest_config(
        root,
        manifest_dir,
        train_cap=1,
        val_cap=1,
        test_cap=1,
    )
    outputs = create_manifests(config)
    original_bytes = {name: path.read_bytes() for name, path in outputs.items()}
    config["data"]["max_train_per_class"] = 4
    config["data"]["max_val_per_class"] = 0
    config["data"]["max_test_per_class"] = 0

    real_replace = os.replace
    publication_count = 0
    injected_interrupt = False

    def interrupt_second_publication(
        source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        destination: str | bytes | os.PathLike[str] | os.PathLike[bytes],
    ) -> None:
        nonlocal publication_count, injected_interrupt
        destination_path = Path(destination)
        if not injected_interrupt and destination_path.parent == manifest_dir:
            publication_count += 1
            if publication_count == 2:
                injected_interrupt = True
                raise KeyboardInterrupt("injected publication interrupt")
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", interrupt_second_publication)

    with pytest.raises(KeyboardInterrupt, match="injected publication interrupt"):
        create_manifests(config)

    assert injected_interrupt
    assert original_bytes == {name: path.read_bytes() for name, path in outputs.items()}
    assert {path.name for path in manifest_dir.iterdir()} == {
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "classes.txt",
    }


def test_incomplete_rollback_preserves_backup_in_a_reported_recovery_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _make_image_root(tmp_path / "images")
    manifest_dir = tmp_path / "manifests"
    config = _manifest_config(
        root,
        manifest_dir,
        train_cap=1,
        val_cap=1,
        test_cap=1,
    )
    outputs = create_manifests(config)
    original_bytes = {name: path.read_bytes() for name, path in outputs.items()}
    config["data"]["max_train_per_class"] = 4
    config["data"]["max_val_per_class"] = 0
    config["data"]["max_test_per_class"] = 0

    real_replace = os.replace
    publication_count = 0
    publication_failed = False
    restore_failed = False

    def fail_publication_and_one_restore(
        source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        destination: str | bytes | os.PathLike[str] | os.PathLike[bytes],
    ) -> None:
        nonlocal publication_count, publication_failed, restore_failed
        source_path = Path(source)
        destination_path = Path(destination)
        if not publication_failed and destination_path.parent == manifest_dir:
            publication_count += 1
            if publication_count == 2:
                publication_failed = True
                raise OSError("injected publication failure")
        if (
            publication_failed
            and source_path.parent.name == "backups"
            and destination_path == manifest_dir / "val.jsonl"
        ):
            restore_failed = True
            raise OSError("injected restore failure")
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_publication_and_one_restore)

    with pytest.raises(RuntimeError, match="recovery directory") as error_info:
        create_manifests(config)

    recovery_dirs = list(manifest_dir.glob(".manifest-recovery-*"))
    assert publication_failed
    assert restore_failed
    assert len(recovery_dirs) == 1
    recovery_dir = recovery_dirs[0]
    assert str(recovery_dir) in str(error_info.value)
    assert isinstance(error_info.value.__cause__, OSError)
    assert "injected publication failure" in str(error_info.value.__cause__)
    assert (recovery_dir / "backups" / "val.jsonl").read_bytes() == original_bytes["val"]
    assert not outputs["val"].exists()
    for name in ("train", "test", "classes"):
        assert outputs[name].read_bytes() == original_bytes[name]


def test_failed_staging_write_leaves_every_existing_manifest_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _make_image_root(tmp_path / "images")
    manifest_dir = tmp_path / "manifests"
    config = _manifest_config(
        root,
        manifest_dir,
        train_cap=1,
        val_cap=1,
        test_cap=1,
    )
    outputs = create_manifests(config)
    original_bytes = {name: path.read_bytes() for name, path in outputs.items()}
    config["data"]["max_train_per_class"] = 4
    config["data"]["max_val_per_class"] = 0
    config["data"]["max_test_per_class"] = 0

    real_open = Path.open
    write_count = 0

    def fail_second_write(
        path: Path,
        mode: str = "r",
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        nonlocal write_count
        if "w" in mode:
            write_count += 1
            if write_count == 2:
                raise OSError("injected staging failure")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_second_write)

    with pytest.raises(OSError, match="injected staging failure"):
        create_manifests(config)

    assert write_count == 2
    assert original_bytes == {name: path.read_bytes() for name, path in outputs.items()}
    assert {path.name for path in manifest_dir.iterdir()} == {
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "classes.txt",
    }


def test_duplicate_resolved_input_paths_are_rejected_before_writing(
    tmp_path: Path,
) -> None:
    root = tmp_path / "images"
    class_dir = root / "class"
    class_dir.mkdir(parents=True)
    image_path = class_dir / "image.png"
    _write_rgb_image(image_path, (1, 2, 3))
    (class_dir / "alias.jpg").symlink_to(image_path)
    manifest_dir = tmp_path / "manifests"

    with pytest.raises(ValueError, match="Duplicate or ambiguous"):
        create_manifests(
            _manifest_config(root, manifest_dir, num_classes=1)
        )

    assert not manifest_dir.exists()


def test_hard_linked_input_images_are_rejected_before_writing(
    tmp_path: Path,
) -> None:
    root = tmp_path / "images"
    class_dir = root / "class"
    class_dir.mkdir(parents=True)
    first_path = class_dir / "a.png"
    second_path = class_dir / "b.png"
    _write_rgb_image(first_path, (1, 2, 3))
    os.link(first_path, second_path)
    manifest_dir = tmp_path / "manifests"

    with pytest.raises(ValueError, match="[Ff]ile entity"):
        create_manifests(
            _manifest_config(
                root,
                manifest_dir,
                train_cap=1,
                val_cap=1,
                test_cap=0,
                num_classes=1,
            )
        )

    assert not manifest_dir.exists()


def test_class_seed_uses_an_unambiguous_separator() -> None:
    assert split_manifest_module._class_seed(1, "23") != split_manifest_module._class_seed(
        12,
        "3",
    )


def test_create_manifests_rejects_seed_above_uint64_maximum(
    tmp_path: Path,
) -> None:
    root = tmp_path / "images"
    class_dir = root / "class"
    class_dir.mkdir(parents=True)
    _write_rgb_image(class_dir / "image.png", (1, 2, 3))
    manifest_dir = tmp_path / "manifests"
    config = _manifest_config(
        root,
        manifest_dir,
        train_cap=1,
        val_cap=0,
        test_cap=0,
        seed=_MAX_SEED + 1,
        num_classes=1,
    )

    with pytest.raises(ValueError) as error:
        create_manifests(config)

    message = str(error.value)
    assert "data.seed" in message
    assert str(_MAX_SEED + 1) in message
    assert not manifest_dir.exists()


def test_cli_main_loads_base_config_applies_overrides_and_writes_manifests(
    tmp_path: Path,
) -> None:
    root = _make_image_root(tmp_path / "images")
    manifest_dir = tmp_path / "cli-manifests"
    base_config = Path(__file__).parents[1] / "configs" / "base.yaml"

    outputs = split_manifest_module.main(
        [
            "--config",
            str(base_config),
            f"data.root={root}",
            f"data.manifest_dir={manifest_dir}",
            "data.num_classes=3",
            "data.max_train_per_class=1",
            "data.max_val_per_class=1",
            "data.max_test_per_class=1",
            "data.seed=99",
        ]
    )

    assert set(outputs) == {"train", "val", "test", "classes"}
    assert {split: len(_read_records(outputs[split])) for split in ("train", "val", "test")} == {
        "train": 3,
        "val": 3,
        "test": 3,
    }


def test_transform_builders_have_exact_structure() -> None:
    train_transform = build_train_transform()
    eval_transform = build_eval_transform()
    transforms_by_split = build_transforms()

    assert isinstance(train_transform, tv_transforms.Compose)
    assert [type(step) for step in train_transform.transforms] == [
        tv_transforms.RandomResizedCrop,
        tv_transforms.RandomHorizontalFlip,
        tv_transforms.ToTensor,
    ]
    assert train_transform.transforms[0].size == (128, 128)
    assert train_transform.transforms[0].scale == (0.8, 1.0)
    assert train_transform.transforms[1].p == 0.5

    assert isinstance(eval_transform, tv_transforms.Compose)
    assert [type(step) for step in eval_transform.transforms] == [
        tv_transforms.Resize,
        tv_transforms.CenterCrop,
        tv_transforms.ToTensor,
    ]
    assert eval_transform.transforms[0].size == 144
    assert eval_transform.transforms[1].size == (128, 128)
    assert set(transforms_by_split) == {"train", "val", "test"}
    assert isinstance(transforms_by_split["train"].transforms[0], tv_transforms.RandomResizedCrop)
    assert isinstance(transforms_by_split["val"].transforms[0], tv_transforms.Resize)
    assert isinstance(transforms_by_split["test"].transforms[0], tv_transforms.Resize)
    assert transforms_by_split["val"] is not transforms_by_split["test"]


@pytest.mark.parametrize("builder", [build_train_transform, build_eval_transform])
def test_transforms_produce_bounded_chw_tensors(builder: Any) -> None:
    image = Image.new("RGB", (180, 160), (0, 128, 255))

    tensor = builder(image_size=128)(image)

    assert tensor.shape == (3, 128, 128)
    assert tensor.dtype.is_floating_point
    assert 0.0 <= float(tensor.min())
    assert float(tensor.max()) <= 1.0


def test_manifest_image_dataset_returns_exact_stable_sample_contract(
    tmp_path: Path,
) -> None:
    gray_path = tmp_path / "gray.png"
    rgba_path = tmp_path / "rgba.png"
    Image.new("L", (9, 7), 127).save(gray_path)
    Image.new("RGBA", (8, 6), (1, 2, 3, 4)).save(rgba_path)
    manifest_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {
                "path": str(gray_path),
                "class_name": "gray",
                "class_index": 0,
                "split": "train",
            },
            {
                "path": str(rgba_path),
                "class_name": "rgba",
                "class_index": 1,
                "split": "train",
            },
        ],
    )

    dataset = ManifestImageDataset(manifest_path)
    repeated_dataset = ManifestImageDataset(manifest_path)

    expected_samples = ((gray_path, (3, 7, 9)), (rgba_path, (3, 6, 8)))
    for index, (expected_path, expected_shape) in enumerate(expected_samples):
        sample = dataset[index]
        assert set(sample) == {"image", "label", "path", "id"}
        assert isinstance(sample["image"], torch.Tensor)
        assert sample["image"].shape == expected_shape
        assert type(sample["label"]) is int
        assert sample["label"] == index
        assert sample["path"] == str(expected_path.resolve())
        assert isinstance(sample["id"], str)
        assert sample["id"]
        assert sample["id"] == dataset[index]["id"]
        assert sample["id"] == repeated_dataset[index]["id"]


def test_manifest_image_dataset_wraps_only_image_decode_failures(
    tmp_path: Path,
) -> None:
    broken_path = tmp_path / "broken.png"
    broken_path.write_bytes(b"this is not an image")
    manifest_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {
                "path": str(broken_path),
                "class_name": "broken",
                "class_index": 0,
                "split": "train",
            }
        ],
    )

    dataset = ManifestImageDataset(manifest_path)

    with pytest.raises(RuntimeError, match=re.escape(str(broken_path.resolve()))) as error:
        dataset[0]

    assert error.value.__cause__ is not None


def test_manifest_image_dataset_does_not_wrap_transform_errors(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "image.png"
    _write_rgb_image(image_path, (1, 2, 3))
    manifest_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {
                "path": str(image_path),
                "class_name": "class",
                "class_index": 0,
                "split": "train",
            }
        ],
    )
    expected_error = LookupError("transform failed")

    def fail_transform(_image: Image.Image) -> torch.Tensor:
        raise expected_error

    dataset = ManifestImageDataset(manifest_path, transform=fail_transform)

    with pytest.raises(LookupError) as error:
        dataset[0]

    assert error.value is expected_error


def test_manifest_image_dataset_rejects_non_tensor_transform_output(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "image.png"
    _write_rgb_image(image_path, (1, 2, 3))
    manifest_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {
                "path": str(image_path),
                "class_name": "class",
                "class_index": 0,
                "split": "train",
            }
        ],
    )

    dataset = ManifestImageDataset(manifest_path, transform=lambda _image: "bad")

    with pytest.raises(TypeError, match="Tensor"):
        dataset[0]


def test_manifest_image_dataset_missing_manifest_explains_generation_command(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError) as error:
        ManifestImageDataset(missing_path)

    message = str(error.value)
    assert str(missing_path.resolve()) in message
    assert "python -m datasets.split_manifest --config configs/base.yaml" in message


def test_manifest_image_dataset_reports_manifest_and_line_for_bad_json(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "bad.jsonl"
    manifest_path.write_text("\n{not-json}\n", encoding="utf-8")

    with pytest.raises(ValueError) as error:
        ManifestImageDataset(manifest_path)

    message = str(error.value)
    assert str(manifest_path.resolve()) in message
    assert "line 2" in message
    assert "JSON" in message


@pytest.mark.parametrize(
    ("record", "expected_fragment"),
    [
        ({"class_name": "x", "class_index": 0, "split": "train"}, "path"),
        (
            {"path": 123, "class_name": "x", "class_index": 0, "split": "train"},
            "path",
        ),
        (
            {"path": "/tmp/a", "class_index": 0, "split": "train"},
            "class_name",
        ),
        (
            {
                "path": "/tmp/a",
                "class_name": 3,
                "class_index": 0,
                "split": "train",
            },
            "class_name",
        ),
        (
            {
                "path": "/tmp/a",
                "class_name": "x",
                "class_index": True,
                "split": "train",
            },
            "class_index",
        ),
        (
            {
                "path": "/tmp/a",
                "class_name": "x",
                "class_index": -1,
                "split": "train",
            },
            "class_index",
        ),
        (
            {
                "path": "/tmp/a",
                "class_name": "x",
                "class_index": 0,
                "split": "other",
            },
            "split",
        ),
    ],
)
def test_manifest_image_dataset_reports_invalid_record_schema(
    tmp_path: Path,
    record: dict[str, object],
    expected_fragment: str,
) -> None:
    manifest_path = _write_jsonl(tmp_path / "bad-record.jsonl", [record])

    with pytest.raises((TypeError, ValueError)) as error:
        ManifestImageDataset(manifest_path)

    message = str(error.value)
    assert str(manifest_path.resolve()) in message
    assert "line 1" in message
    assert expected_fragment in message


def test_manifest_image_dataset_accepts_an_empty_manifest(tmp_path: Path) -> None:
    manifest_path = tmp_path / "val.jsonl"
    manifest_path.write_text("", encoding="utf-8")

    assert len(ManifestImageDataset(manifest_path)) == 0


def test_manifest_image_dataset_rejects_duplicate_normalized_paths(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "image.png"
    _write_rgb_image(image_path, (1, 2, 3))
    duplicate_path = image_path.parent / "." / image_path.name
    manifest_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {
                "path": str(image_path),
                "class_name": "x",
                "class_index": 0,
                "split": "train",
            },
            {
                "path": str(duplicate_path),
                "class_name": "x",
                "class_index": 0,
                "split": "train",
            },
        ],
    )

    with pytest.raises(ValueError, match="duplicate"):
        ManifestImageDataset(manifest_path)


def test_build_dataloaders_builds_fixed_split_loaders(tmp_path: Path) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)

    loaders = build_dataloaders(config)

    assert set(loaders) == {"train", "val", "test"}
    assert isinstance(loaders["train"].sampler, RandomSampler)
    assert isinstance(loaders["val"].sampler, SequentialSampler)
    assert isinstance(loaders["test"].sampler, SequentialSampler)
    assert all(loader.pin_memory == torch.cuda.is_available() for loader in loaders.values())
    for loader in loaders.values():
        batch = next(iter(loader))
        assert batch["image"].shape == (2, 3, 128, 128)
        assert 0.0 <= float(batch["image"].min())
        assert float(batch["image"].max()) <= 1.0
        assert sorted(batch["label"].tolist()) == [0, 1]
        assert loader.drop_last is False
        assert loader.persistent_workers is False


def test_build_dataloaders_repeats_zero_worker_train_paths_and_augmentations(
    tmp_path: Path,
) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)

    first_loaders = build_dataloaders(config)
    second_loaders = build_dataloaders(config)

    first_batch = next(iter(first_loaders["train"]))
    second_batch = next(iter(second_loaders["train"]))

    assert first_batch["path"] == second_batch["path"]
    assert torch.equal(first_batch["image"], second_batch["image"])


def test_build_dataloaders_preserves_python_and_torch_rng_state(
    tmp_path: Path,
) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)
    random.seed(8102)
    torch.manual_seed(9157)
    python_state = random.getstate()
    torch_state = torch.random.get_rng_state().clone()

    build_dataloaders(config)

    assert random.getstate() == python_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)


def test_zero_worker_iteration_restores_python_and_torch_rng_state(
    tmp_path: Path,
) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)
    loaders = build_dataloaders(config)
    random.seed(2027)
    torch.manual_seed(2028)
    python_state = random.getstate()
    torch_state = torch.random.get_rng_state().clone()

    list(loaders["train"])

    assert random.getstate() == python_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)


def test_zero_worker_iterator_restores_caller_rng_after_each_batch(
    tmp_path: Path,
) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)
    config["data"]["batch_size"] = 1
    loader = build_dataloaders(config)["train"]
    iterator = iter(loader)
    random.seed(4041)
    torch.manual_seed(4042)
    python_state = random.getstate()
    torch_state = torch.random.get_rng_state().clone()

    try:
        next(iterator)

        assert random.getstate() == python_state
        assert torch.equal(torch.random.get_rng_state(), torch_state)
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


def test_zero_worker_batches_ignore_external_rng_use_between_batches(
    tmp_path: Path,
) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)
    config["data"]["batch_size"] = 1
    noisy_loader = build_dataloaders(config)["train"]
    reference_loader = build_dataloaders(config)["train"]

    noisy_iterator = iter(noisy_loader)
    noisy_first = next(noisy_iterator)
    random.random()
    torch.rand(100)
    noisy_second = next(noisy_iterator)
    with pytest.raises(StopIteration):
        next(noisy_iterator)

    reference_iterator = iter(reference_loader)
    reference_first = next(reference_iterator)
    reference_second = next(reference_iterator)
    with pytest.raises(StopIteration):
        next(reference_iterator)

    assert noisy_first["path"] == reference_first["path"]
    assert torch.equal(noisy_first["image"], reference_first["image"])
    assert noisy_second["path"] == reference_second["path"]
    assert torch.equal(noisy_second["image"], reference_second["image"])


@pytest.mark.skipif(os.name == "nt", reason="multi-worker check targets Linux")
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded.*:DeprecationWarning"
)
def test_build_dataloaders_repeats_multi_worker_paths_and_augmentations(
    tmp_path: Path,
) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)
    config["data"]["num_workers"] = 2

    first_loaders = build_dataloaders(config)
    second_loaders = build_dataloaders(config)
    first_batch = next(iter(first_loaders["train"]))
    second_batch = next(iter(second_loaders["train"]))

    assert first_batch["path"] == second_batch["path"]
    assert torch.equal(first_batch["image"], second_batch["image"])


def test_zero_worker_epoch_augmentations_change_in_reproducible_sequence(
    tmp_path: Path,
) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)
    first_loader = build_dataloaders(config)["train"]
    second_loader = build_dataloaders(config)["train"]

    first_epochs = [next(iter(first_loader)) for _ in range(2)]
    second_epochs = [next(iter(second_loader)) for _ in range(2)]

    for first_batch, second_batch in zip(first_epochs, second_epochs, strict=True):
        assert first_batch["path"] == second_batch["path"]
        assert torch.equal(first_batch["image"], second_batch["image"])

    first_images_by_path = {
        path: image
        for path, image in zip(
            first_epochs[0]["path"],
            first_epochs[0]["image"],
            strict=True,
        )
    }
    second_images_by_path = {
        path: image
        for path, image in zip(
            first_epochs[1]["path"],
            first_epochs[1]["image"],
            strict=True,
        )
    }
    assert first_images_by_path.keys() == second_images_by_path.keys()
    assert any(
        not torch.equal(first_images_by_path[path], second_images_by_path[path])
        for path in first_images_by_path
    )


def test_build_dataloaders_rejects_cross_split_path_overlap(tmp_path: Path) -> None:
    manifest_dir, config = _make_loader_manifests(tmp_path)
    train_record = _read_records(manifest_dir / "train.jsonl")[0]
    train_record["split"] = "val"
    val_records = _read_records(manifest_dir / "val.jsonl")
    _write_jsonl(manifest_dir / "val.jsonl", [train_record, *val_records])

    with pytest.raises(ValueError) as error:
        build_dataloaders(config)

    message = str(error.value)
    assert "train" in message
    assert "val" in message
    assert str(train_record["path"]) in message


def test_build_dataloaders_rejects_cross_split_hard_link_overlap(
    tmp_path: Path,
) -> None:
    manifest_dir = tmp_path / "manifests"
    train_path = tmp_path / "train.png"
    val_path = tmp_path / "val.png"
    _write_rgb_image(train_path, (1, 2, 3))
    os.link(train_path, val_path)
    _write_jsonl(
        manifest_dir / "train.jsonl",
        [
            {
                "path": str(train_path),
                "class_name": "class",
                "class_index": 0,
                "split": "train",
            }
        ],
    )
    _write_jsonl(
        manifest_dir / "val.jsonl",
        [
            {
                "path": str(val_path),
                "class_name": "class",
                "class_index": 0,
                "split": "val",
            }
        ],
    )
    _write_jsonl(manifest_dir / "test.jsonl", [])

    with pytest.raises(ValueError) as error:
        build_dataloaders(_loader_config(manifest_dir))

    message = str(error.value)
    assert "train" in message
    assert "val" in message
    assert str(train_path.resolve()) in message
    assert str(val_path.resolve()) in message


def test_build_dataloaders_rejects_seed_above_uint64_maximum(
    tmp_path: Path,
) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)
    config["train"]["seed"] = _MAX_SEED + 1

    with pytest.raises(ValueError) as error:
        build_dataloaders(config)

    message = str(error.value)
    assert "train.seed" in message
    assert str(_MAX_SEED + 1) in message


def test_build_dataloaders_wraps_maximum_seed_for_splits_and_epochs(
    tmp_path: Path,
) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)
    config["train"]["seed"] = _MAX_SEED

    loaders = build_dataloaders(config)

    generators = [loaders[split].generator for split in ("train", "val", "test")]
    assert all(generator is not None for generator in generators)
    assert [
        generator.initial_seed()
        for generator in generators
        if generator is not None
    ] == [_MAX_SEED, 0, 1]
    next(iter(loaders["train"]))
    next(iter(loaders["train"]))


def test_build_dataloaders_checks_all_missing_manifests_at_once(
    tmp_path: Path,
) -> None:
    manifest_dir = tmp_path / "missing-manifests"

    with pytest.raises(FileNotFoundError) as error:
        build_dataloaders(_loader_config(manifest_dir))

    message = str(error.value)
    for split in ("train", "val", "test"):
        assert str((manifest_dir / f"{split}.jsonl").resolve()) in message
    assert "python -m datasets.split_manifest --config configs/base.yaml" in message


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("batch_size", True),
        ("batch_size", 0),
        ("num_workers", False),
        ("num_workers", -1),
    ],
)
def test_build_dataloaders_validates_integer_loader_settings(
    tmp_path: Path,
    key: str,
    bad_value: object,
) -> None:
    _manifest_dir, config = _make_loader_manifests(tmp_path)
    config["data"][key] = bad_value

    with pytest.raises((TypeError, ValueError), match=key):
        build_dataloaders(config)
