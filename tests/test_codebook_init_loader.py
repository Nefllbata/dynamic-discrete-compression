"""Tests for the deterministic train-only codebook initialization loader."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
import torch

from datasets.codebook_init_loader import build_codebook_init_loader


def _manifest(tmp_path: Path, split: str = "train") -> Path:
    rows = []
    for index in range(3):
        path = tmp_path / f"image_{index}.png"
        Image.new("RGB", (24 + index, 20 + index), color=(index, 10, 20)).save(path)
        rows.append({"path": str(path), "class_name": "c", "class_index": 0, "split": split})
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return manifest


def _config() -> dict[str, object]:
    return {
        "data": {"image_size": 128, "batch_size": 2, "seed": 42},
        "quantizer": {"fine": {"initialization": {"max_images": 2, "seed": 17}}},
    }


def test_init_loader_is_train_only_deterministic_and_not_augmented(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    first = build_codebook_init_loader(_config(), manifest)
    second = build_codebook_init_loader(_config(), manifest)
    assert first.codebook_init_sample_ids == second.codebook_init_sample_ids
    assert len(first.codebook_init_sample_ids) == 2
    assert first.codebook_init_manifest_hash == hashlib.sha256(manifest.read_bytes()).hexdigest()
    batch = next(iter(first))
    assert batch["image"].shape[-2:] == (128, 128)
    assert torch.all((batch["image"] >= 0.0) & (batch["image"] <= 1.0))
    assert "Random" not in repr(first.dataset.transform)


def test_init_loader_rejects_nontrain_records(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only train"):
        build_codebook_init_loader(_config(), _manifest(tmp_path, split="val"))
