"""Unified read-only evaluation, calibration, and comparison contracts."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from PIL import Image
import pytest
import torch

from datasets.split_manifest import create_manifests
from datasets.image_folder import build_dataloaders
from compression.format import save_packet
from evaluate import (
    calibrate_gate_threshold,
    compare_evaluation_runs,
    evaluate_checkpoint,
)
from train import build_model
from utils.checkpoint import save_checkpoint
from utils.config import load_config


@dataclass
class _ProbabilityOnlyModel:
    """Minimal eval-only model exposing artificial gate probabilities."""

    probabilities: torch.Tensor
    training: bool = True

    def eval(self) -> _ProbabilityOnlyModel:
        self.training = False
        return self

    def train(self, mode: bool = True) -> _ProbabilityOnlyModel:
        self.training = mode
        return self

    def __call__(self, images: torch.Tensor, **_kwargs: object) -> Any:
        repeated = self.probabilities.expand(images.shape[0], -1, -1, -1)
        return type("Output", (), {"gate_probs": repeated})()


def _adaptive_config(tmp_path: Path, *, mode: str = "dynamic") -> dict[str, Any]:
    """Build a small local adaptive config and manifest tree for CPU evaluation."""
    image_root = tmp_path / "images"
    for class_name in ("alpha", "beta"):
        class_dir = image_root / class_name
        class_dir.mkdir(parents=True)
        for index in range(3):
            Image.new("RGB", (24, 25), (index * 30, 40, 80)).save(class_dir / f"{index}.png")
    config = load_config("configs/dynamic_cfrvq_r050.yaml")
    config["project"]["output_dir"] = str(tmp_path / "outputs")
    config["data"].update(
        {
            "root": str(image_root),
            "manifest_dir": str(tmp_path / "manifests"),
            "num_classes": 2,
            "max_train_per_class": 1,
            "max_val_per_class": 1,
            "max_test_per_class": 1,
            "batch_size": 2,
            "num_workers": 0,
        }
    )
    config["model"]["gate"]["mode"] = mode
    if mode == "static":
        config["model"]["gate"]["static_rate"] = 0.5
    create_manifests(config)
    return config


def _checkpoint(tmp_path: Path, config: dict[str, Any]) -> Path:
    """Save a valid untrained adaptive checkpoint for inference-only tests."""
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return save_checkpoint(
        tmp_path / "model.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        epoch=0,
        global_step=0,
        config=config,
        best_metric=1.0,
    )


def test_threshold_calibration_uses_artificial_validation_probabilities() -> None:
    """A threshold grid selects the closest hard rate without optimization."""
    model = _ProbabilityOnlyModel(torch.tensor([[[[0.1, 0.2, 0.8, 0.9]]]]))
    loader = [{"image": torch.zeros(1, 3, 128, 128)}]

    result = calibrate_gate_threshold(
        model,  # type: ignore[arg-type]
        loader,  # type: ignore[arg-type]
        target_rate=0.5,
        candidate_thresholds=[0.25, 0.50, 0.75],
    )

    assert result.threshold == pytest.approx(0.25)
    assert result.hard_rate == pytest.approx(0.5)
    assert result.average_tokens == pytest.approx(64 + 4 * 0.5 * 64)


def test_default_calibration_resolves_sub_percent_probability_separation() -> None:
    """Default calibration must not quantize a narrow valid gate distribution to 0.01."""
    model = _ProbabilityOnlyModel(
        torch.tensor([[[[0.50010, 0.50020, 0.50030, 0.50040]]]])
    )
    loader = [{"image": torch.zeros(1, 3, 128, 128)}]

    result = calibrate_gate_threshold(
        model,  # type: ignore[arg-type]
        loader,  # type: ignore[arg-type]
        target_rate=0.5,
    )

    assert 0.50020 < result.threshold < 0.50030
    assert result.hard_rate == pytest.approx(0.5)


def test_dynamic_test_split_rejects_uncalibrated_threshold(tmp_path: Path) -> None:
    """Test evaluation cannot silently use an uncalibrated config threshold."""
    config = _adaptive_config(tmp_path)
    checkpoint = _checkpoint(tmp_path, config)

    with pytest.raises(ValueError, match="calibrated threshold"):
        evaluate_checkpoint(
            config,
            checkpoint,
            split="test",
            output_dir=tmp_path / "test-evaluation",
            device=torch.device("cpu"),
        )


def test_static_evaluation_writes_extended_uniform_token_rows(tmp_path: Path) -> None:
    """Static 192 evaluation has no per-image mask side information."""
    config = _adaptive_config(tmp_path, mode="static")
    checkpoint = _checkpoint(tmp_path, config)

    result = evaluate_checkpoint(
        config,
        checkpoint,
        split="val",
        output_dir=tmp_path / "static-evaluation",
        device=torch.device("cpu"),
    )

    with result.per_image_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert {row["gate_mode"] for row in rows} == {"static"}
    assert {row["token_count"] for row in rows} == {"192"}
    assert {row["mask_bits"] for row in rows} == {"0"}
    aggregate = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert aggregate["manifest_hash"]
    assert aggregate["checkpoint_model_hash"]


def test_validation_calibration_writes_only_validation_threshold_artifact(tmp_path: Path) -> None:
    """Calibration creates a provenance-bearing val artifact without test access."""
    config = _adaptive_config(tmp_path)
    checkpoint = _checkpoint(tmp_path, config)

    result = evaluate_checkpoint(
        config,
        checkpoint,
        split="val",
        output_dir=tmp_path / "calibrated-val",
        calibrate_threshold=True,
        candidate_thresholds=[0.25, 0.5, 0.75],
        device=torch.device("cpu"),
    )

    assert result.threshold_calibration_path is not None
    payload = json.loads(result.threshold_calibration_path.read_text(encoding="utf-8"))
    assert payload["split"] == "val"
    assert 0.0 <= payload["threshold"] <= 1.0
    assert "actual_average_hard_rate" in payload


def test_test_split_reads_validation_calibration_without_recalibrating(tmp_path: Path) -> None:
    """A validation threshold file permits test inference without threshold search."""
    config = _adaptive_config(tmp_path)
    checkpoint = _checkpoint(tmp_path, config)
    validation = evaluate_checkpoint(
        config,
        checkpoint,
        split="val",
        output_dir=tmp_path / "val-calibration",
        calibrate_threshold=True,
        candidate_thresholds=[0.25, 0.5, 0.75],
        device=torch.device("cpu"),
    )

    test = evaluate_checkpoint(
        config,
        checkpoint,
        split="test",
        output_dir=tmp_path / "test-with-val-threshold",
        threshold_file=validation.threshold_calibration_path,
        device=torch.device("cpu"),
    )

    assert test.metrics["gate_mode"] == "dynamic"
    assert test.metrics["threshold"] is not None


def test_saved_token_evaluation_uses_manifest_ids_and_dynamic_mask_cost(tmp_path: Path) -> None:
    """Saved packets are decoded independently and retain 64 dynamic mask bits."""
    from utils.checkpoint import load_checkpoint

    config = _adaptive_config(tmp_path)
    checkpoint = _checkpoint(tmp_path, config)
    model = build_model(config).cpu().eval()
    model.load_state_dict(load_checkpoint(checkpoint)["model"], strict=True)
    loader = build_dataloaders(config)["val"]
    token_dir = tmp_path / "tokens"
    token_dir.mkdir()
    with torch.no_grad():
        for batch in loader:
            packets = model.encode_to_tokens(batch["image"], threshold=0.5)  # type: ignore[union-attr]
            for sample_id, packet in zip(batch["id"], packets, strict=True):
                save_packet(token_dir / f"{sample_id}.npz", packet)

    result = evaluate_checkpoint(
        config,
        checkpoint,
        split="val",
        output_dir=tmp_path / "decoded-evaluation",
        tokens_path=token_dir,
        device=torch.device("cpu"),
    )

    with result.per_image_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["gate_mode"] for row in rows} == {"decode_from_saved_tokens"}
    assert {row["mask_bits"] for row in rows} == {"64"}
    assert all(row["serialized_bytes"] for row in rows)


def _write_result_directory(path: Path, rows: list[dict[str, str]]) -> Path:
    """Create a minimal valid comparison input directory."""
    path.mkdir()
    fields = list(rows[0])
    with (path / "per_image.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (path / "metrics.json").write_text(
        json.dumps({"model_name": "adaptive_cfrvq", "architecture_id": "adaptive_cfrvq"}),
        encoding="utf-8",
    )
    return path


def test_comparison_rejects_nonmatching_per_image_ids(tmp_path: Path) -> None:
    """Paired quality comparisons require exactly the same sample set."""
    common = {
        "path": "/tmp/image.png",
        "split": "test",
        "model_name": "adaptive_cfrvq",
        "gate_mode": "static",
        "threshold": "",
        "mse": "0.1",
        "psnr": "10.0",
        "ssim": "0.5",
        "token_count": "192",
        "token_bits": "1728",
        "mask_bits": "0",
        "core_bits": "1728",
        "core_bpp": "0.1",
    }
    first = _write_result_directory(tmp_path / "first", [{"id": "a", **common}])
    second = _write_result_directory(tmp_path / "second", [{"id": "b", **common}])

    with pytest.raises(ValueError, match="sample id"):
        compare_evaluation_runs([first, second], output_dir=tmp_path / "comparison")


def test_comparison_labels_payload_and_total_bit_matched_views(tmp_path: Path) -> None:
    """Comparison labels static-192/dynamic-192 and static-200/dynamic total bits."""
    base = {
        "id": "a",
        "path": "/tmp/image.png",
        "split": "test",
        "model_name": "adaptive_cfrvq",
        "threshold": "0.5",
        "mse": "0.1",
        "psnr": "10.0",
        "ssim": "0.5",
        "core_bpp": "0.1",
    }
    static192 = _write_result_directory(
        tmp_path / "static192",
        [{**base, "gate_mode": "static", "token_count": "192", "mask_bits": "0", "core_bits": "1728"}],
    )
    dynamic192 = _write_result_directory(
        tmp_path / "dynamic192",
        [{**base, "gate_mode": "dynamic", "token_count": "192", "mask_bits": "64", "core_bits": "1792"}],
    )
    static200 = _write_result_directory(
        tmp_path / "static200",
        [{**base, "gate_mode": "static", "token_count": "200", "mask_bits": "0", "core_bits": "1800"}],
    )

    payload_path = compare_evaluation_runs([static192, dynamic192], output_dir=tmp_path / "payload")
    total_path = compare_evaluation_runs([static200, dynamic192], output_dir=tmp_path / "total")
    with payload_path.open("r", encoding="utf-8", newline="") as handle:
        payload_rows = list(csv.DictReader(handle))
    with total_path.open("r", encoding="utf-8", newline="") as handle:
        total_rows = list(csv.DictReader(handle))
    assert payload_rows[1]["comparison_kind"] == "payload_token_matched"
    assert total_rows[1]["comparison_kind"] == "total_bit_matched"
