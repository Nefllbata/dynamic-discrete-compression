"""Tests for the versioned checkpoint provenance contract."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from utils.checkpoint_contract import (
    CHECKPOINT_CONTRACT_VERSION,
    REQUIRED_CONTRACT_FIELDS,
    build_checkpoint_contract,
    checkpoint_stage_filename,
    validate_checkpoint_contract,
)
from utils.checkpoint import load_checkpoint, save_checkpoint


def _config(manifest_dir: Path) -> dict[str, object]:
    return {
        "experiment": {"name": "contract_test"},
        "data": {"manifest_dir": str(manifest_dir)},
        "train": {"seed": 42},
        "inference": {"profile": "canonical"},
        "model": {"name": "adaptive_cfrvq"},
        "quantizer": {
            "fine": {
                "initialization": {"mode": "kmeans"},
                "recycling": {"enabled": False},
            }
        },
    }


def _state() -> dict[str, torch.Tensor]:
    return {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}


def test_new_contract_contains_every_required_field(tmp_path: Path) -> None:
    """A new checkpoint records all immutable experiment provenance fields."""
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    (manifest_dir / "train.jsonl").write_text('{"id":"train"}\n', encoding="utf-8")
    (manifest_dir / "val.jsonl").write_text('{"id":"val"}\n', encoding="utf-8")

    contract = build_checkpoint_contract(
        config=_config(manifest_dir),
        model_state=_state(),
        epoch=3,
        global_step=17,
        phase="full",
        metadata={
            "coarse_checkpoint_sha256": "a" * 64,
            "codebook_lifecycle": {"fine_initialization_hash": "b" * 64},
        },
    )

    assert contract["schema_version"] == CHECKPOINT_CONTRACT_VERSION
    assert set(REQUIRED_CONTRACT_FIELDS).issubset(contract)
    assert contract["phase"] == "full"
    assert contract["fine_initialization_mode"] == "kmeans"
    assert contract["fine_recycling_enabled"] is False
    assert contract["train_manifest_sha256"] is not None
    assert contract["val_manifest_sha256"] is not None
    validate_checkpoint_contract({"metadata": {"checkpoint_contract": contract}}, require_current_schema=True)


def test_formal_contract_rejects_config_hash_mismatch(tmp_path: Path) -> None:
    """Official paths cannot pair a checkpoint with another resolved config."""
    config = _config(tmp_path)
    contract = build_checkpoint_contract(
        config=config,
        model_state=_state(),
        epoch=0,
        global_step=0,
        phase="full",
        metadata={},
    )
    changed = _config(tmp_path)
    changed["train"] = {"seed": 43}
    with pytest.raises(ValueError, match="config_sha256"):
        validate_checkpoint_contract(
            {"metadata": {"checkpoint_contract": contract}},
            expected_config=changed,
            require_current_schema=True,
        )


def test_legacy_checkpoint_is_readable_but_not_formal() -> None:
    """Additive provenance never breaks legacy loads, but official runs require it."""
    legacy = {"metadata": {}}
    assert validate_checkpoint_contract(legacy, require_current_schema=False) is None
    with pytest.raises(ValueError, match="legacy"):
        validate_checkpoint_contract(legacy, require_current_schema=True)


@pytest.mark.parametrize(
    ("model_name", "phase", "expected"),
    [
        ("fixed_vq", None, "fixed_best.pt"),
        ("adaptive_cfrvq", "full", "shared_full_best.pt"),
        ("adaptive_cfrvq", "static", "static_best.pt"),
        ("adaptive_cfrvq", "dynamic", "dynamic_best_budget.pt"),
    ],
)
def test_stage_checkpoint_names_are_frozen(
    model_name: str,
    phase: str | None,
    expected: str,
) -> None:
    """External pipeline names do not depend on legacy best.pt aliases."""
    assert checkpoint_stage_filename(model_name, phase) == expected


def test_fixed_evaluation_hash_accepts_scalar_lifecycle_buffers() -> None:
    """Fixed evaluation provenance handles EMA scalar lifecycle buffers."""
    from evaluate import _checkpoint_model_hash
    from models.vqvae import FixedVQVAE

    model = FixedVQVAE(codebook_size=8, embedding_dim=128)
    first = _checkpoint_model_hash(model)
    second = _checkpoint_model_hash(model)
    assert first == second
    assert len(first) == 64


def test_save_checkpoint_attaches_contract(tmp_path: Path) -> None:
    """The existing atomic writer adds the contract without changing its API."""
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    (manifest_dir / "train.jsonl").write_text("{}\n", encoding="utf-8")
    (manifest_dir / "val.jsonl").write_text("{}\n", encoding="utf-8")
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _epoch: 1.0)

    class _Scaler:
        def state_dict(self) -> dict[str, object]:
            return {}

    save_checkpoint(
        tmp_path / "checkpoint.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=_Scaler(),
        epoch=0,
        global_step=0,
        config=_config(manifest_dir),
        best_metric=1.0,
    )
    checkpoint = load_checkpoint(tmp_path / "checkpoint.pt")
    contract = validate_checkpoint_contract(
        checkpoint,
        expected_config=_config(manifest_dir),
        require_current_schema=True,
    )
    assert contract is not None
