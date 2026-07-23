"""Non-saturating gate initialization and shared-checkpoint branch contracts."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from models.adaptive_cfrvq import AdaptiveCFRVQ
from models.gating import GroupGate
from train import build_model
from training.trainer import FixedVQTrainer
from utils.checkpoint import load_checkpoint, restore_training_state, save_checkpoint
from utils.config import load_config


def _dynamic_config(tmp_path: Path) -> dict[str, object]:
    """Load the production r050 branch with an isolated output path."""
    config: dict[str, object] = load_config("configs/dynamic_cfrvq_r050.yaml")
    project = config["project"]
    assert isinstance(project, dict)
    project["output_dir"] = str(tmp_path / "dynamic")
    return config


def _save_source_checkpoint(
    path: Path,
    config: dict[str, object],
) -> tuple[AdaptiveCFRVQ, FixedVQTrainer]:
    """Persist a deliberately recognizable shared adaptive source checkpoint."""
    torch.manual_seed(123)
    source = build_model(config)
    assert isinstance(source, AdaptiveCFRVQ)
    source_trainer = FixedVQTrainer(config, source, device="cpu")
    with torch.no_grad():
        source.encoder.stem.weight.fill_(0.125)
        source.gate.output.weight.fill_(0.25)
        source.gate.output.bias.fill_(1.5)
    save_checkpoint(
        path,
        model=source,
        optimizer=source_trainer.optimizer,
        scheduler=source_trainer.scheduler,
        scaler=source_trainer.scaler,
        epoch=0,
        global_step=0,
        config=config,
        best_metric=1.0,
    )
    return source, source_trainer


def test_group_gate_requires_an_open_interval_initial_rate() -> None:
    """Infinite-logit endpoints must be rejected instead of silently clamped."""
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        GroupGate(initial_rate=0.0)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        GroupGate(initial_rate=1.0)


def test_production_dynamic_gate_starts_finite_and_near_one_half() -> None:
    """The real r050 YAML must not instantiate an almost-always-open gate."""
    torch.manual_seed(7)
    config = load_config("configs/dynamic_cfrvq_r050.yaml")
    assert config["model"]["gate"]["initial_rate"] == pytest.approx(0.5)
    assert config["train"]["reinitialize_gate_on_init"] is True
    model = build_model(config)
    assert isinstance(model, AdaptiveCFRVQ)
    model.eval()

    with torch.no_grad():
        output = model(torch.rand(2, 3, 128, 128), gate_mode="dynamic")

    assert torch.isfinite(output.gate_probs).all()
    mean_probability = float(output.gate_probs.mean().item())
    assert 0.4 <= mean_probability <= 0.6
    assert float(output.gate_probs.max().item()) < 0.9


def test_dynamic_gate_initialization_exposes_nontrivial_output_variation() -> None:
    """A fresh dynamic branch starts around 0.5 without a nearly constant output head."""
    torch.manual_seed(17)
    config = load_config("configs/dynamic_cfrvq_r050.yaml")
    gate_config = config["model"]["gate"]
    assert gate_config["output_weight_std"] == pytest.approx(0.02)
    model = build_model(config)
    assert isinstance(model, AdaptiveCFRVQ)

    assert float(model.gate.output.weight.detach().std().item()) > 0.01


def test_dynamic_weights_only_initialization_resets_only_the_gate(tmp_path: Path) -> None:
    """Dynamic branches keep shared VQ/reconstruction weights but reset their gate."""
    config = _dynamic_config(tmp_path)
    source, _source_trainer = _save_source_checkpoint(tmp_path / "shared.pt", config)
    torch.manual_seed(999)
    target = build_model(config)
    assert isinstance(target, AdaptiveCFRVQ)
    target_trainer = FixedVQTrainer(config, target, device="cpu")

    target_trainer._initialize_model_from_checkpoint(tmp_path / "shared.pt")

    torch.testing.assert_close(target.encoder.stem.weight, source.encoder.stem.weight)
    torch.testing.assert_close(
        target.coarse_quantizer.embedding.weight,
        source.coarse_quantizer.embedding.weight,
    )
    assert not torch.equal(target.gate.output.weight, source.gate.output.weight)
    assert not torch.equal(target.gate.output.bias, source.gate.output.bias)
    assert target_trainer._gate_reinitialized_on_init is True


def test_resume_restores_gate_exactly_without_reinitialization(tmp_path: Path) -> None:
    """Resume state loading preserves a branch gate byte-for-byte."""
    config = _dynamic_config(tmp_path)
    source, _source_trainer = _save_source_checkpoint(tmp_path / "last.pt", config)
    resumed = build_model(config)
    assert isinstance(resumed, AdaptiveCFRVQ)
    resumed_trainer = FixedVQTrainer(config, resumed, device="cpu")
    checkpoint = load_checkpoint(tmp_path / "last.pt")

    restore_training_state(
        checkpoint,
        model=resumed,
        optimizer=resumed_trainer.optimizer,
        scheduler=resumed_trainer.scheduler,
        scaler=resumed_trainer.scaler,
        current_config=config,
    )

    for name, value in source.gate.state_dict().items():
        torch.testing.assert_close(resumed.gate.state_dict()[name], value)


def test_static_weights_only_initialization_keeps_its_gate(tmp_path: Path) -> None:
    """Static branches never reset a loaded gate or another effective path."""
    config: dict[str, object] = load_config("configs/static_cfrvq_192.yaml")
    project = config["project"]
    assert isinstance(project, dict)
    project["output_dir"] = str(tmp_path / "static")
    source, _source_trainer = _save_source_checkpoint(tmp_path / "shared.pt", config)
    target = build_model(config)
    assert isinstance(target, AdaptiveCFRVQ)
    target_trainer = FixedVQTrainer(config, target, device="cpu")

    target_trainer._initialize_model_from_checkpoint(tmp_path / "shared.pt")

    for name, value in source.gate.state_dict().items():
        torch.testing.assert_close(target.gate.state_dict()[name], value)
    assert target_trainer._gate_reinitialized_on_init is False
