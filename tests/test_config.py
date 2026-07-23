"""Tests for the plain-PyYAML configuration boundary."""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import random
from typing import Any

import pytest
import yaml

from models.adaptive_cfrvq import AdaptiveCFRVQ
from train import _parse_args, build_model
from training.phase_schedule import PhaseSchedule
from utils.config import load_config


_MAX_SEED = 2**64 - 1


BASE_CONFIG: dict[str, Any] = {
    "experiment": {
        "name": "base_data",
        "description": "Local ImageFolder and manifest defaults; not a trainable model run.",
        "comparison_group": "infrastructure",
    },
    "project": {"output_dir": "outputs/base_data"},
    "inference": {
        "profile": "canonical",
        "canonical_microbatch_size": 1,
        "require_float32_model": True,
        "allow_legacy_threshold_file": False,
        "official_metrics_from_packets": True,
    },
    "data": {
        "root": "data/images",
        "manifest_dir": "data/manifests",
        "image_size": 128,
        "num_classes": 100,
        "max_train_per_class": 200,
        "max_val_per_class": 25,
        "max_test_per_class": 25,
        "batch_size": 32,
        "num_workers": 4,
        "seed": 42,
    },
    "train": {"seed": 42, "amp": True},
    "model": {"name": "placeholder"},
}


def _write_config(path: Path, config: Any = None) -> Path:
    """Write a YAML configuration and return its path."""
    payload = BASE_CONFIG if config is None else config
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_load_config_accepts_valid_config_and_preserves_extra_fields(
    tmp_path: Path,
) -> None:
    config_data = deepcopy(BASE_CONFIG)
    config_data["experiment"] = {"description": "smoke test"}
    config_path = _write_config(tmp_path / "config.yaml", config_data)

    config = load_config(str(config_path))

    assert config["data"]["image_size"] == 128
    assert config["train"]["amp"] is True
    assert config["experiment"]["description"] == "smoke test"


def test_load_config_accepts_maximum_uint64_seeds(tmp_path: Path) -> None:
    config_data = deepcopy(BASE_CONFIG)
    config_data["data"]["seed"] = _MAX_SEED
    config_data["train"]["seed"] = _MAX_SEED
    config_path = _write_config(tmp_path / "config.yaml", config_data)

    config = load_config(str(config_path))

    assert config["data"]["seed"] == _MAX_SEED
    assert config["train"]["seed"] == _MAX_SEED


@pytest.mark.parametrize("key", ["data.seed", "train.seed"])
def test_load_config_rejects_seeds_above_uint64_maximum(
    tmp_path: Path,
    key: str,
) -> None:
    config_data = deepcopy(BASE_CONFIG)
    section, leaf = key.split(".")
    config_data[section][leaf] = _MAX_SEED + 1
    config_path = _write_config(tmp_path / "config.yaml", config_data)

    with pytest.raises(ValueError) as error:
        load_config(str(config_path))

    message = str(error.value)
    assert key in message
    assert str(_MAX_SEED + 1) in message


def test_base_config_matches_the_frozen_defaults() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "base.yaml"

    assert load_config(str(config_path)) == BASE_CONFIG


@pytest.mark.parametrize(
    ("filename", "output_dir", "target_rate_final"),
    [
        ("dynamic_cfrvq_r025.yaml", "outputs/dynamic_cfrvq_r025", 0.25),
        ("dynamic_cfrvq_r050.yaml", "outputs/dynamic_cfrvq_r050", 0.5),
        ("dynamic_cfrvq_r075.yaml", "outputs/dynamic_cfrvq_r075", 0.75),
    ],
)
def test_dynamic_rate_presets_configure_three_phase_adaptive_training(
    filename: str,
    output_dir: str,
    target_rate_final: float,
) -> None:
    """Every adaptive rate preset loads and defines the standard schedule."""
    config_path = Path(__file__).parents[1] / "configs" / filename

    config = load_config(str(config_path))

    assert config["project"]["output_dir"] == output_dir
    assert config["train"] == {
        "seed": 42,
        "amp": True,
        "epochs": 20,
        "learning_rate": 0.0001,
        "betas": [0.9, 0.99],
        "weight_decay": 0.0001,
        "warmup_epochs": 1,
        "min_learning_rate": 0.0,
        "gradient_clip_norm": 1.0,
        "accumulate_steps": 1,
            "log_interval": 10,
            "max_reconstructions": 8,
            "reinitialize_gate_on_init": True,
        "phases": {
            "coarse_epochs": 0,
            "full_epochs": 0,
            "dynamic_epochs": 20,
            "dynamic_ramp_epochs": 5,
        },
    }
    assert config["model"]["name"] == "adaptive_cfrvq"
    assert config["model"]["gate"] == {
        "initial_rate": 0.5,
        "output_weight_std": 0.02,
        "temperature": 1.0,
        "threshold": 0.5,
        "mode": "dynamic",
    }
    assert config["budget"] == {
        "mode": "target",
        "target_rate_final": target_rate_final,
        "lambda_budget_final": 10.0,
        "lambda_hard": 0.01,
        "lambda_tv": 0.0,
    }
    assert isinstance(build_model(config), AdaptiveCFRVQ)

    schedule = PhaseSchedule.from_config(config["train"], config["budget"])

    assert schedule.epochs == 20
    assert schedule.target_rate_final == target_rate_final


def test_training_cli_help_identifies_three_phase_adaptive_training(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command help identifies the adaptive three-phase training workflow."""
    with pytest.raises(SystemExit, match="0"):
        _parse_args(["--help"])

    assert "three-phase adaptive" in capsys.readouterr().out


def test_load_config_applies_yaml_typed_nested_overrides(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path / "config.yaml")

    config = load_config(
        str(config_path),
        ["data.batch_size=8", "train.amp=false", "data.cache_images=true"],
    )

    assert config["data"]["batch_size"] == 8
    assert config["train"]["amp"] is False
    assert config["data"]["cache_images"] is True


def test_load_config_rejects_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_config(str(missing_path))


def test_load_config_reports_full_path_for_missing_required_field(
    tmp_path: Path,
) -> None:
    config_data = deepcopy(BASE_CONFIG)
    del config_data["project"]["output_dir"]
    config_path = _write_config(tmp_path / "config.yaml", config_data)

    with pytest.raises(ValueError, match=r"project\.output_dir"):
        load_config(str(config_path))


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("data.batch_size", True),
        ("train.seed", "42"),
        ("train.amp", 1),
    ],
)
def test_load_config_reports_full_path_for_wrong_type(
    tmp_path: Path,
    key: str,
    bad_value: object,
) -> None:
    config_data = deepcopy(BASE_CONFIG)
    section, leaf = key.split(".")
    config_data[section][leaf] = bad_value
    config_path = _write_config(tmp_path / "config.yaml", config_data)

    with pytest.raises(TypeError, match=key.replace(".", r"\.")):
        load_config(str(config_path))


@pytest.mark.parametrize("override", ["data.batch_size", "=8", "data.batch_size="])
def test_load_config_rejects_malformed_override(
    tmp_path: Path,
    override: str,
) -> None:
    config_path = _write_config(tmp_path / "config.yaml")

    with pytest.raises(ValueError, match="override"):
        load_config(str(config_path), [override])


def test_load_config_rejects_override_through_non_mapping(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path / "config.yaml")

    with pytest.raises(ValueError, match=r"data\.root"):
        load_config(str(config_path), ["data.root.child=value"])


def test_load_config_rejects_non_mapping_root(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path / "config.yaml", ["not", "a", "mapping"])

    with pytest.raises(TypeError, match="mapping"):
        load_config(str(config_path))


def test_load_config_wraps_yaml_parse_errors(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("data: [unterminated\n", encoding="utf-8")

    with pytest.raises(ValueError, match="YAML"):
        load_config(str(config_path))


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("data.image_size", 0),
        ("data.num_classes", -1),
        ("data.max_train_per_class", -1),
        ("data.num_workers", -1),
        ("data.seed", -1),
        ("train.seed", -1),
    ],
)
def test_load_config_rejects_invalid_numeric_constraints(
    tmp_path: Path,
    key: str,
    bad_value: int,
) -> None:
    config_data = deepcopy(BASE_CONFIG)
    section, leaf = key.split(".")
    config_data[section][leaf] = bad_value
    config_path = _write_config(tmp_path / "config.yaml", config_data)

    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        load_config(str(config_path))


@pytest.mark.parametrize("override", ["data.seed=-1", "train.seed=-1"])
def test_load_config_rejects_negative_seed_overrides(
    tmp_path: Path,
    override: str,
) -> None:
    config_path = _write_config(tmp_path / "config.yaml")

    with pytest.raises(ValueError, match=override.split("=", maxsplit=1)[0]):
        load_config(str(config_path), [override])


def test_seed_everything_repeats_python_and_torch_rngs() -> None:
    torch = pytest.importorskip("torch", reason="PyTorch is a declared dependency")
    from utils.seed import seed_everything

    seed_everything(123)
    first_python = random.random()
    first_torch = torch.rand(3)

    seed_everything(123)

    assert random.random() == first_python
    assert torch.equal(torch.rand(3), first_torch)


def test_seed_everything_accepts_maximum_seed_with_valid_pythonhashseed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch", reason="PyTorch is a declared dependency")
    from utils.seed import seed_everything

    monkeypatch.delenv("PYTHONHASHSEED", raising=False)

    seed_everything(_MAX_SEED)

    assert os.environ["PYTHONHASHSEED"] == str(_MAX_SEED % (2**32))


def test_seed_everything_rejects_seed_above_uint64_maximum() -> None:
    pytest.importorskip("torch", reason="PyTorch is a declared dependency")
    from utils.seed import seed_everything

    with pytest.raises(ValueError) as error:
        seed_everything(_MAX_SEED + 1)

    message = str(error.value)
    assert "seed" in message
    assert str(_MAX_SEED + 1) in message


def test_seed_helpers_reject_bool_and_negative_values() -> None:
    pytest.importorskip("torch", reason="PyTorch is a declared dependency")
    from utils.seed import seed_everything, seed_worker

    with pytest.raises(TypeError, match="seed"):
        seed_everything(True)
    with pytest.raises(ValueError, match="seed"):
        seed_everything(-1)
    with pytest.raises(TypeError, match="worker_id"):
        seed_worker(False)
    with pytest.raises(ValueError, match="worker_id"):
        seed_worker(-1)


def test_seed_worker_repeats_python_rng_from_torch_initial_seed() -> None:
    torch = pytest.importorskip("torch", reason="PyTorch is a declared dependency")
    from utils.seed import seed_worker

    torch.manual_seed(99)
    seed_worker(0)
    first = random.random()

    torch.manual_seed(99)
    seed_worker(0)

    assert random.random() == first
