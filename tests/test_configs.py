"""Declarative experiment configuration and matrix contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from utils.config import load_config


ROOT = Path(__file__).parents[1]
CONFIG_PATHS = (
    ROOT / "configs" / "base.yaml",
    ROOT / "configs" / "fixed_vq.yaml",
    ROOT / "configs" / "shared_adaptive_pretrain.yaml",
    ROOT / "configs" / "dynamic_cfrvq_r025.yaml",
    ROOT / "configs" / "dynamic_cfrvq_r050.yaml",
    ROOT / "configs" / "dynamic_cfrvq_r075.yaml",
    ROOT / "configs" / "static_cfrvq_192.yaml",
    ROOT / "configs" / "static_cfrvq_200.yaml",
    ROOT / "configs" / "ablations" / "lambda_budget_2.yaml",
    ROOT / "configs" / "ablations" / "lambda_budget_10.yaml",
    ROOT / "configs" / "ablations" / "lambda_budget_50.yaml",
)


def test_every_declared_config_loads_with_a_unique_experiment_identity() -> None:
    """All experiment YAMLs are self-contained and name-derived by default."""
    configs = [load_config(str(path)) for path in CONFIG_PATHS]
    names = [config["experiment"]["name"] for config in configs]

    assert len(names) == len(set(names))
    for config, name in zip(configs, names, strict=True):
        assert config["project"]["output_dir"] == f"outputs/{name}"
        assert config["data"]["seed"] == 42
        assert config["train"]["seed"] == 42
        assert isinstance(config["experiment"]["description"], str)


@pytest.mark.parametrize(
    ("filename", "target_rate"),
    [
        ("dynamic_cfrvq_r025.yaml", 0.25),
        ("dynamic_cfrvq_r050.yaml", 0.50),
        ("dynamic_cfrvq_r075.yaml", 0.75),
    ],
)
def test_dynamic_presets_expose_target_budget_phases_and_mask_side_bits(
    filename: str,
    target_rate: float,
) -> None:
    """Rate branches differ visibly only by their declared dynamic target."""
    config = load_config(str(ROOT / "configs" / filename))

    assert config["model"]["gate"]["mode"] == "dynamic"
    assert config["budget"]["target_rate_final"] == target_rate
    assert config["budget"]["lambda_budget_final"] == 10.0
    assert config["tokenization"]["side_bits"] == 64
    assert config["model"]["gate"]["initial_rate"] == pytest.approx(0.5)
    assert config["train"]["reinitialize_gate_on_init"] is True
    assert config["checkpoint"] == {
        "max_soft_rate_error": 0.03,
        "dynamic_selection_metric": "reconstruction_loss",
    }
    assert config["train"]["phases"] == {
        "coarse_epochs": 0,
        "full_epochs": 0,
        "dynamic_epochs": 20,
        "dynamic_ramp_epochs": 5,
    }


@pytest.mark.parametrize(
    ("filename", "groups"),
    [("static_cfrvq_192.yaml", 32), ("static_cfrvq_200.yaml", 34)],
)
def test_static_presets_declare_fixed_refinement_and_no_mask_side_bits(
    filename: str,
    groups: int,
) -> None:
    """Static baselines state their exact shared mask cost and cardinality."""
    config = load_config(str(ROOT / "configs" / filename))

    assert config["model"]["gate"]["mode"] == "static"
    assert config["tokenization"] == {
        "fixed_refinement_groups": groups,
        "side_bits": 0,
    }
    assert config["model"]["gate"]["static_rate"] == pytest.approx(groups / 64)
    assert config["budget"]["target_rate_final"] == pytest.approx(groups / 64)
    assert config["model"]["gate"]["initial_rate"] == pytest.approx(0.5)
    assert config["train"]["reinitialize_gate_on_init"] is False


def test_lambda_ablations_keep_the_r050_architecture_and_only_change_lambda() -> None:
    """The budget sweep does not silently change topology or its target rate."""
    reference = load_config(str(ROOT / "configs" / "dynamic_cfrvq_r050.yaml"))
    expected = {
        "lambda_budget_2.yaml": 2.0,
        "lambda_budget_10.yaml": 10.0,
        "lambda_budget_50.yaml": 50.0,
    }
    for filename, lambda_value in expected.items():
        config = load_config(str(ROOT / "configs" / "ablations" / filename))
        assert config["model"] == reference["model"]
        assert config["train"] == reference["train"]
        assert config["tokenization"] == reference["tokenization"]
        assert config["budget"]["target_rate_final"] == 0.5
        assert config["budget"]["lambda_budget_final"] == lambda_value


@pytest.mark.parametrize(
    "path",
    [
        ROOT / "configs" / "shared_adaptive_pretrain.yaml",
        ROOT / "configs" / "dynamic_cfrvq_r025.yaml",
        ROOT / "configs" / "dynamic_cfrvq_r050.yaml",
        ROOT / "configs" / "dynamic_cfrvq_r075.yaml",
        ROOT / "configs" / "static_cfrvq_192.yaml",
        ROOT / "configs" / "static_cfrvq_200.yaml",
        ROOT / "configs" / "ablations" / "lambda_budget_2.yaml",
        ROOT / "configs" / "ablations" / "lambda_budget_10.yaml",
        ROOT / "configs" / "ablations" / "lambda_budget_50.yaml",
        ROOT / "configs" / "pilot_codebook" / "full_kmeans.yaml",
        ROOT / "configs" / "pilot_tinyimagenet" / "shared.yaml",
        ROOT / "configs" / "pilot_target" / "compatibility.yaml",
    ],
)
def test_adaptive_defaults_use_kmeans_only_fine_codebook(path: Path) -> None:
    """Production and pilot defaults retain K-means and disable recycling."""
    config = load_config(str(path))
    fine = config["quantizer"]["fine"]
    assert config["model"]["embedding_dim"] == 128
    assert config["model"]["fine_codebook_size"] == 512
    assert fine["initialization"] == {
        "mode": "kmeans",
        "sample_count": 32768,
        "max_images": 512,
        "kmeans_iterations": 10,
        "kmeans_chunk_size": 4096,
        "seed": 42,
        "deterministic": True,
        "centers_path": None,
    }
    assert fine["recycling"]["enabled"] is False


def test_experiment_manifest_is_complete_unique_and_contains_no_results() -> None:
    """The matrix documents intent and artifacts without fabricated metrics."""
    manifest_path = ROOT / "experiments" / "manifest.yaml"
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    entries = payload["experiments"]
    assert isinstance(entries, list) and entries
    ids = [entry["id"] for entry in entries]
    assert len(ids) == len(set(ids))
    expected_fields = {
        "id",
        "description",
        "config",
        "initialization",
        "expected_gate_mode",
        "comparison_group",
        "required_outputs",
        "status",
    }
    for entry in entries:
        assert set(entry) == expected_fields
        assert entry["status"] == "not_run"
        assert (ROOT / entry["config"]).is_file()
        assert isinstance(entry["required_outputs"], list) and entry["required_outputs"]
        serialized = yaml.safe_dump(entry, sort_keys=True).lower()
        assert "psnr" not in serialized
        assert "ssim" not in serialized
        assert "mse" not in serialized
