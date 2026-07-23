"""Focused smoke tests for the fixed-VQ training entry points."""

from __future__ import annotations

import builtins
from copy import deepcopy
import math
from pathlib import Path
import random
import re

from PIL import Image
import pytest
import torch

from datasets.split_manifest import create_manifests
from models.vqvae import FixedVQVAE
from utils.config import load_config
from utils.seed import seed_everything


def _fixed_vq_config(tmp_path: Path) -> dict[str, object]:
    """Load the fixed baseline configuration with an isolated output directory."""
    config: dict[str, object] = load_config("configs/fixed_vq.yaml")
    project = config["project"]
    assert isinstance(project, dict)
    project["output_dir"] = str(tmp_path / "outputs")
    return config


def test_build_model_rejects_incomplete_dynamic_config(tmp_path: Path) -> None:
    """The expanded registry still reports dynamic config paths precisely."""
    from train import build_model

    config = _fixed_vq_config(tmp_path)
    assert isinstance(build_model(config), FixedVQVAE)

    unsupported = deepcopy(config)
    model_config = unsupported["model"]
    assert isinstance(model_config, dict)
    model_config["name"] = "adaptive_cfrvq"
    with pytest.raises(ValueError, match=r"model\.coarse_codebook_size"):
        build_model(unsupported)


@pytest.mark.parametrize(
    ("case", "expected_path"),
    [
        ("missing_model", "model"),
        ("none_model", "model"),
        ("missing_embedding_dim", "model.embedding_dim"),
        ("boolean_embedding_dim", "model.embedding_dim"),
        ("non_integer_embedding_dim", "model.embedding_dim"),
        ("embedding_dim_not_groupnorm_compatible_one", "model.embedding_dim"),
        ("embedding_dim_not_groupnorm_compatible_thirty_three", "model.embedding_dim"),
        ("zero_codebook_size", "model.codebook_size"),
        ("non_integer_codebook_size", "model.codebook_size"),
        ("unit_ema_decay", "model.ema_decay"),
        ("non_numeric_ema_decay", "model.ema_decay"),
        ("zero_commitment_beta", "model.commitment_beta"),
        ("non_numeric_commitment_beta", "model.commitment_beta"),
        ("negative_dead_code_threshold", "model.dead_code_threshold"),
        ("non_numeric_dead_code_threshold", "model.dead_code_threshold"),
    ],
)
def test_build_model_reports_full_paths_for_invalid_settings(
    tmp_path: Path, case: str, expected_path: str
) -> None:
    """Registry validation identifies every malformed model setting by full path."""
    from train import build_model

    config = _fixed_vq_config(tmp_path)
    model_config = config["model"]
    assert isinstance(model_config, dict)

    if case == "missing_model":
        del config["model"]
    elif case == "none_model":
        config["model"] = None
    elif case == "missing_embedding_dim":
        del model_config["embedding_dim"]
    elif case == "boolean_embedding_dim":
        model_config["embedding_dim"] = True
    elif case == "non_integer_embedding_dim":
        model_config["embedding_dim"] = "128"
    elif case == "embedding_dim_not_groupnorm_compatible_one":
        model_config["embedding_dim"] = 1
    elif case == "embedding_dim_not_groupnorm_compatible_thirty_three":
        model_config["embedding_dim"] = 33
    elif case == "zero_codebook_size":
        model_config["codebook_size"] = 0
    elif case == "non_integer_codebook_size":
        model_config["codebook_size"] = "512"
    elif case == "unit_ema_decay":
        model_config["ema_decay"] = 1.0
    elif case == "non_numeric_ema_decay":
        model_config["ema_decay"] = "0.99"
    elif case == "zero_commitment_beta":
        model_config["commitment_beta"] = 0.0
    elif case == "non_numeric_commitment_beta":
        model_config["commitment_beta"] = "0.25"
    elif case == "negative_dead_code_threshold":
        model_config["dead_code_threshold"] = -1.0
    elif case == "non_numeric_dead_code_threshold":
        model_config["dead_code_threshold"] = "1.0"
    else:
        raise AssertionError(f"Unhandled test case: {case}")

    with pytest.raises(ValueError, match=re.escape(expected_path)):
        build_model(config)


def test_reconstruction_loss_zero_ssim_weight_never_imports_ssim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pure-L1 path avoids even requesting the optional SSIM module."""
    original_import = builtins.__import__

    def guarded_import(
        name: str,
        globals: object | None = None,
        locals: object | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "pytorch_msssim":
            raise AssertionError("zero-weight reconstruction loss imported pytorch_msssim")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    from losses.reconstruction import reconstruction_loss

    result = reconstruction_loss(
        torch.zeros(1, 3, 128, 128),
        torch.ones(1, 3, 128, 128),
        ssim_weight=0.0,
    )

    assert result.l1.item() == pytest.approx(1.0)
    assert result.mse.item() == pytest.approx(1.0)
    assert result.total.item() == pytest.approx(1.0)
    assert result.ssim is None


def test_reconstruction_loss_with_ssim_uses_required_formula() -> None:
    """The SSIM-weighted reconstruction objective exposes all scalar terms."""
    from losses.reconstruction import reconstruction_loss

    result = reconstruction_loss(
        torch.zeros(2, 3, 128, 128),
        torch.full((2, 3, 128, 128), 0.5),
        ssim_weight=0.2,
    )

    assert result.ssim is not None
    assert torch.isfinite(result.ssim)
    assert torch.allclose(result.total, result.l1 + 0.2 * (1.0 - result.ssim))


def test_ssim_loss_and_metrics_accept_mixed_floating_image_dtypes() -> None:
    """SSIM remains usable when an AMP reconstruction meets float32 targets."""
    from losses.reconstruction import reconstruction_loss
    from metrics.image_metrics import image_metrics

    reconstruction = torch.zeros(1, 3, 128, 128, dtype=torch.float16)
    target = torch.full((1, 3, 128, 128), 0.5, dtype=torch.float32)

    loss = reconstruction_loss(reconstruction, target, ssim_weight=0.2)
    metric_output = image_metrics(reconstruction, target)

    assert torch.isfinite(loss.total)
    assert torch.isfinite(metric_output.ssim).all()


def test_ssim_loss_and_metrics_disable_ambient_cpu_autocast() -> None:
    """Loss and metrics retain their float32 values inside CPU AMP contexts."""
    from losses.reconstruction import reconstruction_loss
    from metrics.image_metrics import image_metrics

    generator = torch.Generator().manual_seed(1234)
    target = torch.rand((2, 3, 128, 128), generator=generator)
    reconstruction = (
        0.65 * target
        + 0.35 * torch.rand((2, 3, 128, 128), generator=generator)
    )

    reference_loss = reconstruction_loss(reconstruction, target, ssim_weight=0.2)
    reference_metrics = image_metrics(reconstruction, target)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        autocast_loss = reconstruction_loss(reconstruction, target, ssim_weight=0.2)
        autocast_metrics = image_metrics(reconstruction, target)

    assert reference_loss.ssim is not None
    assert autocast_loss.ssim is not None
    torch.testing.assert_close(autocast_loss.l1, reference_loss.l1)
    torch.testing.assert_close(autocast_loss.mse, reference_loss.mse)
    torch.testing.assert_close(autocast_loss.ssim, reference_loss.ssim)
    torch.testing.assert_close(autocast_loss.total, reference_loss.total)
    torch.testing.assert_close(autocast_metrics.mse, reference_metrics.mse)
    torch.testing.assert_close(autocast_metrics.psnr, reference_metrics.psnr)
    torch.testing.assert_close(autocast_metrics.ssim, reference_metrics.ssim)


def test_image_metrics_report_per_image_psnr_ssim_and_fixed_token_count() -> None:
    """Image metrics retain one MSE/PSNR/SSIM result for every image."""
    from metrics.image_metrics import image_metrics

    result = image_metrics(
        torch.zeros(2, 3, 128, 128),
        torch.full((2, 3, 128, 128), 0.5),
    )

    expected_psnr = 10.0 * math.log10(1.0 / 0.25)
    assert result.mse.shape == (2,)
    assert result.psnr.shape == (2,)
    assert result.ssim.shape == (2,)
    assert result.mse.tolist() == pytest.approx([0.25, 0.25])
    assert result.psnr.tolist() == pytest.approx([expected_psnr, expected_psnr])
    assert torch.equal(result.token_count, torch.full((2,), 256, dtype=torch.long))


def test_dead_code_fraction_counts_usage_strictly_below_threshold() -> None:
    """Entries equal to the reporting threshold remain active."""
    from metrics.image_metrics import dead_code_fraction

    result = dead_code_fraction(torch.tensor([0.0, 0.01, 0.1, 0.5]), threshold=0.1)

    assert result.item() == pytest.approx(0.5)


def _disabled_grad_scaler() -> object:
    """Create a disabled GradScaler across supported PyTorch versions."""
    try:
        return torch.amp.GradScaler("cpu", enabled=False)
    except AttributeError:  # pragma: no cover - older supported PyTorch fallback
        return torch.cuda.amp.GradScaler(enabled=False)


def test_restore_rng_state_rejects_cuda_count_mismatch_before_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA count mismatches fail before any global RNG state is restored."""
    from utils.checkpoint import restore_rng_state

    python_before = deepcopy(random.getstate())
    torch_before = torch.get_rng_state().clone()
    cuda_calls: list[list[torch.Tensor]] = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        lambda states: cuda_calls.append(list(states)),
    )

    saved_python = random.Random(1234).getstate()
    saved_torch = torch.Generator().manual_seed(1234).get_state()
    saved_cuda = torch.Generator().manual_seed(5678).get_state()

    with pytest.raises(ValueError, match=r"CUDA.*count"):
        restore_rng_state(
            {
                "python": saved_python,
                "torch": saved_torch,
                "cuda": [saved_cuda],
            }
        )

    assert cuda_calls == []
    assert random.getstate() == python_before
    assert torch.equal(torch.get_rng_state(), torch_before)


def test_restore_rng_state_rejects_invalid_cuda_state_before_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed CUDA RNG bytes cannot partially restore Python or CPU RNG state."""
    from utils.checkpoint import restore_rng_state

    original_generator = torch.Generator
    python_before = deepcopy(random.getstate())
    torch_before = torch.get_rng_state().clone()
    cuda_calls: list[list[torch.Tensor]] = []

    class _InvalidCudaGenerator:
        """CPU-only stand-in whose CUDA state validation always fails."""

        def set_state(self, state: torch.Tensor) -> None:
            del state
            raise RuntimeError("malformed CUDA RNG state")

    def _generator_wrapper(
        device: torch.device | str | None = None,
    ) -> torch.Generator | _InvalidCudaGenerator:
        if device is not None and torch.device(device).type == "cuda":
            return _InvalidCudaGenerator()
        if device is None:
            return original_generator()
        return original_generator(device=device)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: cuda_calls.append(list(states)))
    monkeypatch.setattr(torch, "Generator", _generator_wrapper)

    saved_python = random.Random(1234).getstate()
    saved_torch = original_generator(device="cpu").manual_seed(1234).get_state()
    malformed_cuda = original_generator(device="cpu").manual_seed(5678).get_state()

    with pytest.raises(ValueError, match=r"cuda"):
        restore_rng_state(
            {
                "python": saved_python,
                "torch": saved_torch,
                "cuda": [malformed_cuda],
            }
        )

    assert cuda_calls == []
    assert random.getstate() == python_before
    assert torch.equal(torch.get_rng_state(), torch_before)


def test_restore_rng_state_rolls_back_when_cuda_application_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing global CUDA write leaves every RNG source at its prior state."""
    from utils.checkpoint import restore_rng_state

    original_generator = torch.Generator
    python_before = deepcopy(random.getstate())
    torch_before = torch.get_rng_state().clone()
    cuda_before = original_generator(device="cpu").manual_seed(4321).get_state()
    cuda_calls: list[list[torch.Tensor]] = []

    class _ValidCudaGenerator:
        """CPU-only stand-in that accepts a CUDA RNG state during validation."""

        def set_state(self, state: torch.Tensor) -> None:
            del state

    def _generator_wrapper(
        device: torch.device | str | None = None,
    ) -> torch.Generator | _ValidCudaGenerator:
        if device is not None and torch.device(device).type == "cuda":
            return _ValidCudaGenerator()
        if device is None:
            return original_generator()
        return original_generator(device=device)

    def _set_rng_state_all(states: list[torch.Tensor]) -> None:
        cuda_calls.append([state.clone() for state in states])
        if len(cuda_calls) == 1:
            raise RuntimeError("simulated CUDA application failure")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [cuda_before.clone()])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", _set_rng_state_all)
    monkeypatch.setattr(torch, "Generator", _generator_wrapper)

    saved_python = random.Random(1234).getstate()
    saved_torch = original_generator(device="cpu").manual_seed(1234).get_state()
    saved_cuda = original_generator(device="cpu").manual_seed(5678).get_state()

    with pytest.raises(ValueError, match=r"cuda"):
        restore_rng_state(
            {
                "python": saved_python,
                "torch": saved_torch,
                "cuda": [saved_cuda],
            }
        )

    assert len(cuda_calls) == 2
    assert torch.equal(cuda_calls[0][0], saved_cuda)
    assert torch.equal(cuda_calls[1][0], cuda_before)
    assert random.getstate() == python_before
    assert torch.equal(torch.get_rng_state(), torch_before)


def test_checkpoint_round_trip_restores_training_state(tmp_path: Path) -> None:
    """A checkpoint preserves all required state and restores it strictly."""
    from train import build_model
    from utils.checkpoint import (
        load_checkpoint,
        restore_training_state,
        save_checkpoint,
    )

    config = _fixed_vq_config(tmp_path)
    model = build_model(config)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=2e-4,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    scaler = _disabled_grad_scaler()

    first_parameter = next(parameter for parameter in model.parameters() if parameter.requires_grad)
    first_parameter.grad = torch.ones_like(first_parameter)
    optimizer.step()
    scheduler.step()
    expected_model_state = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }

    checkpoint_path = save_checkpoint(
        tmp_path / "checkpoints" / "last.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        epoch=3,
        global_step=17,
        config=config,
        best_metric=0.125,
    )
    checkpoint = load_checkpoint(checkpoint_path)
    assert {
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "epoch",
        "global_step",
        "config",
        "best_metric",
        "rng_state",
    }.issubset(checkpoint)

    restored_model = build_model(config)
    restored_optimizer = torch.optim.AdamW(
        (
            parameter
            for parameter in restored_model.parameters()
            if parameter.requires_grad
        ),
        lr=2e-4,
    )
    restored_scheduler = torch.optim.lr_scheduler.LambdaLR(
        restored_optimizer,
        lr_lambda=lambda _: 1.0,
    )
    restored_scaler = _disabled_grad_scaler()
    epoch, global_step, best_metric = restore_training_state(
        checkpoint,
        model=restored_model,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        scaler=restored_scaler,
        current_config=config,
    )

    assert (epoch, global_step, best_metric) == (3, 17, pytest.approx(0.125))
    for key, value in restored_model.state_dict().items():
        torch.testing.assert_close(value, expected_model_state[key])
    assert restored_scheduler.state_dict() == scheduler.state_dict()


def test_checkpoint_restore_rejects_incompatible_model_configuration(
    tmp_path: Path,
) -> None:
    """Restoring identifies the precise incompatible fixed-model setting."""
    from train import build_model
    from utils.checkpoint import restore_training_state, save_checkpoint

    config = _fixed_vq_config(tmp_path)
    model = build_model(config)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=2e-4,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    scaler = _disabled_grad_scaler()
    checkpoint_path = save_checkpoint(
        tmp_path / "last.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        epoch=0,
        global_step=0,
        config=config,
        best_metric=1.0,
    )

    incompatible_config = deepcopy(config)
    incompatible_model = incompatible_config["model"]
    assert isinstance(incompatible_model, dict)
    incompatible_model["embedding_dim"] = 64
    with pytest.raises(ValueError, match=r"model\.embedding_dim"):
        restore_training_state(
            torch.load(checkpoint_path, map_location="cpu", weights_only=False),
            model=build_model(config),
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            current_config=incompatible_config,
        )


def test_jsonl_logger_appends_json_safe_records(tmp_path: Path) -> None:
    """The durable JSONL logger retains scalar, path, tensor, and infinity values."""
    from utils.logging import JsonlLogger

    path = tmp_path / "logs" / "train.jsonl"
    logger = JsonlLogger(path)
    logger.write(
        {
            "step": 1,
            "loss": torch.tensor(0.5),
            "indices": torch.tensor([1, 2], dtype=torch.long),
            "path": Path("image.png"),
            "psnr": float("inf"),
        }
    )
    logger.write({"step": 2, "nested": {"mse": torch.tensor(0.25)}})

    import json

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records == [
        {
            "step": 1,
            "loss": pytest.approx(0.5),
            "indices": [1, 2],
            "path": "image.png",
            "psnr": "inf",
        },
        {"step": 2, "nested": {"mse": pytest.approx(0.25)}},
    ]


def test_save_reconstruction_grid_writes_bounded_png(tmp_path: Path) -> None:
    """Grid saving writes a bounded image artifact without deleting its parent."""
    from utils.logging import save_reconstruction_grid

    grid_path = tmp_path / "reconstructions" / "epoch_0001.png"
    originals = torch.zeros(2, 3, 16, 16)
    reconstructions = torch.ones(2, 3, 16, 16)
    result = save_reconstruction_grid(
        grid_path,
        originals=originals,
        reconstructions=reconstructions,
        max_images=1,
    )

    assert result == grid_path
    assert grid_path.is_file()
    assert grid_path.stat().st_size > 0


def _training_config_with_manifests(tmp_path: Path) -> dict[str, object]:
    """Create a tiny disjoint three-class RGB dataset for CPU smoke training."""
    config = _fixed_vq_config(tmp_path)
    image_root = tmp_path / "images"
    class_names = ("ant", "middle", "zebra")
    for class_index, class_name in enumerate(class_names):
        class_dir = image_root / class_name
        class_dir.mkdir(parents=True)
        for image_index in range(4):
            Image.new(
                "RGB",
                (32, 32),
                color=(
                    (class_index * 61 + image_index * 17) % 256,
                    (class_index * 29 + image_index * 43) % 256,
                    (class_index * 97 + image_index * 11) % 256,
                ),
            ).save(class_dir / f"image-{image_index}.png")

    data = config["data"]
    train = config["train"]
    project = config["project"]
    assert isinstance(data, dict)
    assert isinstance(train, dict)
    assert isinstance(project, dict)
    data.update(
        {
            "root": str(image_root),
            "manifest_dir": str(tmp_path / "manifests"),
            "num_classes": len(class_names),
            "max_train_per_class": 2,
            "max_val_per_class": 1,
            "max_test_per_class": 1,
            "batch_size": 1,
            "num_workers": 0,
            "seed": 123,
        }
    )
    train.update(
        {
            "seed": 321,
            "amp": False,
            "epochs": 1,
            "accumulate_steps": 1,
            "log_interval": 1,
            "max_reconstructions": 1,
        }
    )
    project["output_dir"] = str(tmp_path / "outputs")
    create_manifests(config)
    return config


def _adaptive_training_config(tmp_path: Path) -> dict[str, object]:
    """Build a compact three-phase CA-CFRVQ CPU smoke configuration."""
    config = _training_config_with_manifests(tmp_path)
    train = config["train"]
    assert isinstance(train, dict)
    train.update(
        {
            "epochs": 3,
            "warmup_epochs": 0,
            "phases": {
                "coarse_epochs": 1,
                "full_epochs": 1,
                "dynamic_epochs": 1,
                "dynamic_ramp_epochs": 0,
            },
        }
    )
    config["model"] = {
        "name": "adaptive_cfrvq",
        "embedding_dim": 128,
        "coarse_codebook_size": 8,
        "fine_codebook_size": 8,
        "ema_decay": 0.99,
        "commitment_beta": 0.25,
        "dead_code_threshold": 1.0,
        "gate": {
            "initial_rate": 0.5,
            "temperature": 1.0,
            "threshold": 0.5,
            "mode": "dynamic",
        },
    }
    config["budget"] = {
        "mode": "target",
        "target_rate_final": 0.5,
        "lambda_budget_final": 1.0,
        "lambda_hard": 0.1,
        "lambda_tv": 0.1,
    }
    return config


def test_adaptive_cpu_smoke_training_records_phase_budget_and_token_diagnostics(
    tmp_path: Path,
) -> None:
    """Adaptive epochs expose schedule controls, weighted losses, and observed tokens."""
    import json

    from train import run_training
    from utils.checkpoint import load_checkpoint

    config = _adaptive_training_config(tmp_path)
    result = run_training(config, smoke_test=True, device=torch.device("cpu"))
    checkpoint = load_checkpoint(result.last_checkpoint, map_location="cpu")

    assert {
        "phase_name",
        "epoch_in_phase",
        "target_rate_current",
        "lambda_budget_current",
        "gate_threshold",
    }.issubset(checkpoint)
    assert checkpoint["phase_name"] == "dynamic"
    assert checkpoint["epoch_in_phase"] == 0
    assert checkpoint["target_rate_current"] == pytest.approx(0.5)
    assert checkpoint["lambda_budget_current"] == pytest.approx(1.0)
    assert checkpoint["gate_threshold"] == pytest.approx(0.5)
    assert result.best_checkpoint.name == "best_budget.pt"
    assert result.best_checkpoint.is_file()
    assert (result.best_checkpoint.parent / "best.pt").is_file()
    assert (result.best_checkpoint.parent / "checkpoint_selection.json").is_file()
    metadata = checkpoint["metadata"]
    assert metadata["initialization"]["gate_reinitialized_on_init"] is False
    assert "dynamic_checkpoint_selector" in metadata

    output_dir = Path(str(config["project"]["output_dir"]))
    assert load_config(str(output_dir / "resolved_config.yaml")) == config
    records = [
        json.loads(line)
        for line in (output_dir / "logs" / "epochs.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert [record["phase"] for record in records] == ["coarse", "full", "dynamic"]
    diagnostics = {
        "phase",
        "target_rate",
        "lambda_budget",
        "gate_threshold",
        "total_loss",
        "reconstruction_loss",
        "commitment_loss",
        "budget_loss",
        "hardening_loss",
        "tv_loss",
        "soft_rate",
        "hard_rate",
        "avg_tokens",
        "min_tokens",
        "max_tokens",
        "std_tokens",
        "p10_tokens",
        "p25_tokens",
        "p50_tokens",
        "p75_tokens",
        "p90_tokens",
        "all_zero_mask_fraction",
        "all_one_mask_fraction",
        "gate_probability_mean",
        "gate_probability_std",
        "gate_probability_entropy",
        "gate_probability_min",
        "gate_probability_max",
        "gate_probability_p01",
        "gate_probability_p50",
        "gate_probability_p99",
        "gate_logit_mean",
        "gate_logit_std",
        "coarse_perplexity",
        "fine_perplexity",
        "coarse_dead_code_fraction",
        "fine_dead_code_fraction",
    }
    assert diagnostics.issubset(records[-1])
    assert diagnostics.issubset(records[-1]["train"])
    assert diagnostics.issubset(records[-1]["val"])
    assert {
        "gate_parameter_grad_norm",
        "coarse_upsampler_grad_norm",
        "fine_path_grad_norm",
    }.issubset(records[-1]["train"])
    assert records[0]["budget_loss"] == pytest.approx(0.0)
    assert records[1]["hardening_loss"] == pytest.approx(0.0)
    assert records[1]["tv_loss"] == pytest.approx(0.0)
    assert records[0]["avg_tokens"] == pytest.approx(64.0)
    assert records[1]["avg_tokens"] == pytest.approx(320.0)


def test_adaptive_resume_advances_from_full_checkpoint_to_dynamic_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted full epoch resumes into the schedule's dynamic epoch."""
    from models.adaptive_cfrvq import AdaptiveCFRVQ
    from train import run_training
    from training.trainer import FixedVQTrainer
    from utils.checkpoint import load_checkpoint

    config = _adaptive_training_config(tmp_path)
    observed_modes: list[str] = []
    original_forward = AdaptiveCFRVQ.forward
    original_save = FixedVQTrainer._save_epoch_checkpoints

    class _StopAfterFullCheckpoint(RuntimeError):
        """Simulate an interruption once the complete full phase is durable."""

    def _record_forward(
        self: AdaptiveCFRVQ,
        *args: object,
        **kwargs: object,
    ) -> object:
        mode = kwargs.get("gate_mode")
        assert isinstance(mode, str)
        observed_modes.append(mode)
        return original_forward(self, *args, **kwargs)  # type: ignore[arg-type]

    def _save_then_interrupt(self: FixedVQTrainer, **kwargs: object) -> None:
        original_save(self, **kwargs)  # type: ignore[arg-type]
        if kwargs["epoch"] == 1:
            raise _StopAfterFullCheckpoint()

    with monkeypatch.context() as patcher:
        patcher.setattr(AdaptiveCFRVQ, "forward", _record_forward)
        patcher.setattr(FixedVQTrainer, "_save_epoch_checkpoints", _save_then_interrupt)
        with pytest.raises(_StopAfterFullCheckpoint):
            run_training(config, smoke_test=True, device=torch.device("cpu"))

    assert observed_modes[:4] == ["coarse"] * 4
    assert observed_modes[4:] == ["full"] * 4
    checkpoint = load_checkpoint(
        Path(str(config["project"]["output_dir"])) / "checkpoints" / "last.pt"
    )
    assert checkpoint["phase_name"] == "full"
    assert checkpoint["epoch_in_phase"] == 0

    observed_modes.clear()
    with monkeypatch.context() as patcher:
        patcher.setattr(AdaptiveCFRVQ, "forward", _record_forward)
        run_training(
            config,
            resume_path=Path(str(config["project"]["output_dir"]))
            / "checkpoints"
            / "last.pt",
            smoke_test=True,
            device=torch.device("cpu"),
        )
    assert observed_modes == ["dynamic"] * 4


def test_adaptive_nan_gate_probability_saves_phase_debug_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid gates abort even during a zero-weight coarse budget epoch."""
    from models.adaptive_cfrvq import AdaptiveCFRVQ
    from train import run_training
    from utils.checkpoint import load_checkpoint

    config = _adaptive_training_config(tmp_path)
    original_forward = AdaptiveCFRVQ.forward

    def _nan_gate_forward(
        self: AdaptiveCFRVQ,
        *args: object,
        **kwargs: object,
    ) -> object:
        output = original_forward(self, *args, **kwargs)  # type: ignore[arg-type]
        output.gate_probs = torch.full_like(output.gate_probs, float("nan"))
        return output

    monkeypatch.setattr(AdaptiveCFRVQ, "forward", _nan_gate_forward)
    with pytest.raises(FloatingPointError, match="gate probabilities"):
        run_training(config, smoke_test=True, device=torch.device("cpu"))

    debug_paths = sorted(
        (Path(str(config["project"]["output_dir"])) / "checkpoints").glob(
            "debug_train_epoch_0000_step_*.pt"
        )
    )
    assert len(debug_paths) == 1
    checkpoint = load_checkpoint(debug_paths[0], map_location="cpu")
    assert checkpoint["phase_name"] == "coarse"
    assert checkpoint["lambda_budget_current"] == pytest.approx(0.0)


def test_cpu_smoke_training_updates_parameter_writes_artifacts_and_resumes(
    tmp_path: Path,
) -> None:
    """A CPU smoke run optimizes, persists artifacts, and resumes its state."""
    from train import build_model, run_training
    from utils.checkpoint import load_checkpoint

    config = _training_config_with_manifests(tmp_path)
    train_config = config["train"]
    assert isinstance(train_config, dict)
    seed_everything(train_config["seed"])
    before = build_model(config).encoder.stem.weight.detach().clone()

    result = run_training(
        config,
        smoke_test=True,
        device=torch.device("cpu"),
    )

    checkpoint = load_checkpoint(result.last_checkpoint, map_location="cpu")
    assert result.global_step >= 1
    assert result.last_checkpoint.is_file()
    assert result.best_checkpoint.is_file()
    assert not torch.equal(checkpoint["model"]["encoder.stem.weight"], before)

    output_dir = Path(str(config["project"]["output_dir"]))
    assert (output_dir / "logs" / "train.jsonl").is_file()
    assert (output_dir / "logs" / "epochs.jsonl").is_file()
    assert (output_dir / "reconstructions" / "epoch_0000.png").is_file()

    resumed = run_training(
        config,
        resume_path=result.last_checkpoint,
        smoke_test=True,
        device=torch.device("cpu"),
    )
    assert resumed.global_step == result.global_step
    assert resumed.completed_epoch == result.completed_epoch


def test_training_rejects_invalid_resume_and_nonempty_new_output(tmp_path: Path) -> None:
    """Resume paths and new output directories fail without being deleted."""
    from train import run_training

    config = _training_config_with_manifests(tmp_path)
    missing_checkpoint = tmp_path / "does-not-exist.pt"
    with pytest.raises(FileNotFoundError, match="does-not-exist"):
        run_training(
            config,
            resume_path=missing_checkpoint,
            smoke_test=True,
            device=torch.device("cpu"),
        )

    output_dir = Path(str(config["project"]["output_dir"]))
    output_dir.mkdir()
    marker = output_dir / "keep.txt"
    marker.write_text("do not remove", encoding="utf-8")
    with pytest.raises(FileExistsError, match="output_dir"):
        run_training(config, smoke_test=True, device=torch.device("cpu"))
    assert marker.read_text(encoding="utf-8") == "do not remove"


def test_cpu_evaluation_writes_metrics_per_image_rows_and_reconstructions(
    tmp_path: Path,
) -> None:
    """A compatible CPU checkpoint produces complete fixed-token evaluation output."""
    import csv
    import json

    from evaluate import evaluate_checkpoint
    from train import run_training

    config = _training_config_with_manifests(tmp_path)
    evaluation = config["evaluation"]
    assert isinstance(evaluation, dict)
    evaluation["max_reconstructions"] = 2
    trained = run_training(config, smoke_test=True, device=torch.device("cpu"))

    result = evaluate_checkpoint(
        config,
        trained.last_checkpoint,
        split="val",
        output_dir=tmp_path / "evaluation",
        device=torch.device("cpu"),
    )

    assert result.metrics_path.is_file()
    assert result.per_image_path.is_file()
    aggregate = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert aggregate["split"] == "val"
    assert aggregate["image_count"] == 3
    assert aggregate["token_count"] == 256
    with result.per_image_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert set(rows[0]) == {
        "id",
        "path",
        "split",
        "model_name",
        "gate_mode",
        "threshold",
        "mse",
        "psnr",
        "ssim",
        "lpips",
        "selected_groups",
        "token_count",
        "token_bits",
        "mask_bits",
        "core_bits",
        "core_bpp",
        "serialized_bytes",
        "gate_probability_mean",
        "gate_probability_std",
        "coarse_perplexity",
        "fine_perplexity",
    }
    assert {row["token_count"] for row in rows} == {"256"}
    saved_images = sorted(result.reconstruction_dir.glob("*.png"))
    assert len(saved_images) == 4


def test_cpu_smoke_training_honors_final_gradient_accumulation_step(
    tmp_path: Path,
) -> None:
    """Two smoke batches with accumulation two perform exactly one optimizer step."""
    from train import run_training

    config = _training_config_with_manifests(tmp_path)
    train = config["train"]
    assert isinstance(train, dict)
    train["accumulate_steps"] = 2

    result = run_training(config, smoke_test=True, device=torch.device("cpu"))

    assert result.global_step == 1


def test_amp_overflow_does_not_report_an_optimizer_step(tmp_path: Path) -> None:
    """A lowered GradScaler scale means the optimizer step was skipped."""
    from train import build_model
    from training.trainer import FixedVQTrainer

    class _OverflowingScaler:
        """Minimal enabled-AMP stand-in that simulates an overflow skip."""

        def __init__(self) -> None:
            self.scale_value = 65536.0
            self.step_calls = 0
            self.update_calls = 0

        def step(self, optimizer: torch.optim.Optimizer) -> None:
            del optimizer
            self.step_calls += 1

        def update(self) -> None:
            self.update_calls += 1
            self.scale_value /= 2.0

        def get_scale(self) -> float:
            return self.scale_value

    config = _fixed_vq_config(tmp_path)
    trainer = FixedVQTrainer(config, build_model(config), device=torch.device("cpu"))
    overflow = _OverflowingScaler()
    trainer.amp_enabled = True
    trainer.scaler = overflow  # type: ignore[assignment]

    assert trainer._optimizer_step_succeeded() is False  # type: ignore[attr-defined]
    assert overflow.step_calls == overflow.update_calls == 1


def test_adaptive_epoch_metrics_reduce_large_float16_gate_grids_in_float64() -> None:
    """Large fp16 gate sums remain finite instead of overflowing before conversion."""
    from losses.reconstruction import ReconstructionLossOutput
    from metrics.image_metrics import ImageMetricOutput
    from models.adaptive_cfrvq import AdaptiveCFRVQ, AdaptiveOutput
    from training.trainer import _AdaptiveLossTerms, _AdaptiveMetricAccumulator

    gate_probs = torch.full((1, 1, 512, 512), 0.5, dtype=torch.float16)
    output = AdaptiveOutput(
        reconstruction=torch.zeros(1, 3, 128, 128),
        coarse_indices=torch.zeros(1, 8, 8, dtype=torch.long),
        fine_indices_dense=torch.zeros(1, 16, 16, dtype=torch.long),
        group_mask=torch.ones_like(gate_probs),
        gate_probs=gate_probs,
        token_count=torch.tensor([320], dtype=torch.long),
        commitment_loss=torch.zeros(()),
        coarse_perplexity=torch.ones(()),
        fine_perplexity=torch.ones(()),
    )
    zero = torch.zeros(())
    accumulator = _AdaptiveMetricAccumulator()
    accumulator.update(
        output=output,
        batch_size=1,
        losses=_AdaptiveLossTerms(
            total=zero,
            reconstruction=zero,
            commitment=zero,
            budget=zero,
            hardening=zero,
            tv=zero,
        ),
        reconstruction=ReconstructionLossOutput(
            total=zero,
            l1=zero,
            mse=zero,
            ssim=None,
        ),
        metrics=ImageMetricOutput(
            mse=torch.zeros(1),
            psnr=torch.zeros(1),
            ssim=torch.zeros(1),
            token_count=torch.tensor([256], dtype=torch.long),
        ),
    )

    report = accumulator.as_dict(
        model=AdaptiveCFRVQ(),
        dead_code_usage_threshold=1e-5,
    )
    assert math.isfinite(float(report["gate_probability_mean"]))
    assert math.isfinite(float(report["gate_probability_std"]))
    assert report["gate_probability_mean"] == pytest.approx(0.5)
    assert report["gate_probability_std"] == pytest.approx(0.0)


def test_tail_gradient_accumulation_group_uses_its_actual_batch_count(
    tmp_path: Path,
) -> None:
    """A one-batch tail is not incorrectly divided by a larger accumulation size."""
    from datasets.image_folder import build_dataloaders
    from train import build_model
    from training.trainer import FixedVQTrainer
    from utils.logging import JsonlLogger

    class _RecordingScaler:
        """Use ordinary backward calls while retaining the requested scaled losses."""

        def __init__(self) -> None:
            self.losses: list[torch.Tensor] = []

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            self.losses.append(loss.detach().clone())
            return loss

        def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
            del optimizer

        def step(self, optimizer: torch.optim.Optimizer) -> None:
            optimizer.step()

        def update(self) -> None:
            return None

    config = _training_config_with_manifests(tmp_path)
    data = config["data"]
    train = config["train"]
    assert isinstance(data, dict)
    assert isinstance(train, dict)
    data["batch_size"] = 2  # six train samples become three batches.
    train["accumulate_steps"] = 2
    train["log_interval"] = 10
    seed_everything(train["seed"])
    trainer = FixedVQTrainer(config, build_model(config), device=torch.device("cpu"))
    recorder = _RecordingScaler()
    trainer.scaler = recorder  # type: ignore[assignment]
    trainer._train_log = JsonlLogger(tmp_path / "tail_scaling.jsonl")
    raw_losses: list[torch.Tensor] = []

    def _record_finite_loss(loss: torch.Tensor, **_: object) -> None:
        raw_losses.append(loss.detach().clone())

    trainer._check_finite_or_save_debug = _record_finite_loss  # type: ignore[method-assign]
    trainer._train_epoch(
        build_dataloaders(config)["train"],
        epoch=0,
        global_step=0,
        max_batches=None,
        best_metric=float("inf"),
    )

    assert len(raw_losses) == len(recorder.losses) == 3
    torch.testing.assert_close(recorder.losses[0], raw_losses[0] / 2.0)
    torch.testing.assert_close(recorder.losses[1], raw_losses[1] / 2.0)
    torch.testing.assert_close(recorder.losses[2], raw_losses[2])


def test_resume_preserves_next_epoch_loader_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One epoch plus resume matches a continuous two-epoch CPU training run."""
    from train import run_training
    from training.trainer import FixedVQTrainer
    from utils.checkpoint import load_checkpoint

    continuous_config = _training_config_with_manifests(tmp_path / "continuous")
    continuous_train = continuous_config["train"]
    assert isinstance(continuous_train, dict)
    continuous_train["epochs"] = 2
    continuous = run_training(
        continuous_config,
        smoke_test=True,
        device=torch.device("cpu"),
    )
    continuous_state = load_checkpoint(continuous.last_checkpoint)["model"]

    resumed_config = _training_config_with_manifests(tmp_path / "resumed")
    resumed_train = resumed_config["train"]
    assert isinstance(resumed_train, dict)
    resumed_train["epochs"] = 2
    original_save = FixedVQTrainer._save_epoch_checkpoints

    class _StopAfterFirstCheckpoint(RuntimeError):
        """Simulate process interruption immediately after epoch-zero checkpointing."""

    def _save_then_interrupt(self: FixedVQTrainer, **kwargs: object) -> None:
        original_save(self, **kwargs)  # type: ignore[arg-type]
        if kwargs["epoch"] == 0:
            raise _StopAfterFirstCheckpoint()

    with monkeypatch.context() as patcher:
        patcher.setattr(FixedVQTrainer, "_save_epoch_checkpoints", _save_then_interrupt)
        with pytest.raises(_StopAfterFirstCheckpoint):
            run_training(
                resumed_config,
                smoke_test=True,
                device=torch.device("cpu"),
            )

    resumed_output = Path(str(resumed_config["project"]["output_dir"]))
    resumed = run_training(
        resumed_config,
        resume_path=resumed_output / "checkpoints" / "last.pt",
        smoke_test=True,
        device=torch.device("cpu"),
    )
    resumed_state = load_checkpoint(resumed.last_checkpoint)["model"]

    assert resumed.global_step == continuous.global_step
    assert resumed.completed_epoch == continuous.completed_epoch == 1
    assert resumed_state.keys() == continuous_state.keys()
    for name, value in continuous_state.items():
        torch.testing.assert_close(resumed_state[name], value)


def test_training_reports_epoch_progress_to_the_supplied_console_logger(
    tmp_path: Path,
) -> None:
    """The CLI can route trainer epoch records through its configured logger."""
    import logging

    from train import run_training

    class _CollectingHandler(logging.Handler):
        """Retain formatted log messages without depending on root handlers."""

        def __init__(self) -> None:
            super().__init__()
            self.messages: list[str] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.messages.append(record.getMessage())

    config = _training_config_with_manifests(tmp_path)
    logger = logging.getLogger(f"test.training.{tmp_path.name}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = _CollectingHandler()
    logger.addHandler(handler)
    try:
        run_training(
            config,
            smoke_test=True,
            device=torch.device("cpu"),
            logger=logger,
        )
    finally:
        logger.removeHandler(handler)

    assert any(message.startswith("epoch=0 ") for message in handler.messages)


@pytest.mark.parametrize(
    ("field", "value", "error_path"),
    [
        ("warmup_epochs", 2, "train.warmup_epochs"),
        ("min_learning_rate", 0.001, "train.min_learning_rate"),
    ],
)
def test_training_rejects_invalid_warmup_cosine_bounds(
    tmp_path: Path,
    field: str,
    value: int | float,
    error_path: str,
) -> None:
    """Scheduler controls cannot request an impossible warmup or upward decay."""
    from train import run_training

    config = _training_config_with_manifests(tmp_path)
    train = config["train"]
    assert isinstance(train, dict)
    if field == "warmup_epochs":
        train["epochs"] = 1
    train[field] = value

    with pytest.raises(ValueError, match=re.escape(error_path)):
        run_training(config, smoke_test=True, device=torch.device("cpu"))


def test_adaptive_cpu_smoke_training_writes_standard_checkpoint_artifacts(
    tmp_path: Path,
) -> None:
    """Phased CA-CFRVQ retains standard checkpoint state plus phase snapshot fields."""
    from train import run_training
    from utils.checkpoint import load_checkpoint

    config = _adaptive_training_config(tmp_path)

    result = run_training(config, smoke_test=True, device=torch.device("cpu"))
    checkpoint = load_checkpoint(result.last_checkpoint)

    assert result.global_step >= 1
    assert result.last_checkpoint.is_file()
    assert result.best_checkpoint.is_file()
    assert {"model", "optimizer", "scheduler", "scaler", "epoch", "global_step", "config", "best_metric", "rng_state"}.issubset(checkpoint)
    assert {"phase_name", "epoch_in_phase", "target_rate_current", "lambda_budget_current", "gate_threshold"}.issubset(checkpoint)
    assert "coarse_quantizer.embedding.weight" in checkpoint["model"]
    assert "fine_quantizer.embedding.weight" in checkpoint["model"]
