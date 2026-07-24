"""Training entry points and model registry for supported convolutional VQ models."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import logging
import math
from numbers import Real
from pathlib import Path
from typing import Any, Sequence

import torch

from models.adaptive_cfrvq import AdaptiveCFRVQ
from models.vqvae import FixedVQVAE
from training.trainer import FixedVQTrainer, TrainingResult
from utils.config import load_config
from utils.logging import configure_console_logger
from utils.seed import seed_everything


def _required_model_value(
    model_config: Mapping[str, Any],
    key: str,
    *,
    prefix: str = "model",
) -> Any:
    """Return a required setting while retaining its complete config path."""
    if key not in model_config:
        raise ValueError(f"Missing required configuration field '{prefix}.{key}'")
    return model_config[key]


def _required_positive_int(model_config: Mapping[str, Any], key: str) -> int:
    """Return a non-boolean positive integer model setting."""
    value = _required_model_value(model_config, key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"Configuration field 'model.{key}' must be a positive integer"
        )
    return value


def _required_finite_real(
    model_config: Mapping[str, Any],
    key: str,
    *,
    prefix: str = "model",
) -> float:
    """Return a finite non-boolean real model setting as a float."""
    value = _required_model_value(model_config, key, prefix=prefix)
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
    ):
        raise ValueError(
            f"Configuration field '{prefix}.{key}' must be a finite real number"
        )
    return float(value)


def build_model(config: Mapping[str, Any]) -> FixedVQVAE | AdaptiveCFRVQ:
    """Build a configured fixed or minimal adaptive convolutional VQ-VAE.

    Args:
        config: Loaded configuration mapping containing a ``model`` mapping.

    Returns:
        The configured fixed or CA-CFRVQ VQ-VAE instance.

    Raises:
        ValueError: If ``model.name`` is absent, malformed, or unsupported, or
            if a fixed-model setting is missing.
    """
    model_config = config.get("model") if isinstance(config, Mapping) else None
    if not isinstance(model_config, Mapping):
        raise ValueError("Configuration field 'model' must be a mapping")

    model_name = model_config.get("name")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Configuration field 'model.name' must be a non-empty string")
    if model_name == "fixed_vq":
        return _build_fixed_vq(model_config)
    if model_name == "adaptive_cfrvq":
        return _build_adaptive_cfrvq(model_config, config)
    raise ValueError(
        "Unsupported model.name "
        f"{model_name!r}; supported values are 'fixed_vq' and 'adaptive_cfrvq'"
    )


def _build_fixed_vq(model_config: Mapping[str, Any]) -> FixedVQVAE:
    """Validate and build the pre-existing fixed VQ-VAE configuration branch."""

    embedding_dim = _required_positive_int(model_config, "embedding_dim")
    if embedding_dim % 32 != 0:
        raise ValueError(
            "Configuration field 'model.embedding_dim' must be divisible by 32"
        )
    codebook_size = _required_positive_int(model_config, "codebook_size")
    ema_decay = _required_finite_real(model_config, "ema_decay")
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError(
            "Configuration field 'model.ema_decay' must be in [0, 1)"
        )
    commitment_beta = _required_finite_real(model_config, "commitment_beta")
    if commitment_beta <= 0.0:
        raise ValueError(
            "Configuration field 'model.commitment_beta' must be positive"
        )
    dead_code_threshold = _required_finite_real(
        model_config,
        "dead_code_threshold",
    )
    if dead_code_threshold < 0.0:
        raise ValueError(
            "Configuration field 'model.dead_code_threshold' must be nonnegative"
        )

    return FixedVQVAE(
        embedding_dim=embedding_dim,
        codebook_size=codebook_size,
        ema_decay=ema_decay,
        commitment_beta=commitment_beta,
        dead_code_threshold=dead_code_threshold,
    )


def _build_adaptive_cfrvq(
    model_config: Mapping[str, Any],
    config: Mapping[str, Any],
) -> AdaptiveCFRVQ:
    """Validate and build the minimal CA-CFRVQ model configuration branch."""
    embedding_dim = _required_positive_int(model_config, "embedding_dim")
    if embedding_dim % 32 != 0:
        raise ValueError(
            "Configuration field 'model.embedding_dim' must be divisible by 32"
        )
    coarse_codebook_size = _required_positive_int(model_config, "coarse_codebook_size")
    fine_codebook_size = _required_positive_int(model_config, "fine_codebook_size")
    ema_decay = _required_finite_real(model_config, "ema_decay")
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError("Configuration field 'model.ema_decay' must be in [0, 1)")
    commitment_beta = _required_finite_real(model_config, "commitment_beta")
    if commitment_beta <= 0.0:
        raise ValueError("Configuration field 'model.commitment_beta' must be positive")
    dead_code_threshold = _required_finite_real(model_config, "dead_code_threshold")
    if dead_code_threshold < 0.0:
        raise ValueError(
            "Configuration field 'model.dead_code_threshold' must be nonnegative"
        )
    gate = model_config.get("gate")
    if not isinstance(gate, Mapping):
        raise ValueError("Configuration field 'model.gate' must be a mapping")
    initial_rate = _required_open_gate_probability(gate, "initial_rate")
    temperature = _required_finite_real(gate, "temperature", prefix="model.gate")
    if temperature <= 0.0:
        raise ValueError("Configuration field 'model.gate.temperature' must be positive")
    threshold = _required_gate_probability(gate, "threshold")
    output_weight_std = _optional_positive_gate_real(gate, "output_weight_std", default=1e-3)
    mode = gate.get("mode")
    if not isinstance(mode, str) or mode not in {"coarse", "full", "dynamic", "static"}:
        raise ValueError(
            "Configuration field 'model.gate.mode' must be one of coarse, full, dynamic, static"
        )
    del threshold, mode  # Forward-time controls are read by the trainer.
    dynamic_update_policy = _fine_dynamic_update_policy(config)
    return AdaptiveCFRVQ(
        embedding_dim=embedding_dim,
        coarse_codebook_size=coarse_codebook_size,
        fine_codebook_size=fine_codebook_size,
        ema_decay=ema_decay,
        commitment_beta=commitment_beta,
        dead_code_threshold=dead_code_threshold,
        gate_initial_rate=initial_rate,
        gate_temperature=temperature,
        gate_output_weight_std=output_weight_std,
        fine_dynamic_update_policy=dynamic_update_policy,
    )


def _fine_dynamic_update_policy(config: Mapping[str, Any]) -> str:
    """Read the explicit fine-EMA population used only by dynamic/static runs."""
    quantizer = config.get("quantizer")
    if quantizer is None:
        return "selected_ema"
    if not isinstance(quantizer, Mapping):
        raise ValueError("Configuration field 'quantizer' must be a mapping")
    fine = quantizer.get("fine")
    if fine is None:
        return "selected_ema"
    if not isinstance(fine, Mapping):
        raise ValueError("Configuration field 'quantizer.fine' must be a mapping")
    policy = fine.get("dynamic_update_policy", "selected_ema")
    if policy not in {"selected_ema", "all_candidate_ema", "frozen_fine"}:
        raise ValueError(
            "Configuration field 'quantizer.fine.dynamic_update_policy' must be "
            "one of selected_ema, all_candidate_ema, frozen_fine"
        )
    return policy


def _required_gate_probability(gate: Mapping[str, Any], key: str) -> float:
    """Read one finite gate probability and report its full configuration path."""
    value = _required_finite_real(gate, key, prefix="model.gate")
    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"Configuration field 'model.gate.{key}' must be in [0, 1]"
        )
    return value


def _required_open_gate_probability(gate: Mapping[str, Any], key: str) -> float:
    """Read a gate initialization probability that cannot saturate sigmoid."""
    value = _required_finite_real(gate, key, prefix="model.gate")
    if not 0.0 < value < 1.0:
        raise ValueError(
            f"Configuration field 'model.gate.{key}' must be strictly between 0 and 1"
        )
    return value


def _optional_positive_gate_real(
    gate: Mapping[str, Any],
    key: str,
    *,
    default: float,
) -> float:
    """Read one optional positive gate initialization setting with a full key path."""
    if key not in gate:
        return default
    value = _required_finite_real(gate, key, prefix="model.gate")
    if value <= 0.0:
        raise ValueError(f"Configuration field 'model.gate.{key}' must be positive")
    return value


def run_training(
    config: Mapping[str, Any],
    *,
    resume_path: str | Path | None = None,
    init_checkpoint_path: str | Path | None = None,
    smoke_test: bool = False,
    device: torch.device | str | None = None,
    logger: logging.Logger | None = None,
) -> TrainingResult:
    """Seed, build, and train the configured convolutional VQ model.

    Args:
        config: Loaded configuration mapping for the fixed baseline.
        resume_path: Optional checkpoint that restores optimizer and phase state.
        init_checkpoint_path: Optional compatible checkpoint that initializes only
            model/EMA weights while leaving optimizer and phase state fresh.
        smoke_test: Limit train and validation to two batches each.
        device: Optional device accepted by :class:`torch.device`.
        logger: Optional console logger used for epoch progress records.

    Returns:
        A summary containing checkpoint artifact paths and the final step count.

    Raises:
        ValueError: If the model or training configuration is invalid.
        FileNotFoundError: If a requested resume checkpoint does not exist.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    train_config = config.get("train")
    if not isinstance(train_config, Mapping):
        raise ValueError("Configuration field 'train' must be a mapping")
    seed = train_config.get("seed")
    if type(seed) is not int or seed < 0:
        raise ValueError("Configuration field 'train.seed' must be a non-negative integer")

    # Seed before model construction: model parameter initialization is then part
    # of the same reproducible state as dataloader construction and training.
    seed_everything(seed)
    model = build_model(config)
    trainer = FixedVQTrainer(config, model, device=device, logger=logger)
    return trainer.fit(
        resume_path=resume_path,
        init_checkpoint_path=init_checkpoint_path,
        smoke_test=smoke_test,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the VQ training command without importing optional tooling."""
    parser = argparse.ArgumentParser(
        description=(
            "Train a configured convolutional VQ model, including three-phase "
            "adaptive training"
        )
    )
    parser.add_argument("--config", required=True, help="Path to a YAML configuration")
    parser.add_argument("--resume", help="Optional compatible checkpoint to resume")
    parser.add_argument(
        "--init-checkpoint",
        help="Optional compatible checkpoint for weights-only initialization",
    )
    parser.add_argument("--device", help="Optional torch device such as cpu or cuda")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Limit training and validation to two batches each",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        metavar="KEY=VALUE",
        help="Optional nested configuration overrides",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the VQ training CLI and report artifact paths through logging."""
    args = _parse_args(argv)
    logger = configure_console_logger("dynamic_discrete_compression.train")
    config = load_config(args.config, overrides=args.overrides)
    result = run_training(
        config,
        resume_path=args.resume,
        init_checkpoint_path=args.init_checkpoint,
        smoke_test=args.smoke_test,
        device=args.device,
        logger=logger,
    )
    logger.info(
        "Finished %s training at epoch %d, step %d; last checkpoint: %s",
        config["model"]["name"],
        result.completed_epoch,
        result.global_step,
        result.last_checkpoint,
    )
    return 0


__all__ = ["build_model", "run_training"]


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI
    raise SystemExit(main())
