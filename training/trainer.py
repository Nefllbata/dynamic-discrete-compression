"""Reusable fixed and minimal adaptive VQ training orchestration.

This module deliberately knows nothing about command-line parsing.  It keeps
the training state serializable while sharing reconstruction-loss and artifact
logic between the fixed baseline and CA-CFRVQ.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import logging
import math
from numbers import Real
from pathlib import Path
import shutil
import subprocess
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from datasets.image_folder import build_dataloaders
from datasets.codebook_init_loader import build_codebook_init_loader
from inference.profile import canonical_inference_context
from losses.budget import budget_terms
from losses.reconstruction import ReconstructionLossOutput, reconstruction_loss
from metrics.image_metrics import (
    ImageMetricOutput,
    dead_code_fraction,
    image_metrics,
)
from metrics.token_metrics import deterministic_static_mask, ema_usage, token_metrics
from models.adaptive_cfrvq import AdaptiveCFRVQ, AdaptiveOutput
from models.vqvae import FixedVQOutput, FixedVQVAE
from quantizers.codebook_initialization import deterministic_reservoir, run_deterministic_kmeans
from quantizers.ema_vq import RecyclingEvent
from training.checkpoint_selection import DynamicCheckpointSelector
from training.phase_schedule import PhaseSchedule, PhaseState
from utils.checkpoint import (
    load_checkpoint,
    restore_training_state,
    save_checkpoint,
    validate_checkpoint_compatibility,
)
from utils.checkpoint_contract import checkpoint_stage_filename
from utils.config import save_resolved_config
from utils.logging import JsonlLogger, save_reconstruction_grid


_FIXED_TOKEN_COUNT = 256
_ADAPTIVE_GATE_MODES = frozenset({"coarse", "full", "dynamic", "static"})


@dataclass(frozen=True)
class TrainingResult:
    """Artifacts and state at the end of one supported VQ training invocation."""

    output_dir: Path
    last_checkpoint: Path
    best_checkpoint: Path
    completed_epoch: int
    global_step: int
    best_metric: float


@dataclass(frozen=True)
class _TrainingSettings:
    """Validated training controls read from a loaded configuration."""

    output_dir: Path
    epochs: int
    learning_rate: float
    betas: tuple[float, float]
    weight_decay: float
    warmup_epochs: int
    min_learning_rate: float
    gradient_clip_norm: float
    accumulate_steps: int
    log_interval: int
    max_reconstructions: int
    amp_requested: bool
    ssim_weight: float
    dead_code_usage_threshold: float


@dataclass(frozen=True)
class _AdaptiveLossTerms:
    """The complete adaptive objective with its already weighted additions."""

    total: torch.Tensor
    reconstruction: torch.Tensor
    commitment: torch.Tensor
    budget: torch.Tensor
    hardening: torch.Tensor
    tv: torch.Tensor


@dataclass(frozen=True)
class _FineInitializationSettings:
    """Validated train-only controls for deterministic fine VQ seeding."""

    mode: str
    sample_count: int
    max_images: int
    kmeans_iterations: int
    kmeans_chunk_size: int
    seed: int
    deterministic: bool
    centers_path: Path | None


@dataclass(frozen=True)
class _FineRecyclingSettings:
    """Validated, opt-in constraints for post-step full-phase revival."""

    enabled: bool
    phases: tuple[str, ...]
    start_step: int
    interval_steps: int
    ema_count_threshold: float
    max_fraction_per_event: float
    candidate_pool_multiplier: int
    revived_cluster_size: float
    seed: int


class WarmupCosineScheduler:
    """Small state-dict-friendly epoch scheduler with linear warmup and cosine decay."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        epochs: int,
        warmup_epochs: int,
        min_learning_rate: float,
    ) -> None:
        """Initialize the current epoch's learning rate from optimizer base rates."""
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if warmup_epochs < 0:
            raise ValueError("warmup_epochs must be non-negative")
        if min_learning_rate < 0.0:
            raise ValueError("min_learning_rate must be non-negative")
        self.optimizer = optimizer
        self.epochs = epochs
        self.warmup_epochs = warmup_epochs
        self.min_learning_rate = min_learning_rate
        self.base_lrs = tuple(float(group["lr"]) for group in optimizer.param_groups)
        self.last_epoch = 0
        self._last_lrs = self._lrs_for_epoch(self.last_epoch)
        self._apply_lrs(self._last_lrs)

    def _lrs_for_epoch(self, epoch: int) -> tuple[float, ...]:
        """Return scheduled learning rates for zero-based ``epoch``."""
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            scale = float(epoch + 1) / float(self.warmup_epochs)
            return tuple(base_lr * scale for base_lr in self.base_lrs)

        decay_epochs = self.epochs - self.warmup_epochs
        if decay_epochs <= 0:
            return self.base_lrs
        if decay_epochs == 1:
            progress = 1.0
        else:
            progress = min(
                1.0,
                max(
                    0.0,
                    float(epoch - self.warmup_epochs) / float(decay_epochs - 1),
                ),
            )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return tuple(
            self.min_learning_rate + (base_lr - self.min_learning_rate) * cosine
            for base_lr in self.base_lrs
        )

    def _apply_lrs(self, learning_rates: Sequence[float]) -> None:
        """Apply one rate per optimizer parameter group."""
        if len(learning_rates) != len(self.optimizer.param_groups):
            raise ValueError("scheduler learning-rate count does not match optimizer")
        for group, learning_rate in zip(self.optimizer.param_groups, learning_rates):
            group["lr"] = float(learning_rate)

    def step(self) -> None:
        """Advance to the next epoch's scheduled learning rate."""
        self.last_epoch += 1
        self._last_lrs = self._lrs_for_epoch(self.last_epoch)
        self._apply_lrs(self._last_lrs)

    def state_dict(self) -> dict[str, object]:
        """Return the complete scheduler state used by checkpoints."""
        return {
            "epochs": self.epochs,
            "warmup_epochs": self.warmup_epochs,
            "min_learning_rate": self.min_learning_rate,
            "base_lrs": self.base_lrs,
            "last_epoch": self.last_epoch,
            "last_lrs": self._last_lrs,
        }

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        """Restore a scheduler state after optimizer state has been restored."""
        if not isinstance(state_dict, Mapping):
            raise ValueError("scheduler state must be a mapping")
        expected = {
            "epochs": self.epochs,
            "warmup_epochs": self.warmup_epochs,
            "min_learning_rate": self.min_learning_rate,
            "base_lrs": self.base_lrs,
        }
        for key, value in expected.items():
            if state_dict.get(key) != value:
                raise ValueError(f"scheduler state is incompatible at '{key}'")
        last_epoch = state_dict.get("last_epoch")
        last_lrs = state_dict.get("last_lrs")
        if type(last_epoch) is not int or last_epoch < 0:
            raise ValueError("scheduler state field 'last_epoch' must be non-negative int")
        if not isinstance(last_lrs, (tuple, list)) or len(last_lrs) != len(self.base_lrs):
            raise ValueError("scheduler state field 'last_lrs' is invalid")
        parsed_lrs: tuple[float, ...] = tuple(
            _finite_nonnegative_float(value, "scheduler.last_lrs") for value in last_lrs
        )
        self.last_epoch = last_epoch
        self._last_lrs = parsed_lrs
        self._apply_lrs(parsed_lrs)

    def get_last_lr(self) -> list[float]:
        """Match the common PyTorch scheduler accessor."""
        return list(self._last_lrs)


class _MetricAccumulator:
    """Sample-weighted metric aggregation for one train or validation epoch."""

    def __init__(self) -> None:
        self._sample_count = 0
        self._totals: dict[str, float] = {
            "total": 0.0,
            "l1": 0.0,
            "mse": 0.0,
            "psnr": 0.0,
            "ssim": 0.0,
            "commitment": 0.0,
            "perplexity": 0.0,
        }
        self._usage_sum: torch.Tensor | None = None
        self._token_count_sum = 0.0

    def update(
        self,
        *,
        batch_size: int,
        total: torch.Tensor,
        reconstruction: ReconstructionLossOutput,
        metrics: ImageMetricOutput,
        commitment_loss: torch.Tensor,
        perplexity: torch.Tensor,
        usage: torch.Tensor | None,
        token_count: torch.Tensor,
    ) -> None:
        """Add scalar output statistics from one nonempty batch."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive while aggregating metrics")
        scalar_values = {
            "total": total,
            "l1": reconstruction.l1,
            "mse": metrics.mse.mean(),
            "psnr": metrics.psnr.mean(),
            "ssim": metrics.ssim.mean(),
            "commitment": commitment_loss,
            "perplexity": perplexity,
        }
        for name, value in scalar_values.items():
            self._totals[name] += float(value.detach().float().item()) * batch_size

        if usage is not None:
            batch_usage = usage.detach().to(device="cpu", dtype=torch.float64)
            if self._usage_sum is None:
                self._usage_sum = torch.zeros_like(batch_usage)
            if self._usage_sum.shape != batch_usage.shape:
                raise ValueError("codebook usage shape changed within an epoch")
            self._usage_sum.add_(batch_usage * batch_size)
        if token_count.ndim != 1 or token_count.shape[0] != batch_size:
            raise ValueError("token_count must have one value per batch item")
        if not torch.isfinite(token_count.detach().float()).all():
            raise ValueError("token_count must contain finite values")
        self._token_count_sum += float(token_count.detach().float().sum().item())
        self._sample_count += batch_size

    def as_dict(
        self,
        *,
        dead_code_usage_threshold: float,
    ) -> dict[str, float | int | None]:
        """Return an epoch report after at least one batch was observed."""
        if self._sample_count == 0:
            raise ValueError("cannot report metrics for an empty data split")
        report: dict[str, float | int | None] = {
            name: value / self._sample_count for name, value in self._totals.items()
        }
        if self._usage_sum is None:
            report["dead_code_fraction"] = None
        else:
            averaged_usage = self._usage_sum / self._sample_count
            report["dead_code_fraction"] = float(
                dead_code_fraction(
                    averaged_usage,
                    threshold=dead_code_usage_threshold,
                ).item()
            )
        mean_token_count = self._token_count_sum / self._sample_count
        report["token_count"] = (
            int(mean_token_count)
            if float(mean_token_count).is_integer()
            else mean_token_count
        )
        report["loss"] = report["total"]
        return report


class _AdaptiveMetricAccumulator:
    """Aggregate adaptive losses, gates, and observed tokens for one epoch."""

    def __init__(self) -> None:
        self._sample_count = 0
        self._group_count = 0
        self._totals: dict[str, float] = {
            "total_loss": 0.0,
            "reconstruction_loss": 0.0,
            "commitment_loss": 0.0,
            "budget_loss": 0.0,
            "hardening_loss": 0.0,
            "tv_loss": 0.0,
            "l1": 0.0,
            "mse": 0.0,
            "psnr": 0.0,
            "ssim": 0.0,
            "coarse_perplexity": 0.0,
            "fine_perplexity": 0.0,
            "all_zero_mask_fraction": 0.0,
            "all_one_mask_fraction": 0.0,
        }
        self._gate_sum = 0.0
        self._gate_square_sum = 0.0
        self._hard_sum = 0.0
        self._gate_entropy_sum = 0.0
        self._gate_logit_sum = 0.0
        self._gate_logit_square_sum = 0.0
        self._gate_probability_values: list[torch.Tensor] = []
        self._token_counts: list[torch.Tensor] = []
        self._gradient_sums = {
            "gate_parameter_grad_norm": 0.0,
            "coarse_upsampler_grad_norm": 0.0,
            "fine_path_grad_norm": 0.0,
        }
        self._gradient_count = 0
        self._fine_selected_counts: torch.Tensor | None = None
        self._fine_candidate_counts: torch.Tensor | None = None

    def update(
        self,
        *,
        output: AdaptiveOutput,
        batch_size: int,
        losses: _AdaptiveLossTerms,
        reconstruction: ReconstructionLossOutput,
        metrics: ImageMetricOutput,
        model: AdaptiveCFRVQ | None = None,
        gradient_diagnostics: Mapping[str, float] | None = None,
    ) -> None:
        """Record one batch using its actual hard groups and token totals."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive while aggregating metrics")
        gate_metrics = token_metrics(
            output.token_count.detach(),
            output.group_mask.detach(),
            output.gate_probs.detach(),
        )
        scalar_values = {
            "total_loss": losses.total,
            "reconstruction_loss": losses.reconstruction,
            "commitment_loss": losses.commitment,
            "budget_loss": losses.budget,
            "hardening_loss": losses.hardening,
            "tv_loss": losses.tv,
            "l1": reconstruction.l1,
            "mse": metrics.mse.mean(),
            "psnr": metrics.psnr.mean(),
            "ssim": metrics.ssim.mean(),
            "coarse_perplexity": output.coarse_perplexity,
            "fine_perplexity": output.fine_perplexity,
            "all_zero_mask_fraction": gate_metrics.all_zero_mask_fraction,
            "all_one_mask_fraction": gate_metrics.all_one_mask_fraction,
        }
        for name, value in scalar_values.items():
            self._totals[name] += float(value.detach().float().item()) * batch_size

        group_count = output.gate_probs.numel()
        if group_count <= 0:
            raise ValueError("adaptive gate probabilities must not be empty")
        gate_probs = output.gate_probs.detach().to(dtype=torch.float64)
        gate_logits = torch.logit(gate_probs.clamp(min=1e-6, max=1.0 - 1e-6))
        self._group_count += group_count
        self._gate_sum += float(gate_probs.sum().item())
        self._gate_square_sum += float(gate_probs.square().sum().item())
        self._gate_logit_sum += float(gate_logits.sum().item())
        self._gate_logit_square_sum += float(gate_logits.square().sum().item())
        self._gate_probability_values.append(gate_probs.to(device="cpu"))
        self._hard_sum += float(
            gate_metrics.hard_rate.detach().float().item() * group_count
        )
        self._gate_entropy_sum += float(
            gate_metrics.gate_probability_entropy.detach().float().item() * group_count
        )
        self._token_counts.append(output.token_count.detach().to(device="cpu", dtype=torch.float64))
        if model is not None:
            selected_counts, candidate_counts = model.latest_fine_assignment_counts()
            selected_counts = selected_counts.detach().to(device="cpu", dtype=torch.long)
            candidate_counts = candidate_counts.detach().to(device="cpu", dtype=torch.long)
            if self._fine_selected_counts is None:
                self._fine_selected_counts = torch.zeros_like(selected_counts)
                self._fine_candidate_counts = torch.zeros_like(candidate_counts)
            if (
                self._fine_selected_counts.shape != selected_counts.shape
                or self._fine_candidate_counts is None
                or self._fine_candidate_counts.shape != candidate_counts.shape
            ):
                raise ValueError("fine codebook size changed within one adaptive epoch")
            self._fine_selected_counts.add_(selected_counts)
            self._fine_candidate_counts.add_(candidate_counts)
        if gradient_diagnostics is not None:
            for name in self._gradient_sums:
                value = gradient_diagnostics.get(name)
                if value is None or not math.isfinite(value):
                    raise FloatingPointError(f"{name} must be finite before logging")
                self._gradient_sums[name] += value
            self._gradient_count += 1
        self._sample_count += batch_size

    def as_dict(
        self,
        *,
        model: AdaptiveCFRVQ,
        dead_code_usage_threshold: float,
    ) -> dict[str, float | int | None]:
        """Return sample/group-weighted scalar diagnostics and epoch-wide percentiles."""
        if self._sample_count == 0 or self._group_count == 0 or not self._token_counts:
            raise ValueError("cannot report metrics for an empty adaptive data split")
        report: dict[str, float | int | None] = {
            name: value / self._sample_count for name, value in self._totals.items()
        }
        token_values = torch.cat(self._token_counts)
        gate_probability_values = torch.cat(self._gate_probability_values)
        token_quantiles = torch.quantile(
            token_values,
            torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], dtype=token_values.dtype),
        )
        gate_mean = self._gate_sum / self._group_count
        gate_variance = max(0.0, self._gate_square_sum / self._group_count - gate_mean**2)
        gate_logit_mean = self._gate_logit_sum / self._group_count
        gate_logit_variance = max(
            0.0,
            self._gate_logit_square_sum / self._group_count - gate_logit_mean**2,
        )
        gate_probability_quantiles = torch.quantile(
            gate_probability_values,
            torch.tensor(
                [0.01, 0.50, 0.99], dtype=gate_probability_values.dtype
            ),
        )
        report.update(
            {
                "soft_rate": gate_mean,
                "hard_rate": self._hard_sum / self._group_count,
                "avg_tokens": float(token_values.mean().item()),
                "min_tokens": float(token_values.min().item()),
                "max_tokens": float(token_values.max().item()),
                "std_tokens": float(token_values.std(unbiased=False).item()),
                "p10_tokens": float(token_quantiles[0].item()),
                "p25_tokens": float(token_quantiles[1].item()),
                "p50_tokens": float(token_quantiles[2].item()),
                "p75_tokens": float(token_quantiles[3].item()),
                "p90_tokens": float(token_quantiles[4].item()),
                "gate_probability_mean": gate_mean,
                "gate_probability_std": math.sqrt(gate_variance),
                "gate_probability_entropy": self._gate_entropy_sum / self._group_count,
                "gate_probability_min": float(gate_probability_values.min().item()),
                "gate_probability_max": float(gate_probability_values.max().item()),
                "gate_probability_p01": float(gate_probability_quantiles[0].item()),
                "gate_probability_p50": float(gate_probability_quantiles[1].item()),
                "gate_probability_p99": float(gate_probability_quantiles[2].item()),
                "gate_logit_mean": gate_logit_mean,
                "gate_logit_std": math.sqrt(gate_logit_variance),
                "coarse_dead_code_fraction": _ema_dead_code_fraction(
                    model.coarse_quantizer.ema_cluster_size,
                    threshold=dead_code_usage_threshold,
                ),
                "fine_dead_code_fraction": _ema_dead_code_fraction(
                    model.fine_quantizer.ema_cluster_size,
                    threshold=dead_code_usage_threshold,
                ),
            }
        )
        report["total"] = report["total_loss"]
        report["loss"] = report["total_loss"]
        report["commitment"] = report["commitment_loss"]
        report["perplexity"] = 0.5 * (
            self._totals["coarse_perplexity"] / self._sample_count
            + self._totals["fine_perplexity"] / self._sample_count
        )
        report["token_count"] = report["avg_tokens"]
        if self._fine_selected_counts is not None and self._fine_candidate_counts is not None:
            report.update(
                {
                    "fine_selected_active_code_count": int((self._fine_selected_counts > 0).sum().item()),
                    "fine_all_candidate_active_code_count": int((self._fine_candidate_counts > 0).sum().item()),
                    "fine_selected_aggregate_perplexity": _counts_perplexity(self._fine_selected_counts),
                    "fine_all_candidate_aggregate_perplexity": _counts_perplexity(self._fine_candidate_counts),
                    "fine_selected_zero_count_dead_fraction": float((self._fine_selected_counts == 0).float().mean().item()),
                    "fine_all_candidate_zero_count_dead_fraction": float((self._fine_candidate_counts == 0).float().mean().item()),
                }
            )
        for name, value in self._gradient_sums.items():
            report[name] = (
                None if self._gradient_count == 0 else value / self._gradient_count
            )
        return report


def _ema_dead_code_fraction(
    ema_cluster_size: torch.Tensor,
    *,
    threshold: float,
) -> float | None:
    """Safely turn a quantizer's EMA counts into a dead-code diagnostic."""
    try:
        return float(dead_code_fraction(ema_usage(ema_cluster_size), threshold).item())
    except ValueError:
        return None


def _counts_perplexity(counts: torch.Tensor) -> float:
    """Return empirical perplexity from whole-epoch assignment counts."""
    total = int(counts.sum().item())
    if total == 0:
        return 0.0
    probabilities = counts[counts > 0].to(dtype=torch.float64) / total
    return float(torch.exp(-(probabilities * probabilities.log()).sum()).item())


def _gate_probability_diagnostics(gate_probs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute gate distribution diagnostics from an already-produced forward output."""
    if gate_probs.numel() == 0:
        raise ValueError("gate_probs must not be empty for diagnostics")
    probabilities = gate_probs.detach().float()
    logits = torch.logit(probabilities.clamp(min=1e-6, max=1.0 - 1e-6))
    quantiles = torch.quantile(
        probabilities.reshape(-1),
        torch.tensor([0.01, 0.50, 0.99], device=probabilities.device),
    )
    return {
        "gate_probability_min": probabilities.min(),
        "gate_probability_max": probabilities.max(),
        "gate_probability_p01": quantiles[0],
        "gate_probability_p50": quantiles[1],
        "gate_probability_p99": quantiles[2],
        "gate_logit_mean": logits.mean(),
        "gate_logit_std": logits.std(unbiased=False),
    }


def _adaptive_gradient_norms(
    model: FixedVQVAE | AdaptiveCFRVQ,
) -> dict[str, float]:
    """Return pre-clip L2 norms for the adaptive paths without another forward."""
    if not isinstance(model, AdaptiveCFRVQ):
        return {}
    return {
        "gate_parameter_grad_norm": _parameter_gradient_norm(model.gate),
        "coarse_upsampler_grad_norm": _parameter_gradient_norm(model.coarse_upsampler),
        # The fine path has no learned VQ codebook gradients under EMA; its
        # trainable residual producer is the shared fine encoder.
        "fine_path_grad_norm": _parameter_gradient_norm(model.encoder),
    }


def _parameter_gradient_norm(module: torch.nn.Module) -> float:
    """Return a finite L2 norm over available parameter gradients, or zero."""
    squared_norm = 0.0
    for parameter in module.parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        if not torch.isfinite(gradient).all():
            return float("nan")
        squared_norm += float(gradient.detach().float().square().sum().item())
    return math.sqrt(squared_norm)


_ADAPTIVE_ROOT_METRIC_FIELDS = (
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
)


def _adaptive_root_metrics(metrics: Mapping[str, object]) -> dict[str, object]:
    """Select the required root-level adaptive diagnostics from validation metrics."""
    missing = [field for field in _ADAPTIVE_ROOT_METRIC_FIELDS if field not in metrics]
    if missing:
        raise ValueError("adaptive epoch metrics are missing: " + ", ".join(missing))
    return {field: metrics[field] for field in _ADAPTIVE_ROOT_METRIC_FIELDS}


def _report_float(report: Mapping[str, object], field: str) -> float:
    """Read a required numeric epoch-report value with a contextual error."""
    value = report.get(field)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"epoch report field '{field}' must be a real number")
    return float(value)


class FixedVQTrainer:
    """Train a fixed or minimal adaptive VQ model with durable artifacts.

    The historic public class name is retained for source compatibility.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        model: FixedVQVAE | AdaptiveCFRVQ,
        *,
        device: torch.device | str | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        """Build optimizer, scheduler, and AMP state for a supported VQ model.

        The caller is responsible for applying the configured random seed before
        constructing ``model``.  That ordering makes model initialization and a
        fresh training invocation reproducible.
        """
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping")
        if not isinstance(model, (FixedVQVAE, AdaptiveCFRVQ)):
            raise TypeError("model must be a FixedVQVAE or AdaptiveCFRVQ")
        self.config: Mapping[str, Any] = config
        self.settings = _read_training_settings(config)
        self.device = _resolve_device(device)
        self.model = model.to(self.device)
        self._phase_schedule: PhaseSchedule | None = None
        self._adaptive_static_stage = False
        self._adaptive_budget: Mapping[str, Any] | None = None
        self._dynamic_checkpoint_selector: DynamicCheckpointSelector | None = None
        self._adaptive_lambda_hard = 0.0
        self._adaptive_lambda_tv = 0.0
        self._reinitialize_gate_on_init = _read_reinitialize_gate_on_init(
            config,
            self.model,
        )
        self._gate_reinitialized_on_init = False
        self._fine_initialization = _read_fine_initialization_settings(config, self.model)
        self._fine_recycling = _read_fine_recycling_settings(config, self.model)
        self._checkpoint_source_phase: str | None = None
        self._initialization_checkpoint_path: Path | None = None
        self._fine_reference_embedding: torch.Tensor | None = None
        self._resume_from_full_start = False
        (
            self._adaptive_gate_mode,
            self._adaptive_gate_threshold,
            self._adaptive_static_mask,
        ) = _read_adaptive_gate_controls(config, self.model)
        if isinstance(self.model, AdaptiveCFRVQ):
            if self._adaptive_gate_mode == "static":
                self._adaptive_static_stage = True
            else:
                train_config = _require_mapping(config, "train", "train")
                budget_config = _require_mapping(config, "budget", "budget")
                self._phase_schedule = PhaseSchedule.from_config(train_config, budget_config)
                self._adaptive_budget = budget_config
                self._adaptive_lambda_hard = _finite_nonnegative_float(
                    budget_config.get("lambda_hard"), "budget.lambda_hard"
                )
                self._adaptive_lambda_tv = _finite_nonnegative_float(
                    budget_config.get("lambda_tv"), "budget.lambda_tv"
                )
                self._dynamic_checkpoint_selector = _build_dynamic_checkpoint_selector(
                    config,
                    self._phase_schedule,
                )
        self.logger = logger if logger is not None else logging.getLogger(__name__)

        parameters = [
            parameter for parameter in self.model.parameters() if parameter.requires_grad
        ]
        if not parameters:
            raise ValueError("VQ model has no trainable parameters")
        self.optimizer = torch.optim.AdamW(
            parameters,
            lr=self.settings.learning_rate,
            betas=self.settings.betas,
            weight_decay=self.settings.weight_decay,
        )
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            epochs=self.settings.epochs,
            warmup_epochs=self.settings.warmup_epochs,
            min_learning_rate=self.settings.min_learning_rate,
        )
        self.amp_enabled = (
            self.settings.amp_requested
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        )
        self.scaler = _make_grad_scaler(self.amp_enabled)
        self._train_log: JsonlLogger | None = None
        self._epoch_log: JsonlLogger | None = None
        self._recycling_log: JsonlLogger | None = None

    def fit(
        self,
        *,
        resume_path: str | Path | None = None,
        init_checkpoint_path: str | Path | None = None,
        smoke_test: bool = False,
    ) -> TrainingResult:
        """Run configured training epochs and return checkpoint artifact paths.

        ``smoke_test`` limits both training and validation to two batches while
        preserving the same optimizer, checkpoint, and logging pathways.
        """
        resolved_resume = _resolve_resume_path(resume_path)
        resolved_init = _resolve_init_checkpoint_path(init_checkpoint_path)
        if resolved_resume is not None and resolved_init is not None:
            raise ValueError("resume_path and init_checkpoint_path cannot be combined")
        self._prepare_output_directory(resuming=resolved_resume is not None)
        save_resolved_config(self.config, self.settings.output_dir / "resolved_config.yaml")
        loaders = build_dataloaders(dict(self.config))
        self._validate_loaders(loaders)
        self._train_log = JsonlLogger(self.settings.output_dir / "logs" / "train.jsonl")
        self._epoch_log = JsonlLogger(self.settings.output_dir / "logs" / "epochs.jsonl")
        self._recycling_log = JsonlLogger(
            self.settings.output_dir / "logs" / "codebook_recycling.jsonl"
        )

        start_epoch = 0
        global_step = 0
        best_metric = float("inf")
        if resolved_init is not None:
            self._initialize_model_from_checkpoint(resolved_init)
        if resolved_resume is not None:
            # Keep the serialized optimizer and RNG payload on CPU during load;
            # ``load_state_dict`` moves only the needed model/optimizer tensors to
            # the selected device and avoids a needless GPU peak at resume time.
            checkpoint = load_checkpoint(resolved_resume, map_location="cpu")
            if isinstance(self.model, AdaptiveCFRVQ):
                self._validate_adaptive_resume(checkpoint)
            completed_epoch, global_step, best_metric = restore_training_state(
                checkpoint,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                current_config=self.config,
            )
            saved_loader_state = checkpoint.get("dataloader")
            if not isinstance(saved_loader_state, Mapping):
                raise ValueError(
                    "Resume checkpoint is missing reproducible dataloader state; "
                    "start a new run or resume from a checkpoint created by this trainer"
                )
            _restore_dataloader_state(loaders, saved_loader_state)
            self._restore_checkpoint_metadata(checkpoint)
            self._checkpoint_source_phase = checkpoint.get("phase_name") if isinstance(
                checkpoint.get("phase_name"), str
            ) else None
            lifecycle = checkpoint.get("metadata", {}).get("codebook_lifecycle", {}) if isinstance(
                checkpoint.get("metadata"), Mapping
            ) else {}
            self._resume_from_full_start = bool(
                isinstance(lifecycle, Mapping) and lifecycle.get("full_start_initialized") is True
            )
            start_epoch = completed_epoch if self._resume_from_full_start else completed_epoch + 1
            self.logger.info(
                "Resumed %s training from epoch %d at optimizer step %d",
                self.config["model"]["name"],
                completed_epoch,
                global_step,
            )

        max_batches = 2 if smoke_test else None
        completed_epoch = start_epoch - 1
        for epoch in range(start_epoch, self.settings.epochs):
            phase_state = self._phase_state_for_epoch(epoch)
            self._maybe_initialize_fine_codebook(
                phase_state=phase_state,
                epoch=epoch,
                global_step=global_step,
                loaders=loaders,
            )
            self._set_adaptive_gate_trainability(phase_state)
            train_metrics, global_step = self._train_epoch(
                loaders["train"],
                epoch=epoch,
                global_step=global_step,
                max_batches=max_batches,
                best_metric=best_metric,
                phase_state=phase_state,
            )
            val_metrics, validation_images = self._validate_epoch(
                loaders["val"],
                epoch=epoch,
                global_step=global_step,
                max_batches=max_batches,
                best_metric=best_metric,
                phase_state=phase_state,
            )
            if isinstance(self.model, AdaptiveCFRVQ) and self._fine_reference_embedding is not None:
                drift = float(
                    (
                        self.model.fine_quantizer.embedding.weight.detach().float()
                        - self._fine_reference_embedding
                    )
                    .norm(dim=1)
                    .mean()
                    .item()
                )
                train_metrics["fine_codebook_drift_l2"] = drift
                val_metrics["fine_codebook_drift_l2"] = drift
            if phase_state is not None:
                phase_metrics = self._phase_log_fields(phase_state)
                train_metrics.update(phase_metrics)
                val_metrics.update(phase_metrics)
            learning_rate = float(self.optimizer.param_groups[0]["lr"])
            self._write_validation_reconstruction(epoch, validation_images)
            self.scheduler.step()

            validation_total = _report_float(val_metrics, "total")
            is_best = validation_total < best_metric
            if is_best:
                best_metric = validation_total
            is_budget_best = False
            if self._dynamic_checkpoint_selector is not None:
                if phase_state is None:  # pragma: no cover - constructor guards this.
                    raise RuntimeError("dynamic checkpoint selection requires a phase state")
                is_budget_best = self._dynamic_checkpoint_selector.consider(
                    epoch=epoch,
                    phase_state=phase_state,
                    validation=val_metrics,
                )
            completed_epoch = epoch
            self._save_epoch_checkpoints(
                epoch=epoch,
                global_step=global_step,
                best_metric=best_metric,
                is_best=(is_best and self._dynamic_checkpoint_selector is None),
                is_budget_best=is_budget_best,
                loaders=loaders,
                phase_state=phase_state,
            )
            if self._dynamic_checkpoint_selector is not None:
                selection_record = self._dynamic_checkpoint_selector.selection_record()
                if selection_record is not None:
                    self._dynamic_checkpoint_selector.write_selection(
                        self.settings.output_dir
                        / "checkpoints"
                        / "checkpoint_selection.json"
                    )
            assert self._epoch_log is not None
            epoch_record: dict[str, object] = {
                "epoch": epoch,
                "global_step": global_step,
                "learning_rate": learning_rate,
                "train": train_metrics,
                "val": val_metrics,
            }
            if phase_state is not None:
                epoch_record.update(self._phase_log_fields(phase_state))
                epoch_record.update(_adaptive_root_metrics(val_metrics))
            self._epoch_log.write(epoch_record)
            self.logger.info(
                "epoch=%d train_total=%.6f val_total=%.6f lr=%.6g",
                epoch,
                _report_float(train_metrics, "total"),
                validation_total,
                learning_rate,
            )

        checkpoint_dir = self.settings.output_dir / "checkpoints"
        best_checkpoint = (
            checkpoint_dir / "best_budget.pt"
            if self._dynamic_checkpoint_selector is not None
            else checkpoint_dir / "best.pt"
        )
        return TrainingResult(
            output_dir=self.settings.output_dir,
            last_checkpoint=checkpoint_dir / "last.pt",
            best_checkpoint=best_checkpoint,
            completed_epoch=completed_epoch,
            global_step=global_step,
            best_metric=best_metric,
        )

    def _train_epoch(
        self,
        loader: DataLoader[Any],
        *,
        epoch: int,
        global_step: int,
        max_batches: int | None,
        best_metric: float,
        phase_state: PhaseState | None = None,
    ) -> tuple[dict[str, object], int]:
        """Run one gradient-producing epoch and aggregate its metrics."""
        active_phase_state = phase_state or self._phase_state_for_epoch(epoch)
        self._set_adaptive_gate_trainability(active_phase_state)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        accumulator: _MetricAccumulator | _AdaptiveMetricAccumulator
        accumulator = (
            _AdaptiveMetricAccumulator()
            if isinstance(self.model, AdaptiveCFRVQ)
            else _MetricAccumulator()
        )
        batch_limit = _batch_limit(loader, max_batches, split="train")
        for batch_index, batch in enumerate(loader):
            if batch_index >= batch_limit:
                break
            images = self._images_from_batch(batch, split="train")
            with self._autocast_context():
                output = self._forward_model(images, phase_state=active_phase_state)
                self._check_adaptive_gate_probs_or_save_debug(
                    output,
                    split="train",
                    epoch=epoch,
                    global_step=global_step,
                    best_metric=best_metric,
                    phase_state=active_phase_state,
                )
                reconstruction = reconstruction_loss(
                    output.reconstruction,
                    images,
                    ssim_weight=self.settings.ssim_weight,
                )
                losses = self._loss_terms(
                    output,
                    reconstruction,
                    phase_state=active_phase_state,
                )
            self._check_finite_or_save_debug(
                losses.total,
                phase="train",
                epoch=epoch,
                global_step=global_step,
                best_metric=best_metric,
                phase_state=active_phase_state,
            )
            group_size = _accumulation_group_size(
                batch_index=batch_index,
                batch_limit=batch_limit,
                accumulate_steps=self.settings.accumulate_steps,
            )
            scaled_loss = losses.total / group_size
            self.scaler.scale(scaled_loss).backward()

            gradient_diagnostics: Mapping[str, float] | None = None
            is_optimizer_step = (
                (batch_index + 1) % self.settings.accumulate_steps == 0
                or batch_index + 1 == batch_limit
            )
            if is_optimizer_step:
                self.scaler.unscale_(self.optimizer)
                gradient_diagnostics = _adaptive_gradient_norms(self.model)
                clip_grad_norm_(
                    (
                        parameter
                        for parameter in self.model.parameters()
                        if parameter.requires_grad
                    ),
                    max_norm=self.settings.gradient_clip_norm,
                )
                if self._optimizer_step_succeeded():
                    global_step += 1
                    self._maybe_recycle_fine_codes(
                        phase_state=active_phase_state,
                        global_step=global_step,
                    )
                self.optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                metric_output = image_metrics(output.reconstruction.detach(), images)
                if isinstance(accumulator, _AdaptiveMetricAccumulator):
                    if not isinstance(output, AdaptiveOutput):
                        raise TypeError("adaptive trainer received a fixed-VQ output")
                    accumulator.update(
                        output=output,
                        batch_size=images.shape[0],
                        losses=losses,
                        reconstruction=reconstruction,
                        metrics=metric_output,
                        model=self.model,
                        gradient_diagnostics=gradient_diagnostics,
                    )
                else:
                    perplexity, usage, token_count = self._output_statistics(output)
                    accumulator.update(
                        batch_size=images.shape[0],
                        total=losses.total,
                        reconstruction=reconstruction,
                        metrics=metric_output,
                        commitment_loss=output.commitment_loss,
                        perplexity=perplexity,
                        usage=usage,
                        token_count=token_count,
                    )
            if (
                (batch_index + 1) % self.settings.log_interval == 0
                or batch_index + 1 == batch_limit
            ):
                self._write_step_log(
                    epoch=epoch,
                    batch_index=batch_index,
                    global_step=global_step,
                    losses=losses,
                    reconstruction=reconstruction,
                    metric_output=metric_output,
                    output=output,
                    phase_state=active_phase_state,
                    gradient_diagnostics=gradient_diagnostics,
                )
        if isinstance(accumulator, _AdaptiveMetricAccumulator):
            assert isinstance(self.model, AdaptiveCFRVQ)
            return (
                accumulator.as_dict(
                    model=self.model,
                    dead_code_usage_threshold=self.settings.dead_code_usage_threshold,
                ),
                global_step,
            )
        return (
            accumulator.as_dict(
                dead_code_usage_threshold=self.settings.dead_code_usage_threshold
            ),
            global_step,
        )

    def _maybe_recycle_fine_codes(
        self,
        *,
        phase_state: PhaseState | None,
        global_step: int,
    ) -> None:
        """Perform one auditable post-step fine-code revival only in full training."""
        if not isinstance(self.model, AdaptiveCFRVQ) or phase_state is None:
            return
        settings = self._fine_recycling
        if (
            not settings.enabled
            or phase_state.phase_name not in settings.phases
            or phase_state.phase_name != "full"
            or global_step < settings.start_step
        ):
            return
        last = int(self.model.fine_quantizer.last_recycling_step.item())
        if last >= 0 and global_step - last < settings.interval_steps:
            return
        features = self.model.fine_quantizer.latest_valid_features()
        if features is None:
            return
        event = self.model.fine_quantizer.recycle_dead_codes(
            features,
            phase=phase_state.phase_name,
            global_step=global_step,
            enabled=True,
            ema_count_threshold=settings.ema_count_threshold,
            max_fraction_per_event=settings.max_fraction_per_event,
            candidate_pool_multiplier=settings.candidate_pool_multiplier,
            revived_cluster_size=settings.revived_cluster_size,
            seed=settings.seed,
        )
        if event is not None:
            self._write_recycling_event(event, phase_state)

    def _write_recycling_event(self, event: RecyclingEvent, phase_state: PhaseState) -> None:
        """Append a machine-readable record without pretending recycling is a loss."""
        if self._recycling_log is None:
            raise RuntimeError("codebook recycling logger was not initialized")
        self._recycling_log.write(
            {
                "global_step": event.global_step,
                "phase": phase_state.phase_name,
                "revived_code_ids": list(event.code_ids),
                "revive_count": event.revive_count,
                "old_counts": list(event.old_counts),
                "candidate_errors": list(event.candidate_errors),
                "dead_count_before": event.dead_count_before,
                "dead_count_after": event.dead_count_after,
                "active_code_count_before": event.active_count_before,
                "active_code_count_after": event.active_count_after,
                "fine_quantization_error_before": event.quantization_error_before,
                "fine_quantization_error_after": event.quantization_error_after,
                "seed_state_summary": hashlib.sha256(
                    f"{self._fine_recycling.seed}:{event.global_step}".encode("ascii")
                ).hexdigest(),
                "run_id": self.settings.output_dir.name,
            }
        )

    def _maybe_initialize_fine_codebook(
        self,
        *,
        phase_state: PhaseState | None,
        epoch: int,
        global_step: int,
        loaders: Mapping[str, DataLoader[Any]],
    ) -> None:
        """Seed fine EMA exactly once at the train-only coarse-to-full boundary."""
        if not isinstance(self.model, AdaptiveCFRVQ) or phase_state is None:
            return
        settings = self._fine_initialization
        fine = self.model.fine_quantizer
        if phase_state.phase_name != "full" or settings.mode != "kmeans":
            return
        if bool(fine.initialization_completed.item()):
            return
        if self._checkpoint_source_phase in {"full", "dynamic", "static"}:
            self.logger.warning(
                "Fine codebook is uninitialized in a legacy %s checkpoint; refusing "
                "to run k-means mid/full-resume. Start a new branch from coarse_end.pt.",
                self._checkpoint_source_phase,
            )
            return

        source_loader = build_codebook_init_loader(
            self.config,
            Path(_require_mapping(self.config, "data", "data")["manifest_dir"]) / "train.jsonl",
        )
        provenance: dict[str, object]
        centers: torch.Tensor
        counts: torch.Tensor
        inertia_history: list[float]
        artifact_path = settings.centers_path
        if artifact_path is not None:
            payload = torch.load(artifact_path, map_location="cpu", weights_only=True)
            if not isinstance(payload, Mapping):
                raise ValueError("initialization centers artifact must be a mapping")
            centers = payload.get("centers")
            counts = payload.get("counts")
            if not isinstance(centers, torch.Tensor) or not isinstance(counts, torch.Tensor):
                raise ValueError("initialization centers artifact requires centers and counts tensors")
            inertia_history = [float(value) for value in payload.get("inertia_history", [])]
            provenance = {
                "source": "existing_centers_artifact",
                "centers_artifact": str(artifact_path.resolve()),
            }
        else:
            sample_batches: list[torch.Tensor] = []
            with canonical_inference_context(self.model, self.device):
                for batch in source_loader:
                    images = self._images_from_batch(batch, split="codebook_init").float()
                    z_f = self.model.encoder(images)
                    z_c = self.model.coarse_head(z_f)
                    coarse = self.model.coarse_quantizer(z_c)
                    base = self.model.coarse_upsampler(coarse.quantized)
                    residual = z_f - base.detach()
                    sample_batches.append(
                        residual.permute(0, 2, 3, 1).reshape(-1, self.model.embedding_dim)
                        .detach()
                        .float()
                        .cpu()
                    )
            samples = deterministic_reservoir(
                sample_batches,
                sample_count=settings.sample_count,
                seed=settings.seed,
            )
            result = run_deterministic_kmeans(
                samples,
                self.model.fine_codebook_size,
                iterations=settings.kmeans_iterations,
                chunk_size=settings.kmeans_chunk_size,
                seed=settings.seed,
            )
            centers, counts = result.centers, result.counts
            inertia_history = list(result.inertia_history)
            quantiles = torch.quantile(samples.norm(dim=1), torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
            provenance = {
                "source": "deterministic_train_residuals",
                "sample_count": int(samples.shape[0]),
                "source_image_count": int(getattr(source_loader, "codebook_init_source_image_count")),
                "train_manifest_hash": str(getattr(source_loader, "codebook_init_manifest_hash")),
                "sample_id_hash": hashlib.sha256(
                    "".join(getattr(source_loader, "codebook_init_sample_ids")).encode("utf-8")
                ).hexdigest(),
                "embedding_dim": int(samples.shape[1]),
                "residual_norm": {
                    "mean": float(samples.norm(dim=1).mean().item()),
                    "std": float(samples.norm(dim=1).std(unbiased=False).item()),
                    "quantiles": [float(value) for value in quantiles.tolist()],
                },
                "seed": settings.seed,
                "kmeans_iterations": settings.kmeans_iterations,
                "kmeans_chunk_size": settings.kmeans_chunk_size,
                "inertia_history": inertia_history,
            }
        self.model.train()
        fine.initialize_codebook_from_centers(
            centers,
            counts,
            mode="kmeans",
            step=global_step,
        )
        centers_bytes = centers.detach().float().cpu().contiguous().numpy().tobytes(order="C")
        centers_hash = hashlib.sha256(centers_bytes).hexdigest()
        logs_dir = self.settings.output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        center_artifact = logs_dir / "initial_centers.pt"
        torch.save(
            {
                "centers": centers.detach().cpu().float(),
                "counts": counts.detach().cpu().long(),
                "inertia_history": inertia_history,
                "initial_centers_sha256": centers_hash,
            },
            center_artifact,
        )
        provenance.update(
            {
                "initialization_mode": "kmeans",
                "initialization_step": global_step,
                "initial_centers_sha256": centers_hash,
                "initialization_hash": fine.initialization_hash_hex,
                "center_artifact": str(center_artifact),
                "git_commit": _git_commit_or_unknown(),
                "coarse_checkpoint_sha256": self._coarse_checkpoint_hash(),
            }
        )
        _write_json(self.settings.output_dir / "codebook_initialization_samples.json", provenance)
        _write_json(logs_dir / "codebook_initialization.json", provenance)
        self._save_full_start_initialized(
            epoch=epoch,
            global_step=global_step,
            loaders=loaders,
            phase_state=phase_state,
        )
        self.logger.info(
            "Initialized fine EMA codebook from deterministic residual k-means: %s",
            centers_hash,
        )

    def _coarse_checkpoint_hash(self) -> str | None:
        """Return the local common coarse checkpoint digest when available."""
        candidate = self.settings.output_dir / "checkpoints" / "coarse_end.pt"
        if candidate.is_file():
            return _file_sha256(candidate)
        if self._initialization_checkpoint_path is not None:
            return _file_sha256(self._initialization_checkpoint_path)
        return None

    def _save_full_start_initialized(
        self,
        *,
        epoch: int,
        global_step: int,
        loaders: Mapping[str, DataLoader[Any]],
        phase_state: PhaseState,
    ) -> None:
        """Write the post-kmeans/pre-update checkpoint needed for idempotent resume."""
        checkpoint_dir = self.settings.output_dir / "checkpoints"
        save_checkpoint(
            checkpoint_dir / "full_start_initialized.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            epoch=epoch,
            global_step=global_step,
            config=self.config,
            best_metric=float("inf"),
            dataloader_state=_capture_dataloader_state(loaders),
            phase_state=phase_state.as_checkpoint_fields(self._adaptive_gate_threshold),
            metadata=self._checkpoint_metadata(full_start_initialized=True),
        )

    def _validate_epoch(
        self,
        loader: DataLoader[Any],
        *,
        epoch: int,
        global_step: int,
        max_batches: int | None,
        best_metric: float,
        phase_state: PhaseState | None = None,
    ) -> tuple[
        dict[str, object],
        tuple[torch.Tensor, torch.Tensor],
    ]:
        """Run an EMA-free validation epoch and retain a bounded image sample."""
        active_phase_state = phase_state or self._phase_state_for_epoch(epoch)
        self._set_adaptive_gate_trainability(active_phase_state)
        self.model.eval()
        accumulator: _MetricAccumulator | _AdaptiveMetricAccumulator
        accumulator = (
            _AdaptiveMetricAccumulator()
            if isinstance(self.model, AdaptiveCFRVQ)
            else _MetricAccumulator()
        )
        originals: list[torch.Tensor] = []
        reconstructions: list[torch.Tensor] = []
        retained_images = 0
        batch_limit = _batch_limit(loader, max_batches, split="val")
        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                if batch_index >= batch_limit:
                    break
                images = self._images_from_batch(batch, split="val")
                with self._autocast_context():
                    output = self._forward_model(images, phase_state=active_phase_state)
                    self._check_adaptive_gate_probs_or_save_debug(
                        output,
                        split="val",
                        epoch=epoch,
                        global_step=global_step,
                        best_metric=best_metric,
                        phase_state=active_phase_state,
                    )
                    reconstruction = reconstruction_loss(
                        output.reconstruction,
                        images,
                        ssim_weight=self.settings.ssim_weight,
                    )
                    losses = self._loss_terms(
                        output,
                        reconstruction,
                        phase_state=active_phase_state,
                    )
                self._check_finite_or_save_debug(
                    losses.total,
                    phase="val",
                    epoch=epoch,
                    global_step=global_step,
                    best_metric=best_metric,
                    phase_state=active_phase_state,
                )
                metric_output = image_metrics(output.reconstruction, images)
                if isinstance(accumulator, _AdaptiveMetricAccumulator):
                    if not isinstance(output, AdaptiveOutput):
                        raise TypeError("adaptive trainer received a fixed-VQ output")
                    accumulator.update(
                        output=output,
                        batch_size=images.shape[0],
                        losses=losses,
                        reconstruction=reconstruction,
                        metrics=metric_output,
                        model=self.model,
                    )
                else:
                    perplexity, usage, token_count = self._output_statistics(output)
                    accumulator.update(
                        batch_size=images.shape[0],
                        total=losses.total,
                        reconstruction=reconstruction,
                        metrics=metric_output,
                        commitment_loss=output.commitment_loss,
                        perplexity=perplexity,
                        usage=usage,
                        token_count=token_count,
                    )
                remaining = self.settings.max_reconstructions - retained_images
                if remaining > 0:
                    count = min(remaining, images.shape[0])
                    originals.append(images[:count].detach().cpu())
                    reconstructions.append(output.reconstruction[:count].detach().cpu())
                    retained_images += count
        if not originals:
            raise ValueError("validation split yielded no images")
        if isinstance(accumulator, _AdaptiveMetricAccumulator):
            assert isinstance(self.model, AdaptiveCFRVQ)
            report = accumulator.as_dict(
                model=self.model,
                dead_code_usage_threshold=self.settings.dead_code_usage_threshold,
            )
        else:
            report = accumulator.as_dict(
                dead_code_usage_threshold=self.settings.dead_code_usage_threshold
            )
        return (report, (torch.cat(originals, dim=0), torch.cat(reconstructions, dim=0)))

    def _images_from_batch(self, batch: object, *, split: str) -> torch.Tensor:
        """Move a dataset batch's frozen image field to the training device."""
        if not isinstance(batch, Mapping):
            raise TypeError(f"{split} loader must yield a mapping batch")
        images = batch.get("image")
        if not isinstance(images, torch.Tensor):
            raise TypeError(f"{split} batch field 'image' must be a torch.Tensor")
        if images.ndim != 4 or images.shape[0] == 0:
            raise ValueError(f"{split} batch field 'image' must be nonempty NCHW")
        return images.to(self.device, non_blocking=self.device.type == "cuda")

    def _autocast_context(self) -> Any:
        """Return CUDA autocast only when it is both requested and available."""
        if self.amp_enabled:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _forward_model(
        self,
        images: torch.Tensor,
        *,
        phase_state: PhaseState | None = None,
    ) -> FixedVQOutput | AdaptiveOutput:
        """Apply the configured fixed or adaptive forward contract."""
        if isinstance(self.model, AdaptiveCFRVQ):
            if phase_state is None:
                raise RuntimeError("adaptive model forwards require a phase state")
            return self.model(
                images,
                gate_mode=phase_state.gate_mode,
                threshold=self._adaptive_gate_threshold,
                static_mask=(
                    self._adaptive_static_mask
                    if phase_state.gate_mode == "static"
                    else None
                ),
            )
        return self.model(images)

    def _loss_terms(
        self,
        output: FixedVQOutput | AdaptiveOutput,
        reconstruction: ReconstructionLossOutput,
        *,
        phase_state: PhaseState | None,
    ) -> _AdaptiveLossTerms:
        """Return the fixed objective or the phase-specific adaptive objective."""
        zero = output.commitment_loss * 0.0
        if isinstance(output, FixedVQOutput):
            total = reconstruction.total + output.commitment_loss
            return _AdaptiveLossTerms(
                total=total,
                reconstruction=reconstruction.total,
                commitment=output.commitment_loss,
                budget=zero,
                hardening=zero,
                tv=zero,
            )
        if not isinstance(output, AdaptiveOutput) or phase_state is None:
            raise TypeError("adaptive objectives require an AdaptiveOutput and PhaseState")
        if phase_state.phase_name != "dynamic":
            total = reconstruction.total + output.commitment_loss
            return _AdaptiveLossTerms(
                total=total,
                reconstruction=reconstruction.total,
                commitment=output.commitment_loss,
                budget=zero,
                hardening=zero,
                tv=zero,
            )

        budget_config = self._adaptive_budget
        if budget_config is None:
            raise RuntimeError("adaptive budget configuration was not initialized")
        budget_mode = budget_config["mode"]
        if budget_mode == "target":
            budget_output = budget_terms(
                output.gate_probs,
                output.group_mask.detach(),
                mode="target",
                target_rate=phase_state.target_rate_current,
            )
        elif budget_mode == "lagrangian":
            budget_output = budget_terms(
                output.gate_probs,
                output.group_mask.detach(),
                mode="lagrangian",
                lambda_rate=budget_config.get("lambda_rate"),
            )
        else:  # pragma: no cover - PhaseSchedule validates this before training.
            raise RuntimeError(f"unsupported adaptive budget mode {budget_mode!r}")
        budget = phase_state.lambda_budget_current * budget_output.budget_loss
        hardening = self._adaptive_lambda_hard * budget_output.hardening_loss
        tv = self._adaptive_lambda_tv * budget_output.tv_loss
        return _AdaptiveLossTerms(
            total=reconstruction.total + output.commitment_loss + budget + hardening + tv,
            reconstruction=reconstruction.total,
            commitment=output.commitment_loss,
            budget=budget,
            hardening=hardening,
            tv=tv,
        )

    def _phase_state_for_epoch(self, epoch: int) -> PhaseState | None:
        """Derive the required adaptive phase state for one global epoch."""
        if self._adaptive_static_stage:
            return PhaseState(
                phase_name="static",
                epoch_in_phase=epoch,
                gate_mode="static",
                target_rate_current=None,
                lambda_budget_current=0.0,
            )
        if self._phase_schedule is None:
            return None
        return self._phase_schedule.state_for_epoch(epoch)

    def _set_adaptive_gate_trainability(self, phase_state: PhaseState | None) -> None:
        """Freeze gates until dynamic selection needs their STE gradients."""
        if not isinstance(self.model, AdaptiveCFRVQ):
            return
        if phase_state is None:
            raise RuntimeError("adaptive gate trainability requires a phase state")
        is_dynamic = phase_state.gate_mode == "dynamic"
        for parameter in self.model.gate.parameters():
            parameter.requires_grad_(is_dynamic)

    def _optimizer_step_succeeded(self) -> bool:
        """Step through the scaler and report whether AMP skipped for overflow."""
        get_scale = getattr(self.scaler, "get_scale", None)
        if self.amp_enabled and callable(get_scale):
            scale_before = float(get_scale())
            self.scaler.step(self.optimizer)
            self.scaler.update()
            scale_after = float(get_scale())
            return scale_after >= scale_before
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return True

    def _phase_log_fields(self, phase_state: PhaseState) -> dict[str, str | float | None]:
        """Expose current schedule controls under stable JSON field names."""
        return {
            "phase": phase_state.phase_name,
            "target_rate": phase_state.target_rate_current,
            "lambda_budget": phase_state.lambda_budget_current,
            "gate_threshold": self._adaptive_gate_threshold,
        }

    @staticmethod
    def _output_statistics(
        output: FixedVQOutput | AdaptiveOutput,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Map frozen model outputs to shared trainer metric fields.

        CA-CFRVQ intentionally exposes no combined usage vector: coarse and
        fine codebooks represent different token streams.  The trainer records
        its two perplexities as an unweighted mean and emits ``null`` for the
        unavailable one-codebook dead-code fraction instead of inventing one.
        """
        if isinstance(output, FixedVQOutput):
            token_count = torch.full(
                (output.indices.shape[0],),
                _FIXED_TOKEN_COUNT,
                device=output.indices.device,
                dtype=torch.long,
            )
            return output.perplexity, output.usage, token_count
        if isinstance(output, AdaptiveOutput):
            return (
                0.5 * (output.coarse_perplexity + output.fine_perplexity),
                None,
                output.token_count,
            )
        raise TypeError(f"unsupported model output type: {type(output).__name__}")

    def _write_step_log(
        self,
        *,
        epoch: int,
        batch_index: int,
        global_step: int,
        losses: _AdaptiveLossTerms,
        reconstruction: ReconstructionLossOutput,
        metric_output: ImageMetricOutput,
        output: FixedVQOutput | AdaptiveOutput,
        phase_state: PhaseState | None,
        gradient_diagnostics: Mapping[str, float] | None,
    ) -> None:
        """Append a train-step record without pretending unavailable metrics exist."""
        assert self._train_log is not None
        perplexity, usage, token_count = self._output_statistics(output)
        dead_fraction: torch.Tensor | None
        if usage is None:
            dead_fraction = None
        else:
            dead_fraction = dead_code_fraction(
                usage,
                threshold=self.settings.dead_code_usage_threshold,
            )
        record: dict[str, object] = {
            "epoch": epoch,
            "batch": batch_index,
            "global_step": global_step,
            "split": "train",
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "total": losses.total,
            "l1": reconstruction.l1,
            "mse": metric_output.mse.mean(),
            "psnr": metric_output.psnr.mean(),
            "ssim": metric_output.ssim.mean(),
            "commitment": output.commitment_loss,
            "perplexity": perplexity,
            "dead_code_fraction": dead_fraction,
            "token_count": _token_count_log_value(token_count),
        }
        if isinstance(output, AdaptiveOutput):
            if phase_state is None:
                raise RuntimeError("adaptive step logging requires a phase state")
            adaptive_metrics = token_metrics(
                output.token_count.detach(),
                output.group_mask.detach(),
                output.gate_probs.detach(),
            )
            record.update(self._phase_log_fields(phase_state))
            record.update(_gate_probability_diagnostics(output.gate_probs.detach()))
            if gradient_diagnostics is not None:
                record.update(gradient_diagnostics)
            else:
                # With accumulation, this record may precede an optimizer step;
                # leaving the pre-clip values null is more honest than logging
                # scaled microbatch gradients as if they were update gradients.
                record.update(
                    {
                        "gate_parameter_grad_norm": None,
                        "coarse_upsampler_grad_norm": None,
                        "fine_path_grad_norm": None,
                    }
                )
            record.update(
                {
                    "total_loss": losses.total,
                    "reconstruction_loss": losses.reconstruction,
                    "commitment_loss": losses.commitment,
                    "budget_loss": losses.budget,
                    "hardening_loss": losses.hardening,
                    "tv_loss": losses.tv,
                    "soft_rate": adaptive_metrics.soft_rate,
                    "hard_rate": adaptive_metrics.hard_rate,
                    "avg_tokens": adaptive_metrics.avg_tokens,
                    "min_tokens": adaptive_metrics.min_tokens,
                    "max_tokens": adaptive_metrics.max_tokens,
                    "std_tokens": adaptive_metrics.std_tokens,
                    "p10_tokens": adaptive_metrics.p10_tokens,
                    "p25_tokens": adaptive_metrics.p25_tokens,
                    "p50_tokens": adaptive_metrics.p50_tokens,
                    "p75_tokens": adaptive_metrics.p75_tokens,
                    "p90_tokens": adaptive_metrics.p90_tokens,
                    "all_zero_mask_fraction": adaptive_metrics.all_zero_mask_fraction,
                    "all_one_mask_fraction": adaptive_metrics.all_one_mask_fraction,
                    "gate_probability_mean": adaptive_metrics.gate_probability_mean,
                    "gate_probability_std": adaptive_metrics.gate_probability_std,
                    "gate_probability_entropy": adaptive_metrics.gate_probability_entropy,
                    "coarse_perplexity": output.coarse_perplexity,
                    "fine_perplexity": output.fine_perplexity,
                    "coarse_dead_code_fraction": _ema_dead_code_fraction(
                        self.model.coarse_quantizer.ema_cluster_size,
                        threshold=self.settings.dead_code_usage_threshold,
                    ),
                    "fine_dead_code_fraction": _ema_dead_code_fraction(
                        self.model.fine_quantizer.ema_cluster_size,
                        threshold=self.settings.dead_code_usage_threshold,
                    ),
                }
            )
        self._train_log.write(record)

    def _write_validation_reconstruction(
        self,
        epoch: int,
        images: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Persist a small original/reconstruction grid for one validation epoch."""
        originals, reconstructions = images
        save_reconstruction_grid(
            self.settings.output_dir / "reconstructions" / f"epoch_{epoch:04d}.png",
            originals=originals,
            reconstructions=reconstructions,
            max_images=self.settings.max_reconstructions,
        )

    def _save_epoch_checkpoints(
        self,
        *,
        epoch: int,
        global_step: int,
        best_metric: float,
        is_best: bool,
        is_budget_best: bool,
        loaders: Mapping[str, DataLoader[Any]],
        phase_state: PhaseState | None = None,
    ) -> None:
        """Save resume state and the mode-appropriate checkpoint selection artifact."""
        checkpoint_dir = self.settings.output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        dataloader_state = _capture_dataloader_state(loaders)
        checkpoint_phase_state = (
            None
            if phase_state is None
            else phase_state.as_checkpoint_fields(self._adaptive_gate_threshold)
        )
        metadata = self._checkpoint_metadata()
        save_checkpoint(
            checkpoint_dir / "last.pt",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            epoch=epoch,
            global_step=global_step,
            config=self.config,
            best_metric=best_metric,
            dataloader_state=dataloader_state,
            phase_state=checkpoint_phase_state,
            metadata=metadata,
        )
        if (
            isinstance(self.model, AdaptiveCFRVQ)
            and phase_state is not None
            and phase_state.phase_name == "coarse"
            and self._phase_schedule is not None
            and phase_state.epoch_in_phase == self._phase_schedule.coarse_epochs - 1
        ):
            # This is the only branch source for full-only codebook pilots.  It
            # contains the pre-full random fine table and untouched fine EMA.
            save_checkpoint(
                checkpoint_dir / "coarse_end.pt",
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                epoch=epoch,
                global_step=global_step,
                config=self.config,
                best_metric=best_metric,
                dataloader_state=dataloader_state,
                phase_state=checkpoint_phase_state,
                metadata=metadata,
            )
        if is_best:
            best_path = checkpoint_dir / "best.pt"
            save_checkpoint(
                best_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                epoch=epoch,
                global_step=global_step,
                config=self.config,
                best_metric=best_metric,
                dataloader_state=dataloader_state,
                phase_state=checkpoint_phase_state,
                metadata=metadata,
            )
            if isinstance(self.model, FixedVQVAE):
                shutil.copy2(
                    best_path,
                    checkpoint_dir / checkpoint_stage_filename("fixed_vq", None),
                )
            elif phase_state is not None and phase_state.phase_name in {"full", "static"}:
                shutil.copy2(
                    best_path,
                    checkpoint_dir
                    / checkpoint_stage_filename("adaptive_cfrvq", phase_state.phase_name),
                )
        if is_budget_best:
            best_budget_path = checkpoint_dir / "best_budget.pt"
            save_checkpoint(
                best_budget_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                epoch=epoch,
                global_step=global_step,
                config=self.config,
                best_metric=best_metric,
                dataloader_state=dataloader_state,
                phase_state=checkpoint_phase_state,
                metadata=metadata,
            )
            # ``best.pt`` remains for consumers of the historic interface, but
            # dynamic branches must expose the same constrained selection.
            shutil.copy2(best_budget_path, checkpoint_dir / "best.pt")
            shutil.copy2(
                best_budget_path,
                checkpoint_dir / checkpoint_stage_filename("adaptive_cfrvq", "dynamic"),
            )

    def _checkpoint_metadata(
        self,
        *,
        full_start_initialized: bool = False,
    ) -> dict[str, object]:
        """Return additive checkpoint metadata for branch and selector resume."""
        metadata: dict[str, object] = {
            "coarse_checkpoint_sha256": (
                self._coarse_checkpoint_hash()
                if isinstance(self.model, AdaptiveCFRVQ)
                else None
            ),
            "initialization": {
                "gate_reinitialized_on_init": self._gate_reinitialized_on_init,
            },
            "codebook_lifecycle": {
                "fine_initialization_completed": (
                    bool(self.model.fine_quantizer.initialization_completed.item())
                    if isinstance(self.model, AdaptiveCFRVQ)
                    else False
                ),
                "fine_initialization_hash": (
                    self.model.fine_quantizer.initialization_hash_hex
                    if isinstance(self.model, AdaptiveCFRVQ)
                    else None
                ),
                "full_start_initialized": full_start_initialized,
            },
        }
        if self._dynamic_checkpoint_selector is not None:
            metadata["dynamic_checkpoint_selector"] = (
                self._dynamic_checkpoint_selector.state_dict()
            )
        return metadata

    def _restore_checkpoint_metadata(self, checkpoint: Mapping[str, Any]) -> None:
        """Restore additive state that must persist across a resume boundary."""
        metadata = checkpoint.get("metadata")
        if metadata is None:
            if self._dynamic_checkpoint_selector is not None:
                raise ValueError(
                    "dynamic resume checkpoint is missing checkpoint-selection metadata"
                )
            return
        if not isinstance(metadata, Mapping):  # guarded by checkpoint validation.
            raise ValueError("checkpoint metadata must be a mapping")
        initialization = metadata.get("initialization")
        if initialization is not None:
            if not isinstance(initialization, Mapping):
                raise ValueError("checkpoint metadata.initialization must be a mapping")
            gate_reinitialized = initialization.get("gate_reinitialized_on_init")
            if type(gate_reinitialized) is not bool:
                raise ValueError(
                    "checkpoint metadata.initialization.gate_reinitialized_on_init "
                    "must be bool"
                )
            self._gate_reinitialized_on_init = gate_reinitialized
        lifecycle = metadata.get("codebook_lifecycle")
        if lifecycle is not None:
            if not isinstance(lifecycle, Mapping):
                raise ValueError("checkpoint metadata.codebook_lifecycle must be a mapping")
            completed = lifecycle.get("fine_initialization_completed")
            full_start = lifecycle.get("full_start_initialized")
            if type(completed) is not bool or type(full_start) is not bool:
                raise ValueError(
                    "checkpoint metadata.codebook_lifecycle lifecycle flags must be bool"
                )
        if self._dynamic_checkpoint_selector is not None:
            selector_state = metadata.get("dynamic_checkpoint_selector")
            if not isinstance(selector_state, Mapping):
                raise ValueError(
                    "dynamic resume checkpoint is missing checkpoint-selection state"
                )
            self._dynamic_checkpoint_selector.load_state_dict(selector_state)

    def _check_finite_or_save_debug(
        self,
        loss: torch.Tensor,
        *,
        phase: str,
        epoch: int,
        global_step: int,
        best_metric: float,
        phase_state: PhaseState | None = None,
    ) -> None:
        """Persist a debug checkpoint and immediately abort on NaN or infinity."""
        if torch.isfinite(loss).all():
            return
        debug_path = (
            self.settings.output_dir
            / "checkpoints"
            / f"debug_{phase}_epoch_{epoch:04d}_step_{global_step:08d}.pt"
        )
        save_checkpoint(
            debug_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            epoch=max(epoch, 0),
            global_step=global_step,
            config=self.config,
            best_metric=best_metric,
            phase_state=(
                None
                if phase_state is None
                else phase_state.as_checkpoint_fields(self._adaptive_gate_threshold)
            ),
            metadata=self._checkpoint_metadata(),
        )
        raise FloatingPointError(
            f"Non-finite {phase} loss at epoch {epoch}, optimizer step {global_step}; "
            f"saved debug checkpoint to '{debug_path}'"
        )

    def _check_adaptive_gate_probs_or_save_debug(
        self,
        output: FixedVQOutput | AdaptiveOutput,
        *,
        split: str,
        epoch: int,
        global_step: int,
        best_metric: float,
        phase_state: PhaseState | None,
    ) -> None:
        """Abort on bad adaptive gates before a zero loss weight could hide them."""
        if not isinstance(output, AdaptiveOutput):
            return
        if torch.isfinite(output.gate_probs).all():
            return
        debug_path = (
            self.settings.output_dir
            / "checkpoints"
            / f"debug_{split}_epoch_{epoch:04d}_step_{global_step:08d}.pt"
        )
        save_checkpoint(
            debug_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            epoch=max(epoch, 0),
            global_step=global_step,
            config=self.config,
            best_metric=best_metric,
            phase_state=(
                None
                if phase_state is None
                else phase_state.as_checkpoint_fields(self._adaptive_gate_threshold)
            ),
            metadata=self._checkpoint_metadata(),
        )
        raise FloatingPointError(
            f"Non-finite gate probabilities during {split} at epoch {epoch}, "
            f"optimizer step {global_step}; saved debug checkpoint to '{debug_path}'"
        )

    def _validate_adaptive_resume(self, checkpoint: Mapping[str, Any]) -> None:
        """Reject a resume that would reinterpret an adaptive schedule snapshot."""
        if self._adaptive_static_stage:
            completed_epoch = checkpoint.get("epoch")
            if type(completed_epoch) is not int or not 0 <= completed_epoch < self.settings.epochs:
                raise ValueError("static adaptive resume checkpoint.epoch is outside train.epochs")
            expected = PhaseState(
                phase_name="static",
                epoch_in_phase=completed_epoch,
                gate_mode="static",
                target_rate_current=None,
                lambda_budget_current=0.0,
            ).as_checkpoint_fields(self._adaptive_gate_threshold)
            for field, expected_value in expected.items():
                if checkpoint.get(field) != expected_value:
                    raise ValueError(
                        "static adaptive resume phase snapshot is incompatible at "
                        f"'{field}': checkpoint={checkpoint.get(field)!r}, "
                        f"current={expected_value!r}"
                    )
            return
        if self._phase_schedule is None:
            raise RuntimeError("adaptive phase schedule was not initialized")
        checkpoint_config = checkpoint.get("config")
        if not isinstance(checkpoint_config, Mapping):
            raise ValueError("adaptive resume checkpoint config must be a mapping")
        saved_train = _require_mapping(checkpoint_config, "train", "checkpoint.config.train")
        current_train = _require_mapping(self.config, "train", "train")
        saved_budget = _require_mapping(checkpoint_config, "budget", "checkpoint.config.budget")
        current_budget = _require_mapping(self.config, "budget", "budget")
        if saved_train.get("epochs") != current_train.get("epochs"):
            raise ValueError("adaptive resume schedule is incompatible at 'train.epochs'")
        if saved_train.get("phases") != current_train.get("phases"):
            raise ValueError("adaptive resume schedule is incompatible at 'train.phases'")
        if dict(saved_budget) != dict(current_budget):
            raise ValueError("adaptive resume budget is incompatible at 'budget'")

        completed_epoch = checkpoint.get("epoch")
        if type(completed_epoch) is not int:
            raise ValueError("adaptive resume checkpoint.epoch must be an integer")
        expected = self._phase_schedule.state_for_epoch(completed_epoch).as_checkpoint_fields(
            self._adaptive_gate_threshold
        )
        for field, expected_value in expected.items():
            if field not in checkpoint:
                raise ValueError(
                    f"adaptive resume checkpoint is missing phase field '{field}'"
                )
            if checkpoint[field] != expected_value:
                raise ValueError(
                    "adaptive resume phase snapshot is incompatible at "
                    f"'{field}': checkpoint={checkpoint[field]!r}, "
                    f"current={expected_value!r}"
                )

    def _initialize_model_from_checkpoint(self, checkpoint_path: Path) -> None:
        """Load compatible model/EMA weights while retaining fresh run state."""
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        self._initialization_checkpoint_path = checkpoint_path
        phase = checkpoint.get("phase_name")
        self._checkpoint_source_phase = phase if isinstance(phase, str) else None
        checkpoint_config = checkpoint.get("config")
        if not isinstance(checkpoint_config, Mapping):
            raise ValueError("initialization checkpoint config must be a mapping")
        validate_checkpoint_compatibility(checkpoint_config, self.config)
        model_state = checkpoint.get("model")
        if not isinstance(model_state, Mapping):
            raise ValueError("initialization checkpoint model state must be a mapping")
        try:
            self.model.load_state_dict(model_state, strict=True)
        except Exception as error:
            raise ValueError(
                "initialization checkpoint model state is incompatible with the current model: "
                f"{error}"
            ) from error
        if isinstance(self.model, AdaptiveCFRVQ):
            self._fine_reference_embedding = (
                self.model.fine_quantizer.embedding.weight.detach().float().clone()
            )
        if isinstance(self.model, AdaptiveCFRVQ) and self._reinitialize_gate_on_init:
            gate_config = _require_mapping(
                _require_mapping(self.config, "model", "model"),
                "gate",
                "model.gate",
            )
            initial_rate = _finite_float(
                gate_config.get("initial_rate"),
                "model.gate.initial_rate",
            )
            output_weight_std = _finite_float(
                gate_config.get("output_weight_std", 1e-3),
                "model.gate.output_weight_std",
            )
            if output_weight_std <= 0.0:
                raise ValueError("model.gate.output_weight_std must be positive")
            self.model.gate.reset_parameters(
                initial_rate=initial_rate,
                output_weight_std=output_weight_std,
            )
            self._gate_reinitialized_on_init = True
            self.logger.info(
                "Reinitialized adaptive gate after loading weights-only checkpoint; "
                "all non-gate parameters and EMA buffers were retained"
            )
        self.logger.info(
            "Initialized %s model/EMA weights from %s; optimizer and phase state are fresh",
            self.config["model"]["name"],
            checkpoint_path,
        )

    def _prepare_output_directory(self, *, resuming: bool) -> None:
        """Create a new output directory without silently deleting prior work."""
        output_dir = self.settings.output_dir
        if output_dir.exists():
            if not output_dir.is_dir():
                raise ValueError(f"project.output_dir must be a directory: '{output_dir}'")
            if any(output_dir.iterdir()) and not resuming:
                raise FileExistsError(
                    "project.output_dir already exists and is not empty; "
                    f"refusing to overwrite '{output_dir}'"
                )
        else:
            output_dir.mkdir(parents=True, exist_ok=False)

    @staticmethod
    def _validate_loaders(loaders: Mapping[str, DataLoader[Any]]) -> None:
        """Reject empty or incomplete data loaders before writing checkpoints."""
        for split in ("train", "val"):
            if split not in loaders:
                raise ValueError(f"build_dataloaders did not provide '{split}' loader")
            if len(loaders[split]) == 0:
                raise ValueError(f"{split} dataset is empty")


def _read_adaptive_gate_controls(
    config: Mapping[str, Any],
    model: FixedVQVAE | AdaptiveCFRVQ,
) -> tuple[str, float, torch.Tensor | None]:
    """Read runtime-only gate controls without changing the model interface."""
    if not isinstance(model, AdaptiveCFRVQ):
        return "dynamic", 0.5, None
    model_config = _require_mapping(config, "model", "model")
    gate = _require_mapping(model_config, "gate", "model.gate")
    mode = gate.get("mode")
    if not isinstance(mode, str) or mode not in _ADAPTIVE_GATE_MODES:
        expected = ", ".join(sorted(_ADAPTIVE_GATE_MODES))
        raise ValueError(f"model.gate.mode must be one of {expected}")
    threshold = _finite_float(gate.get("threshold"), "model.gate.threshold")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("model.gate.threshold must be in [0, 1]")
    if mode != "static":
        return mode, threshold, None
    if "static_mask" in gate:
        try:
            static_mask = torch.as_tensor(gate["static_mask"])
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(
                "model.gate.static_mask must be convertible to a binary tensor"
            ) from error
        return mode, threshold, static_mask
    if "static_rate" not in gate:
        raise ValueError(
            "model.gate.static_mask or model.gate.static_rate is required when "
            "model.gate.mode is 'static'"
        )
    static_rate = _finite_float(gate["static_rate"], "model.gate.static_rate")
    if not 0.0 <= static_rate <= 1.0:
        raise ValueError("model.gate.static_rate must be in [0, 1]")
    return mode, threshold, deterministic_static_mask(static_rate)


def _read_reinitialize_gate_on_init(
    config: Mapping[str, Any],
    model: FixedVQVAE | AdaptiveCFRVQ,
) -> bool:
    """Read the explicit branch policy for weights-only gate initialization."""
    if not isinstance(model, AdaptiveCFRVQ):
        return False
    train = _require_mapping(config, "train", "train")
    value = train.get("reinitialize_gate_on_init", False)
    if type(value) is not bool:
        raise TypeError("train.reinitialize_gate_on_init must be bool")
    return value


def _read_fine_initialization_settings(
    config: Mapping[str, Any],
    model: FixedVQVAE | AdaptiveCFRVQ,
) -> _FineInitializationSettings:
    """Read optional fine-only initialization settings without changing old configs."""
    defaults = _FineInitializationSettings(
        mode="random",
        sample_count=32768,
        max_images=512,
        kmeans_iterations=10,
        kmeans_chunk_size=4096,
        seed=42,
        deterministic=True,
        centers_path=None,
    )
    if not isinstance(model, AdaptiveCFRVQ) or "quantizer" not in config:
        return defaults
    quantizer = _require_mapping(config, "quantizer", "quantizer")
    fine = _optional_mapping(quantizer, "fine")
    initialization = _optional_mapping(fine, "initialization")
    if not initialization:
        return defaults
    mode = initialization.get("mode", defaults.mode)
    if not isinstance(mode, str) or mode not in {"random", "kmeans"}:
        raise ValueError("quantizer.fine.initialization.mode must be random or kmeans")
    deterministic = initialization.get("deterministic", defaults.deterministic)
    if type(deterministic) is not bool:
        raise TypeError("quantizer.fine.initialization.deterministic must be bool")
    centers_raw = initialization.get("centers_path")
    if centers_raw is not None and (not isinstance(centers_raw, (str, Path)) or not str(centers_raw)):
        raise ValueError("quantizer.fine.initialization.centers_path must be a path or null")
    return _FineInitializationSettings(
        mode=mode,
        sample_count=_positive_int(initialization.get("sample_count", defaults.sample_count), "quantizer.fine.initialization.sample_count"),
        max_images=_positive_int(initialization.get("max_images", defaults.max_images), "quantizer.fine.initialization.max_images"),
        kmeans_iterations=_positive_int(initialization.get("kmeans_iterations", defaults.kmeans_iterations), "quantizer.fine.initialization.kmeans_iterations"),
        kmeans_chunk_size=_positive_int(initialization.get("kmeans_chunk_size", defaults.kmeans_chunk_size), "quantizer.fine.initialization.kmeans_chunk_size"),
        seed=_nonnegative_int(initialization.get("seed", defaults.seed), "quantizer.fine.initialization.seed"),
        deterministic=deterministic,
        centers_path=None if centers_raw is None else Path(centers_raw).expanduser().resolve(),
    )


def _read_fine_recycling_settings(
    config: Mapping[str, Any],
    model: FixedVQVAE | AdaptiveCFRVQ,
) -> _FineRecyclingSettings:
    """Read opt-in recycle limits; defaults are a strict no-op."""
    defaults = _FineRecyclingSettings(False, ("full",), 200, 100, 0.5, 0.05, 4, 1.0, 42)
    if not isinstance(model, AdaptiveCFRVQ) or "quantizer" not in config:
        return defaults
    quantizer = _require_mapping(config, "quantizer", "quantizer")
    fine = _optional_mapping(quantizer, "fine")
    recycling = _optional_mapping(fine, "recycling")
    if not recycling:
        return defaults
    enabled = recycling.get("enabled", defaults.enabled)
    if type(enabled) is not bool:
        raise TypeError("quantizer.fine.recycling.enabled must be bool")
    raw_phases = recycling.get("phases", list(defaults.phases))
    if not isinstance(raw_phases, (list, tuple)) or not raw_phases or any(
        not isinstance(value, str) for value in raw_phases
    ):
        raise ValueError("quantizer.fine.recycling.phases must be a nonempty string sequence")
    phases = tuple(raw_phases)
    if phases != ("full",):
        raise ValueError("quantizer.fine.recycling.phases may contain only full")
    fraction = _positive_float(
        recycling.get("max_fraction_per_event", defaults.max_fraction_per_event),
        "quantizer.fine.recycling.max_fraction_per_event",
    )
    if fraction > 0.05:
        raise ValueError("quantizer.fine.recycling.max_fraction_per_event must not exceed 0.05")
    return _FineRecyclingSettings(
        enabled=enabled,
        phases=phases,
        start_step=_nonnegative_int(recycling.get("start_step", defaults.start_step), "quantizer.fine.recycling.start_step"),
        interval_steps=_positive_int(recycling.get("interval_steps", defaults.interval_steps), "quantizer.fine.recycling.interval_steps"),
        ema_count_threshold=_finite_nonnegative_float(recycling.get("ema_count_threshold", defaults.ema_count_threshold), "quantizer.fine.recycling.ema_count_threshold"),
        max_fraction_per_event=fraction,
        candidate_pool_multiplier=_positive_int(recycling.get("candidate_pool_multiplier", defaults.candidate_pool_multiplier), "quantizer.fine.recycling.candidate_pool_multiplier"),
        revived_cluster_size=_positive_float(recycling.get("revived_cluster_size", defaults.revived_cluster_size), "quantizer.fine.recycling.revived_cluster_size"),
        seed=_nonnegative_int(recycling.get("seed", defaults.seed), "quantizer.fine.recycling.seed"),
    )


def _file_sha256(path: Path) -> str:
    """Hash a local artifact in bounded chunks for provenance only."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit_or_unknown() -> str:
    """Return a local source revision without making provenance fatal to training."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    """Write deterministic indentation-only lifecycle provenance JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _build_dynamic_checkpoint_selector(
    config: Mapping[str, Any],
    schedule: PhaseSchedule,
) -> DynamicCheckpointSelector | None:
    """Create final-budget selection only when a target-mode dynamic phase exists."""
    if schedule.dynamic_epochs == 0:
        return None
    if schedule.budget_mode != "target":
        raise ValueError(
            "budget.mode='lagrangian' is not supported for dynamic best-budget "
            "selection; use budget.mode='target' with target_rate_final"
        )
    if schedule.target_rate_final is None or schedule.lambda_budget_final is None:
        raise RuntimeError("target-mode dynamic schedule is missing final budget controls")
    if schedule.dynamic_ramp_epochs >= schedule.dynamic_epochs:
        raise ValueError(
            "train.phases.dynamic_ramp_epochs must be smaller than "
            "train.phases.dynamic_epochs so a final-budget checkpoint can be selected"
        )
    checkpoint = _optional_mapping(config, "checkpoint")
    max_soft_rate_error = _finite_nonnegative_float(
        checkpoint.get("max_soft_rate_error", 0.03),
        "checkpoint.max_soft_rate_error",
    )
    if max_soft_rate_error > 1.0:
        raise ValueError("checkpoint.max_soft_rate_error must be in [0, 1]")
    metric = checkpoint.get("dynamic_selection_metric", "reconstruction_loss")
    if not isinstance(metric, str):
        raise TypeError("checkpoint.dynamic_selection_metric must be str")
    return DynamicCheckpointSelector(
        target_rate_final=schedule.target_rate_final,
        lambda_budget_final=schedule.lambda_budget_final,
        dynamic_ramp_epochs=schedule.dynamic_ramp_epochs,
        max_soft_rate_error=max_soft_rate_error,
        metric=metric,
    )


def _token_count_log_value(token_count: torch.Tensor) -> int | list[int]:
    """Serialize uniform or per-item hard token counts in a JSONL-safe form."""
    if token_count.ndim != 1 or token_count.numel() == 0:
        raise ValueError("token_count must be a nonempty one-dimensional tensor")
    values = token_count.detach().to(device="cpu", dtype=torch.long)
    if bool((values == values[0]).all()):
        return int(values[0].item())
    return [int(value) for value in values.tolist()]


def _read_training_settings(config: Mapping[str, Any]) -> _TrainingSettings:
    """Validate shared VQ training, loss, metric, and output settings."""
    project = _require_mapping(config, "project", "project")
    train = _require_mapping(config, "train", "train")
    loss = _optional_mapping(config, "loss")
    metrics = _optional_mapping(config, "metrics")
    output_dir_value = project.get("output_dir")
    if not isinstance(output_dir_value, (str, Path)) or not str(output_dir_value):
        raise ValueError("project.output_dir must be a non-empty filesystem path")
    output_dir = Path(output_dir_value).expanduser().resolve()
    epochs = _positive_int(train.get("epochs", 50), "train.epochs")
    learning_rate = _positive_float(train.get("learning_rate", 2e-4), "train.learning_rate")
    raw_betas = train.get("betas", (0.9, 0.99))
    if not isinstance(raw_betas, (tuple, list)) or len(raw_betas) != 2:
        raise ValueError("train.betas must be a two-item sequence")
    betas = tuple(_finite_float(value, "train.betas") for value in raw_betas)
    if not all(0.0 <= beta < 1.0 for beta in betas):
        raise ValueError("train.betas values must be in [0, 1)")
    weight_decay = _finite_nonnegative_float(
        train.get("weight_decay", 1e-4), "train.weight_decay"
    )
    warmup_epochs = _nonnegative_int(train.get("warmup_epochs", 1), "train.warmup_epochs")
    if warmup_epochs > epochs:
        raise ValueError("train.warmup_epochs must not exceed train.epochs")
    min_learning_rate = _finite_nonnegative_float(
        train.get("min_learning_rate", 0.0), "train.min_learning_rate"
    )
    if min_learning_rate > learning_rate:
        raise ValueError(
            "train.min_learning_rate must not exceed train.learning_rate"
        )
    gradient_clip_norm = _positive_float(
        train.get("gradient_clip_norm", 1.0), "train.gradient_clip_norm"
    )
    accumulate_steps = _positive_int(
        train.get("accumulate_steps", 1), "train.accumulate_steps"
    )
    log_interval = _positive_int(train.get("log_interval", 10), "train.log_interval")
    max_reconstructions = _positive_int(
        train.get("max_reconstructions", 8), "train.max_reconstructions"
    )
    amp = train.get("amp")
    if type(amp) is not bool:
        raise TypeError("train.amp must be bool")
    ssim_weight = _finite_nonnegative_float(
        loss.get("ssim_weight", 0.2), "loss.ssim_weight"
    )
    dead_code_usage_threshold = _finite_nonnegative_float(
        metrics.get("dead_code_usage_threshold", 1e-5),
        "metrics.dead_code_usage_threshold",
    )
    return _TrainingSettings(
        output_dir=output_dir,
        epochs=epochs,
        learning_rate=learning_rate,
        betas=(betas[0], betas[1]),
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        min_learning_rate=min_learning_rate,
        gradient_clip_norm=gradient_clip_norm,
        accumulate_steps=accumulate_steps,
        log_interval=log_interval,
        max_reconstructions=max_reconstructions,
        amp_requested=amp,
        ssim_weight=ssim_weight,
        dead_code_usage_threshold=dead_code_usage_threshold,
    )


def _require_mapping(
    config: Mapping[str, Any], key: str, path: str
) -> Mapping[str, Any]:
    """Read a required mapping while retaining its full configuration path."""
    value = config.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping")
    return value


def _optional_mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Read an optional mapping, defaulting only when the section is absent."""
    if key not in config:
        return {}
    value = config[key]
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a mapping")
    return value


def _positive_int(value: object, path: str) -> int:
    """Validate a positive non-boolean integer setting."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"{path} must be a positive integer")
    return value


def _nonnegative_int(value: object, path: str) -> int:
    """Validate a nonnegative non-boolean integer setting."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{path} must be a non-negative integer")
    return value


def _finite_float(value: object, path: str) -> float:
    """Validate a finite non-boolean real setting and return it as a float."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{path} must be a finite real number")
    return float(value)


def _positive_float(value: object, path: str) -> float:
    """Validate a positive finite real setting."""
    parsed = _finite_float(value, path)
    if parsed <= 0.0:
        raise ValueError(f"{path} must be positive")
    return parsed


def _finite_nonnegative_float(value: object, path: str) -> float:
    """Validate a nonnegative finite real setting."""
    parsed = _finite_float(value, path)
    if parsed < 0.0:
        raise ValueError(f"{path} must be non-negative")
    return parsed


def _resolve_device(device: torch.device | str | None) -> torch.device:
    """Select an available explicit device or the standard CUDA/CPU default."""
    selected = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device was requested but CUDA is not available")
    return selected


def _make_grad_scaler(enabled: bool) -> Any:
    """Create a CUDA GradScaler with a compatible fallback for older PyTorch."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except AttributeError:  # pragma: no cover - older supported PyTorch fallback
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _resolve_resume_path(resume_path: str | Path | None) -> Path | None:
    """Validate an optional checkpoint path before any output-dir mutation."""
    if resume_path is None:
        return None
    if not isinstance(resume_path, (str, Path)) or not str(resume_path):
        raise ValueError("resume path must be a non-empty filesystem path")
    path = Path(resume_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint does not exist: '{path}'")
    if not path.is_file():
        raise ValueError(f"Resume checkpoint must be a file: '{path}'")
    return path


def _resolve_init_checkpoint_path(init_checkpoint_path: str | Path | None) -> Path | None:
    """Validate optional weights-only initialization before output mutation."""
    if init_checkpoint_path is None:
        return None
    if not isinstance(init_checkpoint_path, (str, Path)) or not str(init_checkpoint_path):
        raise ValueError("init checkpoint path must be a non-empty filesystem path")
    path = Path(init_checkpoint_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Initialization checkpoint does not exist: '{path}'")
    if not path.is_file():
        raise ValueError(f"Initialization checkpoint must be a file: '{path}'")
    return path


def _capture_dataloader_state(
    loaders: Mapping[str, DataLoader[Any]],
) -> dict[str, dict[str, object]]:
    """Snapshot private sampler and zero-worker augmentation progression.

    ``build_dataloaders`` deliberately owns a distinct ``torch.Generator`` for
    each split, while its zero-worker wrapper tracks ``_iteration_index`` to
    seed stochastic transforms.  Global RNG restoration alone cannot recreate
    either state after process restart, so both are checkpointed at epoch
    boundaries.
    """
    states: dict[str, dict[str, object]] = {}
    for split in ("train", "val", "test"):
        loader = loaders.get(split)
        if not isinstance(loader, DataLoader):
            raise ValueError(f"cannot checkpoint missing '{split}' data loader")
        generator = getattr(loader, "generator", None)
        if not isinstance(generator, torch.Generator):
            raise ValueError(
                f"{split} data loader must expose a torch.Generator for resume"
            )
        iteration_index = getattr(loader, "_iteration_index", None)
        if type(iteration_index) is not int or iteration_index < 0:
            raise ValueError(
                f"{split} data loader must expose a non-negative _iteration_index"
            )
        states[split] = {
            "generator": generator.get_state().detach().clone(),
            "iteration_index": iteration_index,
        }
    return states


def _restore_dataloader_state(
    loaders: Mapping[str, DataLoader[Any]],
    state: Mapping[str, Any],
) -> None:
    """Restore loader generators and transform iteration counters atomically."""
    validated: list[tuple[DataLoader[Any], torch.Generator, torch.Tensor, int]] = []
    for split in ("train", "val", "test"):
        loader = loaders.get(split)
        if not isinstance(loader, DataLoader):
            raise ValueError(f"cannot restore missing '{split}' data loader")
        split_state = state.get(split)
        if not isinstance(split_state, Mapping):
            raise ValueError(f"checkpoint dataloader state is missing split '{split}'")
        saved_generator_state = split_state.get("generator")
        saved_iteration_index = split_state.get("iteration_index")
        generator = getattr(loader, "generator", None)
        if not isinstance(generator, torch.Generator):
            raise ValueError(
                f"{split} data loader must expose a torch.Generator for resume"
            )
        if not isinstance(saved_generator_state, torch.Tensor):
            raise ValueError(
                f"checkpoint dataloader state '{split}.generator' must be a tensor"
            )
        if type(saved_iteration_index) is not int or saved_iteration_index < 0:
            raise ValueError(
                "checkpoint dataloader state "
                f"'{split}.iteration_index' must be a non-negative integer"
            )
        normalized_generator_state = saved_generator_state.detach().cpu()
        try:
            probe = torch.Generator(device=generator.device)
            probe.set_state(normalized_generator_state)
        except Exception as error:
            raise ValueError(
                f"checkpoint dataloader generator state for '{split}' is invalid"
            ) from error
        if not hasattr(loader, "_iteration_index"):
            raise ValueError(
                f"{split} data loader does not support reproducible iteration resume"
            )
        validated.append(
            (loader, generator, normalized_generator_state, saved_iteration_index)
        )

    previous = [
        (
            loader,
            generator,
            generator.get_state().detach().clone(),
            getattr(loader, "_iteration_index"),
        )
        for loader, generator, _, _ in validated
    ]
    try:
        for loader, generator, saved_generator_state, saved_iteration_index in validated:
            generator.set_state(saved_generator_state)
            setattr(loader, "_iteration_index", saved_iteration_index)
    except Exception as error:
        for loader, generator, previous_generator_state, previous_iteration_index in previous:
            try:
                generator.set_state(previous_generator_state)
                setattr(loader, "_iteration_index", previous_iteration_index)
            except Exception:
                pass
        raise ValueError(
            "checkpoint dataloader state could not be restored; prior loader state was restored"
        ) from error


def _batch_limit(
    loader: DataLoader[Any],
    max_batches: int | None,
    *,
    split: str,
) -> int:
    """Return a positive exact number of batches to consume for one split."""
    available = len(loader)
    if available <= 0:
        raise ValueError(f"{split} dataset is empty")
    if max_batches is None:
        return available
    return min(available, max_batches)


def _accumulation_group_size(
    *,
    batch_index: int,
    batch_limit: int,
    accumulate_steps: int,
) -> int:
    """Return the actual number of batches in ``batch_index``'s accumulation group.

    The last group may contain fewer than ``accumulate_steps`` batches.  Dividing
    every microbatch by the configured maximum would underweight that tail group
    before its mandatory final optimizer step.
    """
    group_start = (batch_index // accumulate_steps) * accumulate_steps
    return min(accumulate_steps, batch_limit - group_start)


__all__ = ["FixedVQTrainer", "TrainingResult", "WarmupCosineScheduler"]
