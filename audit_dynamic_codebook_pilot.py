"""Validation-first audit and policy selection for the dynamic-codebook pilot.

This module never trains or mutates a checkpoint.  It deliberately separates
the validation policy decision from the one permitted final test audit so the
Tiny-ImageNet engineering pilot cannot accidentally use test quality to choose
the fine-EMA update population.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import torch

from audit_codebook_lifecycle import collect_fine_codebook_usage
from datasets.image_folder import build_dataloaders
from evaluate import evaluate_checkpoint
from evaluate_allocation import run_allocation_controls
from inference.profile import canonical_inference_context
from models.adaptive_cfrvq import AdaptiveCFRVQ
from train import build_model
from utils.checkpoint import load_checkpoint
from utils.config import load_config


_POLICIES = ("selected_ema", "all_candidate_ema", "frozen_fine")
_EXPECTED_SELECTED_VARIANT = "kmeans_only"
_EXPECTED_CENTER_HASH = "e94e19194bf852e729a847c65539c40360f71f2fd85ad124bab98cb935513bef"


class DynamicCodebookPilotError(RuntimeError):
    """Raised when immutable dynamic-pilot inputs are not trustworthy."""


def select_dynamic_policy(
    rows: Sequence[Mapping[str, object]],
    *,
    shared_full: Mapping[str, object],
    shared_full_psnr: float,
) -> dict[str, object]:
    """Select one dynamic fine-codebook policy from validation-only evidence.

    The function is intentionally pure so tests can verify the frozen
    qualification ordering without requiring images, checkpoints, or a GPU.
    ``rows`` must contain only the three validation candidates; no test metric
    participates in any branch of this decision.
    """
    if not rows:
        raise ValueError("policy selection requires at least one validation row")
    shared_active = _finite_int(shared_full.get("active_code_count"), "shared active_code_count")
    shared_perplexity = _finite_positive(shared_full.get("aggregate_perplexity"), "shared aggregate_perplexity")
    if not math.isfinite(shared_full_psnr):
        raise ValueError("shared_full_psnr must be finite")
    highest_psnr = max(_finite_number(row.get("psnr"), "psnr") for row in rows)
    qualification: dict[str, bool] = {}
    retention: dict[str, bool] = {}
    rejection_reasons: dict[str, list[str]] = {}
    eligible: list[Mapping[str, object]] = []
    for row in rows:
        policy = _policy_name(row)
        reasons: list[str] = []
        if bool(row.get("training_nonfinite")):
            reasons.append("nan_or_inf")
        if not bool(row.get("post_ramp")):
            reasons.append("checkpoint_not_post_ramp")
        if abs(_finite_number(row.get("validation_hard_rate"), "validation_hard_rate") - 0.5) > 0.005:
            reasons.append("validation_budget_miss")
        if not bool(row.get("codec_exact")):
            reasons.append("codec_not_exact")
        if str(row.get("allocation_status")) == "failed":
            reasons.append("allocation_failed")
        psnr = _finite_number(row.get("psnr"), "psnr")
        if psnr < highest_psnr - 0.10:
            reasons.append("psnr_more_than_0.10db_below_best_variant")
        if _finite_number(row.get("full_psnr"), "full_psnr") < shared_full_psnr - 0.20:
            reasons.append("full_psnr_more_than_0.20db_below_shared_full")
        quality_ok = not reasons
        qualification[policy] = quality_ok

        active = _finite_int(row.get("active_code_count"), "active_code_count")
        perplexity = _finite_positive(row.get("aggregate_perplexity"), "aggregate_perplexity")
        dead = _finite_number(row.get("zero_count_dead_fraction"), "zero_count_dead_fraction")
        retention_reasons: list[str] = []
        if active < math.ceil(shared_active * 0.50):
            retention_reasons.append("active_code_retention")
        if perplexity < shared_perplexity * 0.40:
            retention_reasons.append("perplexity_retention")
        if dead > 0.875:
            retention_reasons.append("zero_count_dead_fraction_recollapsed")
        if not bool(row.get("ema_state_consistent")):
            retention_reasons.append("embedding_ema_state_inconsistent")
        retention[policy] = not retention_reasons
        rejection_reasons[policy] = reasons + (
            [] if quality_ok else []
        ) + retention_reasons
        if quality_ok and not retention_reasons:
            eligible.append(row)
    if not eligible:
        selected: str | None = None
        status = "repair_failed"
    else:
        best_mse = min(_finite_positive(row.get("mse"), "mse") for row in eligible)
        within_one_percent = [
            row for row in eligible
            if _finite_positive(row.get("mse"), "mse") <= best_mse * 1.01
        ]
        rank = {"frozen_fine": 0, "selected_ema": 1, "all_candidate_ema": 2}
        chosen = min(
            within_one_percent,
            key=lambda row: (rank[_policy_name(row)], _finite_positive(row.get("mse"), "mse")),
        )
        selected = _policy_name(chosen)
        status = "pass"
    return {
        "selected_policy": selected,
        "selection_status": status,
        "quality_eligibility": qualification,
        "codebook_retention": retention,
        "rejection_reasons": rejection_reasons,
        "selection_rule": "lowest_validation_mse_then_simplicity_within_1pct",
    }


def verify_shared_input(
    *,
    shared_checkpoint: str | Path,
    expected_checkpoint_sha256: str | None = None,
) -> dict[str, str]:
    """Verify the selected K-means-only shared-full branch before training.

    The selection record is discovered relative to the supplied checkpoint,
    avoiding a hard-coded pilot root while still enforcing the frozen variant
    and the requested initial-centre semantic hash.
    """
    checkpoint = Path(shared_checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"shared checkpoint does not exist: '{checkpoint}'")
    if checkpoint.parent.name != "checkpoints":
        raise DynamicCodebookPilotError("shared checkpoint must be inside a checkpoints directory")
    selection_path = checkpoint.parent.parent.parent / "codebook_selection.json"
    selection = _read_json(selection_path)
    if selection.get("selected_variant") != _EXPECTED_SELECTED_VARIANT:
        raise DynamicCodebookPilotError("shared selection must choose 'kmeans_only'")
    observed_sha = _sha256(checkpoint)
    stored_sha = selection.get("selected_checkpoint_sha256")
    if stored_sha != observed_sha:
        raise DynamicCodebookPilotError("selected shared checkpoint SHA256 does not match codebook_selection.json")
    if expected_checkpoint_sha256 is not None and observed_sha != expected_checkpoint_sha256:
        raise DynamicCodebookPilotError("shared checkpoint SHA256 does not match the required caller value")
    centers_hash = selection.get("initial_centers_sha256")
    if centers_hash != _EXPECTED_CENTER_HASH:
        raise DynamicCodebookPilotError("selected shared initial-centre semantic hash is not the frozen kmeans_only hash")
    return {
        "shared_checkpoint": str(checkpoint),
        "shared_checkpoint_sha256": observed_sha,
        "selection_path": str(selection_path),
        "initial_centers_semantic_hash": _EXPECTED_CENTER_HASH,
    }


def run_validation_audit(root: str | Path, *, device: str | torch.device) -> dict[str, object]:
    """Evaluate all three dynamic branches and choose a policy from validation.

    Canonical schema-v2 calibration and TokenPacket decode produce each
    candidate's quality row.  Allocation and lifecycle use a B=1 canonical
    context, so their masks are the same family of masks used by the official
    packet metrics.
    """
    pilot_root = _fresh_or_existing_root(root)
    metadata = _read_json(pilot_root / "pilot_metadata.json")
    runtime_device = _resolve_device(device)
    shared_path = Path(_required_string(metadata, "shared_checkpoint"))
    shared_config = _load_config_for_checkpoint(shared_path)
    manifest_dir = Path(_required_string(metadata, "manifest_dir"))
    shared_model = _load_model(shared_config, shared_path, runtime_device)
    shared_full = _collect_usage(shared_model, shared_config, manifest_dir, runtime_device, gate_mode="full", assignment_scope="all_candidates")
    shared_full_evaluation = _evaluate(
        config=shared_config,
        checkpoint=shared_path,
        split="val",
        output=pilot_root / "validation" / "shared_full",
        device=runtime_device,
        mode="full",
    )
    rows: list[dict[str, object]] = []
    for policy in _POLICIES:
        run_dir = pilot_root / policy
        checkpoint = run_dir / "checkpoints" / "best_budget.pt"
        config = _load_config_for_checkpoint(checkpoint)
        calibration = _evaluate(
            config=config,
            checkpoint=checkpoint,
            split="val",
            output=run_dir / "validation" / "calibration",
            device=runtime_device,
            mode="dynamic",
            calibrate=True,
        )
        threshold_path = Path(calibration["threshold_calibration_path"])
        official = _evaluate(
            config=config,
            checkpoint=checkpoint,
            split="val",
            output=run_dir / "validation" / "official",
            device=runtime_device,
            mode="dynamic",
            threshold_file=threshold_path,
            official=True,
        )
        full = _evaluate(
            config=config,
            checkpoint=checkpoint,
            split="val",
            output=run_dir / "validation" / "full",
            device=runtime_device,
            mode="full",
        )
        model = _load_model(config, checkpoint, runtime_device)
        calibration_payload = _read_json(threshold_path)
        threshold = _finite_number(calibration_payload.get("threshold"), "threshold")
        allocation = _allocation(
            model, config, manifest_dir, runtime_device, threshold,
            output=run_dir / "validation" / "allocation", split="val", bootstrap_draws=2000,
        )
        candidates = _collect_usage(model, config, manifest_dir, runtime_device, gate_mode="dynamic", threshold=threshold, assignment_scope="all_candidates")
        selected = _collect_usage(model, config, manifest_dir, runtime_device, gate_mode="dynamic", threshold=threshold, assignment_scope="selected")
        row = {
            "policy": policy,
            "mse": float(official["metrics"]["mse_mean"]),
            "psnr": float(official["metrics"]["psnr_mean"]),
            "ssim": float(official["metrics"]["ssim_mean"]),
            "validation_hard_rate": float(calibration_payload["achieved_validation_rate"]),
            "average_validation_tokens": float(calibration_payload["average_validation_tokens"]),
            "codec_exact": float(official["metrics"].get("direct_packet_max_abs_error", math.inf)) == 0.0,
            "allocation_status": allocation["allocation_status"],
            "full_psnr": float(full["metrics"]["psnr_mean"]),
            "active_code_count": int(candidates["active_code_count"]),
            "aggregate_perplexity": float(candidates["aggregate_perplexity"]),
            "zero_count_dead_fraction": float(candidates["zero_count_dead_fraction"]),
            "ema_state_consistent": _ema_state_consistent(model.fine_quantizer),
            "training_nonfinite": _contains_nonfinite(run_dir),
            "post_ramp": _best_budget_is_post_ramp(checkpoint, config),
            "fine_codebook_drift_l2": _fine_center_drift(shared_model, model),
            "selected_usage": selected,
            "all_candidate_usage": candidates,
            "checkpoint_sha256": _sha256(checkpoint),
            "parent_shared_checkpoint_sha256": _sha256(shared_path),
            "threshold_file": str(threshold_path),
            "threshold": threshold,
            "validation_allocation": allocation,
            "official_metrics_path": str(official["metrics_path"]),
        }
        rows.append(row)
    selection = select_dynamic_policy(
        rows,
        shared_full=shared_full,
        shared_full_psnr=float(shared_full_evaluation["metrics"]["psnr_mean"]),
    )
    selection.update(
        {
            "val_metrics": rows,
            "shared_full": shared_full,
            "shared_full_psnr": float(shared_full_evaluation["metrics"]["psnr_mean"]),
            "parent_shared_checkpoint_sha256": _sha256(shared_path),
            "manifest_hash": _sha256(manifest_dir / "val.jsonl"),
            "git_commit": _git_commit(),
        }
    )
    _write_json(pilot_root / "dynamic_policy_selection.json", selection)
    return selection


def run_final_audit(
    root: str | Path,
    *,
    device: str | torch.device,
    fixed_checkpoint: str | Path | None = None,
) -> dict[str, object]:
    """Run test evaluation after the validation decision and static branches exist."""
    pilot_root = _fresh_or_existing_root(root)
    selection = _read_json(pilot_root / "dynamic_policy_selection.json")
    if selection.get("selection_status") != "pass" or not isinstance(selection.get("selected_policy"), str):
        raise DynamicCodebookPilotError("test audit requires a passing validation policy selection")
    policy = str(selection["selected_policy"])
    runtime_device = _resolve_device(device)
    metadata = _read_json(pilot_root / "pilot_metadata.json")
    manifest_dir = Path(_required_string(metadata, "manifest_dir"))
    shared_path = Path(_required_string(metadata, "shared_checkpoint"))
    dynamic_checkpoint = pilot_root / policy / "checkpoints" / "best_budget.pt"
    dynamic_config = _load_config_for_checkpoint(dynamic_checkpoint)
    threshold_path = pilot_root / policy / "validation" / "calibration" / "threshold_calibration.json"
    dynamic = _evaluate(
        config=dynamic_config, checkpoint=dynamic_checkpoint, split="test",
        output=pilot_root / "test" / "selected_dynamic", device=runtime_device,
        mode="dynamic", threshold_file=threshold_path, official=True,
    )
    # Decode the packets written by the official pass independently.  The
    # evaluator verifies filename/manifest ID agreement before it calls the
    # decoder, so this is a genuine saved-token audit rather than a repeated
    # forward reconstruction.
    saved_token_decode = _evaluate(
        config=dynamic_config,
        checkpoint=dynamic_checkpoint,
        split="test",
        output=pilot_root / "test" / "saved_token_decode",
        device=runtime_device,
        mode="decode_from_saved_tokens",
        tokens_path=pilot_root / "test" / "selected_dynamic" / "tokens",
    )
    dynamic_model = _load_model(dynamic_config, dynamic_checkpoint, runtime_device)
    threshold = _finite_number(_read_json(threshold_path).get("threshold"), "threshold")
    allocation = _allocation(
        dynamic_model, dynamic_config, manifest_dir, runtime_device, threshold,
        output=pilot_root / "test" / "allocation", split="test", bootstrap_draws=2000,
    )
    dynamic_full = _evaluate(
        config=dynamic_config, checkpoint=dynamic_checkpoint, split="test",
        output=pilot_root / "test" / "dynamic_full", device=runtime_device, mode="full",
    )
    static_results: dict[str, Mapping[str, object]] = {}
    for name in ("static_192", "static_200"):
        checkpoint = pilot_root / name / "checkpoints" / "best.pt"
        config = _load_config_for_checkpoint(checkpoint)
        static_results[name] = _evaluate(
            config=config, checkpoint=checkpoint, split="test", output=pilot_root / "test" / name,
            device=runtime_device, mode="static",
        )
    shared_config = _load_config_for_checkpoint(shared_path)
    shared_coarse = _evaluate(config=shared_config, checkpoint=shared_path, split="test", output=pilot_root / "test" / "shared_coarse", device=runtime_device, mode="coarse")
    shared_full = _evaluate(config=shared_config, checkpoint=shared_path, split="test", output=pilot_root / "test" / "shared_full", device=runtime_device, mode="full")
    fixed_result: Mapping[str, object] | None = None
    if fixed_checkpoint is not None:
        fixed_path = Path(fixed_checkpoint).expanduser().resolve()
        fixed_config = _load_config_for_checkpoint(fixed_path)
        fixed_config["data"] = dict(fixed_config["data"])
        fixed_config["data"]["manifest_dir"] = str(manifest_dir)
        fixed_result = _evaluate(
            config=fixed_config,
            checkpoint=fixed_path,
            split="test",
            output=pilot_root / "test" / "fixed",
            device=runtime_device,
            mode="fixed_vq",
        )
    dynamic_usage = _collect_usage(
        dynamic_model,
        dynamic_config,
        manifest_dir,
        runtime_device,
        gate_mode="dynamic",
        threshold=threshold,
        assignment_scope="all_candidates",
        split="test",
    )
    token_std = float(dynamic["metrics"]["token_std"])
    hard_rate = float(dynamic["metrics"]["gate_rate"])
    codec_pass = float(dynamic["metrics"].get("direct_packet_max_abs_error", math.inf)) == 0.0
    allocation_status = str(allocation["allocation_status"])
    budget_pass = abs(hard_rate - 0.5) <= 0.02
    static_192_psnr = float(static_results["static_192"]["metrics"]["psnr_mean"])
    dynamic_psnr = float(dynamic["metrics"]["psnr_mean"])
    if not codec_pass or not budget_pass or allocation_status == "failed":
        recommendation = "investigate_dynamic_codebook_update"
    elif dynamic_psnr >= static_192_psnr or allocation_status in {"strong", "weak"}:
        recommendation = "proceed_target_dataset_pilot"
    else:
        recommendation = "keep_original_dynamic_and_report_codebook_limitation"
    decision = {
        "selected_policy": policy,
        "codec_pass": codec_pass,
        "budget_pass": budget_pass,
        "canonical_inference": True,
        "allocation_status": allocation_status,
        "dynamic_token_std": token_std,
        "dynamic_all_candidate_active_codes": int(dynamic_usage["active_code_count"]),
        "dynamic_all_candidate_perplexity": float(dynamic_usage["aggregate_perplexity"]),
        "dynamic_zero_count_dead_fraction": float(dynamic_usage["zero_count_dead_fraction"]),
        "shared_full_psnr": float(shared_full["metrics"]["psnr_mean"]),
        "shared_coarse_psnr": float(shared_coarse["metrics"]["psnr_mean"]),
        "selected_dynamic_psnr": dynamic_psnr,
        "static_192_psnr": static_192_psnr,
        "static_200_psnr": float(static_results["static_200"]["metrics"]["psnr_mean"]),
        "recommendation": recommendation,
        "test_manifest_hash": _sha256(manifest_dir / "test.jsonl"),
        "selected_checkpoint_sha256": _sha256(dynamic_checkpoint),
        "parent_shared_checkpoint_sha256": _sha256(shared_path),
        "outputs": {
            "official_metrics": str(Path(dynamic["metrics_path"])),
            "per_image": str(Path(dynamic["per_image_path"])),
            "allocation": allocation,
            "static": {name: str(result["metrics_path"]) for name, result in static_results.items()},
        },
    }
    _write_current_code_metrics(
        pilot_root / "test" / "current_code_metrics.csv",
        {
            "fixed": fixed_result,
            "shared_coarse": shared_coarse,
            "shared_full": shared_full,
            "selected_dynamic": dynamic,
            "saved_token_decode": saved_token_decode,
            "dynamic_full": dynamic_full,
            "static_192": static_results["static_192"],
            "static_200": static_results["static_200"],
        },
    )
    decision["outputs"]["current_code_metrics"] = str(pilot_root / "test" / "current_code_metrics.csv")
    decision["outputs"]["saved_token_decode"] = str(saved_token_decode["metrics_path"])
    if fixed_result is not None:
        decision["outputs"]["fixed"] = str(fixed_result["metrics_path"])
    _write_json(pilot_root / "decision.json", decision)
    return decision


def _evaluate(*, config: Mapping[str, Any], checkpoint: Path, split: str, output: Path, device: torch.device, mode: str, calibrate: bool = False, threshold_file: Path | None = None, tokens_path: Path | None = None, official: bool = False) -> dict[str, object]:
    """Call the existing non-mutating evaluator and normalize its result."""
    # A pilot audit can be interrupted after a long canonical packet pass.
    # Reuse only a *complete* evaluator artifact; an incomplete directory is
    # deliberately rejected rather than silently overwritten.  This preserves
    # the validation-only decision while making the orchestration script safe
    # to resume after an infrastructure interruption.
    metrics_path = output / "metrics.json"
    per_image_path = output / "per_image.csv"
    calibration_path = output / "threshold_calibration.json"
    if output.exists():
        if metrics_path.is_file() and per_image_path.is_file() and (not calibrate or calibration_path.is_file()):
            metrics = _read_json(metrics_path)
            return {
                "metrics": metrics,
                "metrics_path": str(metrics_path),
                "per_image_path": str(per_image_path),
                "threshold_calibration_path": str(calibration_path) if calibrate else None,
            }
        raise FileExistsError(
            f"audit output exists but is incomplete; preserve it and choose a new output path: '{output}'"
        )
    result = evaluate_checkpoint(
        config, checkpoint, split=split, output_dir=output, device=device, gate_mode=mode,
        calibrate_threshold=calibrate, threshold_file=threshold_file,
        tokens_path=tokens_path, inference_profile="canonical", official=official,
    )
    return {
        "metrics": dict(result.metrics), "metrics_path": str(result.metrics_path),
        "per_image_path": str(result.per_image_path),
        "threshold_calibration_path": None if result.threshold_calibration_path is None else str(result.threshold_calibration_path),
    }


def _allocation(model: AdaptiveCFRVQ, config: Mapping[str, Any], manifest_dir: Path, device: torch.device, threshold: float, *, output: Path, split: str, bootstrap_draws: int) -> dict[str, object]:
    """Run one B=1 deterministic allocation audit without touching EMA buffers."""
    summary_path = output / "summary.json"
    if summary_path.is_file():
        # As with evaluator artifacts, reuse only a complete prior audit on
        # resume.  The summary is the canonical machine-readable result of
        # ``run_allocation_controls`` and avoids recomputing 400 image pairs.
        summary = _read_json(summary_path)
        if "allocation_status" not in summary:
            raise DynamicCodebookPilotError(f"allocation summary is incomplete: '{summary_path}'")
        return summary
    if output.exists():
        raise FileExistsError(
            f"allocation output exists but has no complete summary; preserve it and choose a new path: '{output}'"
        )
    audit_config = deepcopy(dict(config))
    audit_config["data"] = dict(audit_config["data"])
    audit_config["data"]["manifest_dir"] = str(manifest_dir)
    audit_config["data"]["batch_size"] = 1
    audit_config["data"]["num_workers"] = 0
    if split not in {"val", "test"}:
        raise ValueError("allocation split must be val or test")
    loader = build_dataloaders(audit_config)[split]
    with canonical_inference_context(model, device):
        result = run_allocation_controls(
            model, loader, threshold=threshold, device=device, output_dir=output,
            bootstrap_draws=bootstrap_draws,
        )
    return {"allocation_status": str(result["allocation_status"]), **result}


def _collect_usage(
    model: AdaptiveCFRVQ,
    config: Mapping[str, Any],
    manifest_dir: Path,
    device: torch.device,
    *,
    gate_mode: str,
    assignment_scope: str,
    threshold: float | None = None,
    split: str = "val",
) -> dict[str, Any]:
    """Aggregate code assignments on exactly the requested evaluation split."""
    audit_config = deepcopy(dict(config))
    audit_config["data"] = dict(audit_config["data"])
    audit_config["data"]["manifest_dir"] = str(manifest_dir)
    audit_config["data"]["batch_size"] = 1
    audit_config["data"]["num_workers"] = 0
    if split not in {"val", "test"}:
        raise ValueError("usage collection split must be val or test")
    loader = build_dataloaders(audit_config)[split]
    with canonical_inference_context(model, device):
        return collect_fine_codebook_usage(
            model, [loader], device=device, gate_mode=gate_mode, threshold=threshold,
            assignment_scope=assignment_scope,
        )


def _load_config_for_checkpoint(checkpoint: Path) -> dict[str, Any]:
    """Load a historical training config with evaluator-only compatibility defaults."""
    payload = load_checkpoint(checkpoint, map_location="cpu")
    config = payload.get("config")
    if not isinstance(config, Mapping):
        raise DynamicCodebookPilotError(f"checkpoint lacks config: '{checkpoint}'")
    resolved = deepcopy(dict(config))
    # The selected shared-full pilot predates the optional evaluator section.
    # These fields only bound visualization output; they do not alter model
    # architecture, data transforms, checkpoint selection, or token semantics.
    evaluation = resolved.get("evaluation")
    if evaluation is None:
        resolved["evaluation"] = {"max_reconstructions": 8}
    elif not isinstance(evaluation, Mapping):
        raise DynamicCodebookPilotError("checkpoint evaluation configuration must be a mapping")
    return resolved


def _load_model(config: Mapping[str, Any], checkpoint: Path, device: torch.device) -> AdaptiveCFRVQ:
    model = build_model(config).to(device)
    if not isinstance(model, AdaptiveCFRVQ):
        raise DynamicCodebookPilotError(f"checkpoint is not adaptive: '{checkpoint}'")
    payload = load_checkpoint(checkpoint, map_location="cpu")
    state = payload.get("model")
    if not isinstance(state, Mapping):
        raise DynamicCodebookPilotError(f"checkpoint lacks model state: '{checkpoint}'")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _ema_state_consistent(quantizer: Any) -> bool:
    counts = quantizer.ema_cluster_size.detach().float()
    total = counts.sum()
    smoothed = ((counts + quantizer.epsilon) / (total + quantizer.codebook_size * quantizer.epsilon) * total).clamp_min(quantizer.epsilon)
    expected = quantizer.ema_embed.detach().float() / smoothed[:, None]
    return bool(torch.isfinite(expected).all() and torch.allclose(quantizer.embedding.weight.detach().float(), expected, atol=2e-5, rtol=2e-5))


def _fine_center_drift(reference: AdaptiveCFRVQ, candidate: AdaptiveCFRVQ) -> float:
    return float((reference.fine_quantizer.embedding.weight.detach().float() - candidate.fine_quantizer.embedding.weight.detach().float()).norm(dim=1).mean().item())


def _best_budget_is_post_ramp(checkpoint: Path, config: Mapping[str, Any]) -> bool:
    payload = load_checkpoint(checkpoint, map_location="cpu")
    phases = config.get("train", {}).get("phases", {}) if isinstance(config.get("train"), Mapping) else {}
    ramp = phases.get("dynamic_ramp_epochs") if isinstance(phases, Mapping) else None
    return payload.get("phase_name") == "dynamic" and type(payload.get("epoch_in_phase")) is int and type(ramp) is int and int(payload["epoch_in_phase"]) >= ramp


def _contains_nonfinite(run_dir: Path) -> bool:
    for name in ("logs/train.jsonl", "logs/epochs.jsonl"):
        path = run_dir / name
        if not path.is_file() or "nan" in path.read_text(encoding="utf-8").lower() or "inf" in path.read_text(encoding="utf-8").lower():
            return True
    return False


def _fresh_or_existing_root(root: str | Path) -> Path:
    path = Path(root).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"pilot root does not exist: '{path}'")
    return path


def _policy_name(row: Mapping[str, object]) -> str:
    value = row.get("policy")
    if value not in _POLICIES:
        raise ValueError("policy must be selected_ema, all_candidate_ema, or frozen_fine")
    return str(value)


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{label} must be finite")
    return float(value)


def _finite_positive(value: object, label: str) -> float:
    result = _finite_number(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be positive")
    return result


def _finite_int(value: object, label: str) -> int:
    numeric = _finite_number(value, label)
    if numeric < 0.0 or numeric != int(numeric):
        raise ValueError(f"{label} must be a nonnegative integer")
    return int(numeric)


def _required_string(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise DynamicCodebookPilotError(f"pilot metadata requires nonempty string '{key}'")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DynamicCodebookPilotError(f"could not read JSON '{path}': {error}") from error
    if not isinstance(value, dict):
        raise DynamicCodebookPilotError(f"JSON must be an object: '{path}'")
    return value


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_current_code_metrics(
    path: Path,
    results: Mapping[str, Mapping[str, object] | None],
) -> None:
    """Write the unified, non-paired test table without inventing metrics."""
    fields = (
        "run", "mse", "psnr", "ssim", "token_mean", "mask_bits_mean",
        "core_bits_mean", "official", "metric_source", "metrics_path",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, result in results.items():
            if result is None:
                continue
            metrics = result["metrics"]
            if not isinstance(metrics, Mapping):  # Defensive after _evaluate.
                raise DynamicCodebookPilotError(f"metrics are not a mapping for '{name}'")
            writer.writerow({
                "run": name,
                "mse": metrics.get("mse_mean"),
                "psnr": metrics.get("psnr_mean"),
                "ssim": metrics.get("ssim_mean"),
                "token_mean": metrics.get("token_mean"),
                "mask_bits_mean": metrics.get("mask_bits_mean"),
                "core_bits_mean": metrics.get("core_bits_mean"),
                "official": metrics.get("official"),
                "metric_source": metrics.get("metric_source"),
                "metrics_path": result.get("metrics_path"),
            })


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _resolve_device(device: str | torch.device) -> torch.device:
    value = torch.device(device)
    if value.type == "cuda" and not torch.cuda.is_available():
        raise DynamicCodebookPilotError("CUDA was requested but is unavailable to PyTorch")
    return value


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit controlled dynamic fine-codebook pilot branches.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stage", choices=("validate", "final"), default="final")
    parser.add_argument("--verify-shared-checkpoint")
    parser.add_argument("--fixed-checkpoint")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.verify_shared_checkpoint:
        print(json.dumps(verify_shared_input(shared_checkpoint=args.verify_shared_checkpoint), sort_keys=True))
        return 0
    result = (
        run_validation_audit(args.root, device=args.device)
        if args.stage == "validate"
        else run_final_audit(args.root, device=args.device, fixed_checkpoint=args.fixed_checkpoint)
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["DynamicCodebookPilotError", "run_final_audit", "run_validation_audit", "select_dynamic_policy", "verify_shared_input"]
