"""Read-only decision audit for an existing CA-CFRVQ pilot.

The audit deliberately has no optimizer, training loop, or calibration write
path.  It hashes inputs, evaluates loaded checkpoints in ``eval``/``no_grad``
mode, and creates a fresh ``decision_audit`` directory below the selected pilot
root.  Existing metrics, token packets, checkpoints, and calibration files are
never overwritten.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from copy import deepcopy
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import numpy as np
import torch

from audit_codebook_lifecycle import (
    classify_codebook_lifecycle,
    collect_fine_codebook_usage,
)
from audit_gate_stability import (
    bootstrap_threshold_stability,
    collect_gate_scores,
    compare_score_runs,
    is_operational_collapse,
    score_distribution_report,
)
from compression.format import load_packet
from datasets.image_folder import build_dataloaders
from evaluate import EvaluationResult, evaluate_checkpoint
from evaluate_allocation import run_allocation_controls
from metrics.token_metrics import deterministic_static_mask
from models.adaptive_cfrvq import AdaptiveCFRVQ
from train import build_model
from utils.checkpoint import load_checkpoint


class AuditError(RuntimeError):
    """Raised when immutable pilot inputs cannot support a trustworthy audit."""


@dataclass(frozen=True)
class CheckpointArtifact:
    """One discovered compatible checkpoint and its frozen saved configuration."""

    label: str
    path: Path
    config: dict[str, Any]
    source_root: Path
    resolved_config_path: Path | None


def decide_next_prompt(
    *,
    codec_pass: bool,
    budget_pass: bool,
    fp32_deterministic: bool,
    gate_allocation_status: str,
    codebook_classification: str,
) -> str:
    """Choose exactly one next branch using the specified safety precedence."""
    if not codec_pass:
        return "investigate_quantizer"
    if not fp32_deterministic:
        return "repair_inference_determinism"
    if gate_allocation_status == "failed":
        return "repair_gate_ranking"
    if gate_allocation_status not in {"strong", "weak"}:
        return "investigate_quantizer"
    if codebook_classification in {"shared_full_collapse", "dynamic_update_collapse"}:
        return "repair_codebook"
    if codebook_classification == "selected_distribution_concentration" and budget_pass:
        return "proceed_target_dataset_pilot"
    return "investigate_quantizer"


def discover_checkpoints(
    pilot_root: str | Path,
    baseline_root: str | Path,
) -> dict[str, CheckpointArtifact]:
    """Discover pilot checkpoints by saved config/role rather than fixed paths."""
    primary = _existing_directory(pilot_root, "pilot_root")
    baseline = _existing_directory(baseline_root, "baseline_root")
    roots = (primary, baseline)
    candidates: list[CheckpointArtifact] = []
    for root_index, root in enumerate(roots):
        for path in sorted(root.rglob("*.pt")):
            try:
                payload = load_checkpoint(path, map_location="cpu")
            except Exception:
                continue
            config = payload.get("config")
            if not isinstance(config, Mapping):
                continue
            copied = deepcopy(dict(config))
            role = _checkpoint_role(path, copied)
            if role is None:
                continue
            resolved = path.parent.parent / "resolved_config.yaml"
            candidates.append(
                CheckpointArtifact(
                    label=role,
                    path=path.resolve(),
                    config=copied,
                    source_root=root,
                    resolved_config_path=resolved if resolved.is_file() else None,
                )
            )
    required = ("fixed", "shared", "static_192", "dynamic")
    discovered: dict[str, CheckpointArtifact] = {}
    for label in ("fixed", "shared", "static_192", "static_200", "dynamic"):
        matching = [candidate for candidate in candidates if candidate.label == label]
        if not matching:
            continue
        discovered[label] = min(matching, key=lambda item: _artifact_sort_key(item, primary))
    missing = [label for label in required if label not in discovered]
    if missing:
        raise AuditError("could not discover required checkpoint(s): " + ", ".join(missing))
    return discovered


def run_decision_audit(
    *,
    pilot_root: str | Path,
    baseline_root: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run the complete immutable pilot audit and return ``decision.json`` data."""
    primary = _existing_directory(pilot_root, "pilot_root")
    baseline = _existing_directory(baseline_root, "baseline_root")
    runtime_device = _resolve_device(device)
    destination = primary / "decision_audit"
    if destination.exists():
        raise FileExistsError(f"decision audit output already exists; refusing to overwrite: '{destination}'")
    artifacts = discover_checkpoints(primary, baseline)
    dynamic = artifacts["dynamic"]
    manifest_dir = _manifest_dir_from_config(dynamic.config)
    threshold_path = _discover_threshold_file(primary, dynamic)
    threshold_payload = _read_json(threshold_path, "threshold calibration")
    threshold = _finite_probability(threshold_payload.get("threshold"), "threshold_calibration.threshold")
    if threshold_payload.get("split") != "val":
        raise AuditError("dynamic threshold file must originate from validation calibration")

    destination.mkdir(parents=True, exist_ok=False)
    checkpoint_hashes_before = {label: _sha256_file(artifact.path) for label, artifact in artifacts.items()}
    provenance = _provenance(
        primary=primary,
        baseline=baseline,
        artifacts=artifacts,
        manifest_dir=manifest_dir,
        threshold_path=threshold_path,
        destination=destination,
        device=runtime_device,
    )
    _write_json(destination / "provenance.json", provenance)

    evaluations = _run_current_code_evaluations(
        artifacts=artifacts,
        manifest_dir=manifest_dir,
        threshold_path=threshold_path,
        pilot_root=primary,
        destination=destination / "current_evaluations",
        device=runtime_device,
    )
    current_metrics = _write_current_metrics(destination, evaluations, artifacts)
    _write_merged_per_image(destination / "per_image_merged.csv", evaluations)

    dynamic_model = _load_adaptive_model(dynamic, manifest_dir, runtime_device)
    dynamic_config = _config_for_manifest(dynamic.config, manifest_dir)
    state_before = _module_state_hash(dynamic_model)
    loaders = build_dataloaders(dynamic_config)
    allocation = run_allocation_controls(
        dynamic_model,
        loaders["test"],
        threshold=threshold,
        device=runtime_device,
        output_dir=destination / "allocation",
    )
    gate_stability = _run_gate_stability(
        model=dynamic_model,
        config=dynamic_config,
        threshold=threshold,
        device=runtime_device,
        destination=destination,
    )
    codec = _verify_codec(
        model=dynamic_model,
        loader=loaders["test"],
        tokens_dir=_discover_tokens_dir(primary),
        threshold=threshold,
        device=runtime_device,
    )
    if _module_state_hash(dynamic_model) != state_before:
        raise AuditError("dynamic model state changed during a read-only audit stage")

    lifecycle = _run_codebook_lifecycle(
        artifacts=artifacts,
        manifest_dir=manifest_dir,
        threshold=threshold,
        device=runtime_device,
        destination=destination,
    )
    checkpoint_hashes_after = {label: _sha256_file(artifact.path) for label, artifact in artifacts.items()}
    if checkpoint_hashes_after != checkpoint_hashes_before:
        raise AuditError("a checkpoint SHA256 changed during the audit")

    allocation_summary = allocation["summary"]
    allocation_status = str(allocation_summary["allocation_status"])
    dynamic_metrics = evaluations["dynamic"].metrics
    calibration_rate = _finite_number(
        threshold_payload.get("actual_average_hard_rate"), "threshold_calibration.actual_average_hard_rate"
    )
    budget_pass = abs(calibration_rate - 0.5) <= 0.02
    fp32_deterministic = bool(gate_stability["fp32_deterministic"])
    codec_pass = bool(codec["pass"])
    score_compression = bool(gate_stability["score_report"]["score_compression"])
    operational_collapse = is_operational_collapse(
        token_counts=np.asarray(_load_csv_token_counts(evaluations["dynamic"].per_image_path), dtype=np.int64),
        allocation_status=allocation_status,
    )
    lifecycle_classification = str(lifecycle["classification"])
    recommended = decide_next_prompt(
        codec_pass=codec_pass,
        budget_pass=budget_pass,
        fp32_deterministic=fp32_deterministic,
        gate_allocation_status=allocation_status,
        codebook_classification=lifecycle_classification,
    )
    blockers: list[str] = []
    warnings: list[str] = []
    if not codec_pass:
        blockers.append("direct dynamic reconstruction and TokenPacket decode did not agree")
    if not fp32_deterministic:
        blockers.append("FP32 gate masks or per-image token counts varied across batch sizes")
    if allocation_status == "failed":
        blockers.append("equal-budget allocation controls did not establish dynamic ranking benefit")
    if not budget_pass:
        blockers.append("existing validation calibration misses target rho=0.50 by more than 0.02")
    if score_compression:
        warnings.append("gate probability P99-P01 is below 0.02; inspect score margins separately from hard allocation")
    if bool(gate_stability.get("amp_sensitive")):
        warnings.append("AMP diagnostic flipped at least one calibrated hard mask; formal path remains FP32")
    if int(allocation_summary.get("swapped_excluded_singleton_count", 0)):
        warnings.append("swapped control excluded singleton selected-count buckets because no different equal-budget donor exists")
    if lifecycle_classification == "mixed":
        warnings.append("fine-codebook lifecycle evidence is mixed; raw aggregate counts are retained in codebook_lifecycle.json")
    decision = {
        "codec_pass": codec_pass,
        "budget_pass": budget_pass,
        "gate_allocation_status": allocation_status,
        "score_compression": score_compression,
        "operational_collapse": operational_collapse,
        "fp32_deterministic": fp32_deterministic,
        "amp_sensitive": bool(gate_stability.get("amp_sensitive")),
        "codebook_classification": lifecycle_classification,
        "shared_full_active_codes": lifecycle["evidence"]["shared_full_active_codes"],
        "dynamic_all_candidate_active_codes": lifecycle["evidence"]["dynamic_all_candidate_active_codes"],
        "dynamic_selected_active_codes": lifecycle["evidence"]["dynamic_selected_active_codes"],
        "current_code_metric_table": str(current_metrics["csv"]),
        "blockers": blockers,
        "warnings": warnings,
        "recommended_next_prompt": recommended,
        "reproducibility_warning": bool(provenance["git_dirty"]),
        "inputs": provenance["inputs"],
        "outputs": {
            "allocation": allocation,
            "gate_stability": str(destination / "gate_stability.json"),
            "codebook_lifecycle": str(destination / "codebook_lifecycle.json"),
            "current_code_metrics": str(current_metrics["json"]),
            "per_image_merged": str(destination / "per_image_merged.csv"),
        },
        "current_dynamic_metrics": dict(dynamic_metrics),
    }
    _write_json(destination / "decision.json", decision)
    return decision


def _checkpoint_role(path: Path, config: Mapping[str, Any]) -> str | None:
    model = config.get("model")
    experiment = config.get("experiment")
    model_name = model.get("name") if isinstance(model, Mapping) else None
    experiment_name = str(experiment.get("name", "")).lower() if isinstance(experiment, Mapping) else ""
    lowered_path = str(path).lower()
    if model_name == "fixed_vq" and path.name == "best.pt":
        return "fixed"
    if model_name != "adaptive_cfrvq":
        return None
    if path.name == "shared_pretrain.pt":
        return "shared"
    gate = model.get("gate") if isinstance(model, Mapping) else None
    mode = gate.get("mode") if isinstance(gate, Mapping) else None
    if mode == "dynamic" and path.name == "best_budget.pt":
        return "dynamic"
    if mode == "static" and path.name == "best.pt":
        if "200" in experiment_name or "200" in lowered_path:
            return "static_200"
        return "static_192"
    return None


def _artifact_sort_key(artifact: CheckpointArtifact, primary: Path) -> tuple[int, int, str]:
    """Prefer primary-root dynamic artifacts and canonical checkpoint names."""
    source_penalty = 0 if artifact.source_root == primary else 1
    name_priority = {"best_budget.pt": 0, "shared_pretrain.pt": 0, "best.pt": 0}.get(artifact.path.name, 1)
    return source_penalty, name_priority, str(artifact.path)


def _run_current_code_evaluations(
    *,
    artifacts: Mapping[str, CheckpointArtifact],
    manifest_dir: Path,
    threshold_path: Path,
    pilot_root: Path,
    destination: Path,
    device: torch.device,
) -> dict[str, EvaluationResult]:
    destination.mkdir(parents=True, exist_ok=False)
    jobs: list[tuple[str, CheckpointArtifact, str | None, dict[str, Any]]] = [
        ("fixed", artifacts["fixed"], None, {}),
        ("shared_coarse", artifacts["shared"], "coarse", {}),
        ("shared_full", artifacts["shared"], "full", {}),
        ("static_192", artifacts["static_192"], "static", {}),
        ("dynamic_coarse", artifacts["dynamic"], "coarse", {}),
        ("dynamic", artifacts["dynamic"], "dynamic", {"threshold_file": threshold_path}),
        ("dynamic_full", artifacts["dynamic"], "full", {}),
        (
            "dynamic_saved_tokens",
            artifacts["dynamic"],
            None,
            {"tokens_path": _discover_tokens_dir(pilot_root)},
        ),
    ]
    if "static_200" in artifacts:
        jobs.insert(4, ("static_200", artifacts["static_200"], "static", {}))
    results: dict[str, EvaluationResult] = {}
    for label, artifact, gate_mode, options in jobs:
        config = _config_for_manifest(artifact.config, manifest_dir)
        results[label] = evaluate_checkpoint(
            config,
            artifact.path,
            split="test",
            output_dir=destination / label,
            device=device,
            gate_mode=gate_mode,
            threshold_file=options.get("threshold_file"),
            tokens_path=options.get("tokens_path"),
            strict_manifest_hash=True,
        )
    return results


def _write_current_metrics(
    destination: Path,
    evaluations: Mapping[str, EvaluationResult],
    artifacts: Mapping[str, CheckpointArtifact],
) -> dict[str, Path]:
    fields = (
        "label", "checkpoint", "model_name", "gate_mode", "image_count", "mse_mean", "psnr_mean",
        "ssim_mean", "token_mean", "token_std", "token_bits_mean", "mask_bits_mean", "core_bits_mean",
        "core_bpp_mean", "coarse_perplexity_mean", "fine_perplexity_mean", "threshold",
    )
    rows: list[dict[str, Any]] = []
    for label, result in sorted(evaluations.items()):
        origin = "dynamic" if label.startswith("dynamic") else "shared" if label.startswith("shared") else label
        if origin == "static_200" and origin not in artifacts:
            origin = "static_200"
        artifact = artifacts.get(origin)
        metrics = result.metrics
        rows.append(
            {
                "label": label,
                "checkpoint": str(artifact.path) if artifact is not None else "",
                **{field: metrics.get(field) for field in fields if field not in {"label", "checkpoint"}},
            }
        )
    csv_path = destination / "current_code_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    json_path = destination / "current_code_metrics.json"
    _write_json(json_path, {label: dict(result.metrics) for label, result in evaluations.items()})
    return {"csv": csv_path, "json": json_path}


def _write_merged_per_image(path: Path, evaluations: Mapping[str, EvaluationResult]) -> None:
    rows_by_label = {label: _read_csv(result.per_image_path) for label, result in evaluations.items()}
    reference_label = "dynamic"
    if reference_label not in rows_by_label:
        raise AuditError("dynamic direct evaluation is required for per-image pairing")
    reference_ids = {row["id"] for row in rows_by_label[reference_label]}
    if not reference_ids:
        raise AuditError("dynamic direct evaluation CSV is empty")
    by_label: dict[str, dict[str, dict[str, str]]] = {}
    for label, rows in rows_by_label.items():
        mapped = {row.get("id", ""): row for row in rows}
        if "" in mapped or len(mapped) != len(rows) or set(mapped) != reference_ids:
            raise AuditError(f"per-image sample ID set differs for current-code run '{label}'")
        by_label[label] = mapped
    columns = ["id", "path"]
    for label in sorted(by_label):
        columns.extend(f"{label}_{field}" for field in ("mse", "psnr", "ssim", "token_count", "core_bits", "selected_groups"))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for sample_id in sorted(reference_ids):
            row: dict[str, Any] = {"id": sample_id, "path": by_label[reference_label][sample_id]["path"]}
            for label, mapped in by_label.items():
                for field in ("mse", "psnr", "ssim", "token_count", "core_bits", "selected_groups"):
                    row[f"{label}_{field}"] = mapped[sample_id].get(field, "")
            writer.writerow(row)


def _run_gate_stability(
    *,
    model: AdaptiveCFRVQ,
    config: Mapping[str, Any],
    threshold: float,
    device: torch.device,
    destination: Path,
) -> dict[str, Any]:
    score_runs: dict[str, dict[str, Any]] = {}
    for split in ("val", "test"):
        for batch_size in (1, 8, 32):
            loaders = build_dataloaders(_config_with_batch_size(config, batch_size))
            # Formal FP32 stability is deliberately the same canonical B=1
            # route used by calibration and official packets.  AMP remains a
            # separate diagnostic below and is never promoted to a token path.
            ids, scores = collect_gate_scores(model, loaders[split], device=device, amp=False, canonical=True)
            score_runs[f"{split}_bs{batch_size}"] = {"ids": ids, "scores": scores}
    fp32_comparisons: dict[str, Any] = {}
    for split in ("val", "test"):
        reference = score_runs[f"{split}_bs32"]
        for batch_size in (1, 8):
            candidate = score_runs[f"{split}_bs{batch_size}"]
            fp32_comparisons[f"{split}_bs32_vs_bs{batch_size}"] = compare_score_runs(
                reference_ids=reference["ids"], reference_scores=reference["scores"],
                candidate_ids=candidate["ids"], candidate_scores=candidate["scores"], threshold=threshold,
            )
    fp32_deterministic = all(
        result["hard_mask_exact_match_rate"] == 1.0 and result["per_image_token_difference_max"] == 0
        for result in fp32_comparisons.values()
    )
    test_reference = score_runs["test_bs32"]
    amp_report: dict[str, Any] | None = None
    if device.type == "cuda":
        loaders = build_dataloaders(_config_with_batch_size(config, 32))
        amp_ids, amp_scores = collect_gate_scores(model, loaders["test"], device=device, amp=True)
        amp_report = compare_score_runs(
            reference_ids=test_reference["ids"], reference_scores=test_reference["scores"],
            candidate_ids=amp_ids, candidate_scores=amp_scores, threshold=threshold,
        )
        amp_report["mask_flip_fraction"] = 1.0 - amp_report["hard_mask_exact_match_rate"]
    bootstrap = bootstrap_threshold_stability(
        score_runs["val_bs32"]["scores"], test_reference["scores"], target_rate=0.5, draws=500, seed=0
    )
    report = {
        "formal_dtype": "float32",
        "threshold": threshold,
        "fp32_comparisons": fp32_comparisons,
        "fp32_deterministic": fp32_deterministic,
        "amp_diagnostic": amp_report,
        "amp_sensitive": bool(amp_report is not None and amp_report["hard_mask_exact_match_rate"] < 1.0),
        "score_report": score_distribution_report(test_reference["scores"], threshold=threshold),
        "validation_bootstrap": bootstrap,
    }
    _write_json(destination / "gate_stability.json", report)
    return report


def _verify_codec(
    *,
    model: AdaptiveCFRVQ,
    loader: Any,
    tokens_dir: Path,
    threshold: float,
    device: torch.device,
) -> dict[str, Any]:
    """Compare direct and packet decoding while making encoder/gate forbidden."""
    prior_training = model.training
    max_abs_error = 0.0
    token_match = True
    core_bits_match = True
    discrete_only = True
    mask_bits_ok = True
    packet_ids: set[str] = set()
    try:
        model.eval()
        with torch.no_grad():
            for batch in loader:
                images = batch.get("image") if isinstance(batch, Mapping) else None
                ids = batch.get("id") if isinstance(batch, Mapping) else None
                if not isinstance(images, torch.Tensor) or isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence):
                    raise AuditError("codec audit loader yielded an invalid batch")
                images = images.to(device=device, dtype=torch.float32)
                sample_ids = list(ids)
                packets = [load_packet(tokens_dir / f"{sample_id}.npz") for sample_id in sample_ids]
                packet_ids.update(sample_ids)
                direct = model(images, gate_mode="dynamic", threshold=threshold)
                original_encoder = model.encoder.forward
                original_gate = model.gate.forward
                try:
                    def forbidden(*_args: object, **_kwargs: object) -> torch.Tensor:
                        raise RuntimeError("forbidden encode/gate path called by independent decode")
                    model.encoder.forward = forbidden  # type: ignore[method-assign]
                    model.gate.forward = forbidden  # type: ignore[method-assign]
                    decoded = model.decode_tokens(packets)
                finally:
                    model.encoder.forward = original_encoder  # type: ignore[method-assign]
                    model.gate.forward = original_gate  # type: ignore[method-assign]
                max_abs_error = max(max_abs_error, float((direct.reconstruction - decoded).abs().max().item()))
                for index, packet in enumerate(packets):
                    packet_ids.add(sample_ids[index])
                    token_match = token_match and int(direct.token_count[index].item()) == 64 + int(packet.fine_indices.size)
                    packet_core = 64 * 9 + int(packet.fine_indices.size) * 9 + 64
                    direct_core = 64 * 9 + (int(direct.token_count[index].item()) - 64) * 9 + 64
                    core_bits_match = core_bits_match and packet_core == direct_core
                    mask_bits_ok = mask_bits_ok and packet.fine_mask_packed.size == 8
                    discrete_only = discrete_only and all(
                        array.dtype.kind in {"u", "i"}
                        for array in (packet.coarse_indices, packet.fine_mask_packed, packet.fine_indices)
                    )
    finally:
        model.train(prior_training)
    expected_count = len(getattr(loader, "dataset", []))
    if len(packet_ids) != expected_count:
        raise AuditError("codec packet set does not match the test manifest IDs")
    return {
        "max_abs_error": max_abs_error,
        "token_match": token_match,
        "core_bits_match": core_bits_match,
        "has_only_discrete_arrays": discrete_only,
        "mask_bits": 64,
        "packet_count": len(packet_ids),
        "independent_decode_encoder_gate_forbidden": True,
        "pass": max_abs_error <= 1e-7 and token_match and core_bits_match and discrete_only and mask_bits_ok,
    }


def _run_codebook_lifecycle(
    *,
    artifacts: Mapping[str, CheckpointArtifact],
    manifest_dir: Path,
    threshold: float,
    device: torch.device,
    destination: Path,
) -> dict[str, Any]:
    shared_model = _load_adaptive_model(artifacts["shared"], manifest_dir, device)
    dynamic_model = _load_adaptive_model(artifacts["dynamic"], manifest_dir, device)
    static_model = _load_adaptive_model(artifacts["static_192"], manifest_dir, device)
    shared_loaders = build_dataloaders(_config_for_manifest(artifacts["shared"].config, manifest_dir))
    dynamic_loaders = build_dataloaders(_config_for_manifest(artifacts["dynamic"].config, manifest_dir))
    static_config = _config_for_manifest(artifacts["static_192"].config, manifest_dir)
    static_loaders = build_dataloaders(static_config)
    complete_shared = [shared_loaders["val"], shared_loaders["test"]]
    complete_dynamic = [dynamic_loaders["val"], dynamic_loaders["test"]]
    complete_static = [static_loaders["val"], static_loaders["test"]]
    snapshots = {
        "shared": _module_state_hash(shared_model),
        "dynamic": _module_state_hash(dynamic_model),
        "static": _module_state_hash(static_model),
    }
    shared_full = collect_fine_codebook_usage(
        shared_model, complete_shared, device=device, gate_mode="full", assignment_scope="all_candidates"
    )
    dynamic_full = collect_fine_codebook_usage(
        dynamic_model, complete_dynamic, device=device, gate_mode="full", assignment_scope="all_candidates"
    )
    dynamic_selected = collect_fine_codebook_usage(
        dynamic_model, complete_dynamic, device=device, gate_mode="dynamic", threshold=threshold, assignment_scope="selected"
    )
    dynamic_candidates = collect_fine_codebook_usage(
        dynamic_model, complete_dynamic, device=device, gate_mode="dynamic", threshold=threshold, assignment_scope="all_candidates"
    )
    rate = _static_rate(static_config)
    static_mask = deterministic_static_mask(rate).to(device=device)
    static_selected = collect_fine_codebook_usage(
        static_model, complete_static, device=device, gate_mode="static", static_mask=static_mask, assignment_scope="selected"
    )
    static_candidates = collect_fine_codebook_usage(
        static_model, complete_static, device=device, gate_mode="static", static_mask=static_mask, assignment_scope="all_candidates"
    )
    if snapshots != {"shared": _module_state_hash(shared_model), "dynamic": _module_state_hash(dynamic_model), "static": _module_state_hash(static_model)}:
        raise AuditError("codebook lifecycle collection changed model or EMA state")
    classified = classify_codebook_lifecycle(shared_full, dynamic_candidates, dynamic_selected)
    report = {
        "shared_full_all_candidates": shared_full,
        "dynamic_full_all_candidates": dynamic_full,
        "dynamic_selected_only": dynamic_selected,
        "dynamic_all_candidates": dynamic_candidates,
        "static_selected_only": static_selected,
        "static_all_candidates": static_candidates,
        **classified,
    }
    _write_json(destination / "codebook_lifecycle.json", report)
    return report


def _load_adaptive_model(artifact: CheckpointArtifact, manifest_dir: Path, device: torch.device) -> AdaptiveCFRVQ:
    config = _config_for_manifest(artifact.config, manifest_dir)
    model = build_model(config).to(device)
    if not isinstance(model, AdaptiveCFRVQ):
        raise AuditError(f"artifact '{artifact.label}' is not an adaptive model")
    payload = load_checkpoint(artifact.path, map_location="cpu")
    state = payload.get("model")
    if not isinstance(state, Mapping):
        raise AuditError(f"checkpoint '{artifact.path}' has no model state")
    try:
        model.load_state_dict(state, strict=True)
    except Exception as error:
        raise AuditError(f"could not load adaptive checkpoint '{artifact.path}': {error}") from error
    model.eval()
    return model


def _config_for_manifest(config: Mapping[str, Any], manifest_dir: Path) -> dict[str, Any]:
    copied = deepcopy(dict(config))
    data = copied.get("data")
    if not isinstance(data, dict):
        raise AuditError("checkpoint config is missing data mapping")
    data["manifest_dir"] = str(manifest_dir)
    data["num_workers"] = 0
    return copied


def _config_with_batch_size(config: Mapping[str, Any], batch_size: int) -> dict[str, Any]:
    copied = deepcopy(dict(config))
    data = copied.get("data")
    if not isinstance(data, dict):
        raise AuditError("audit config missing data mapping")
    data["batch_size"] = batch_size
    data["num_workers"] = 0
    return copied


def _discover_threshold_file(primary: Path, dynamic: CheckpointArtifact) -> Path:
    candidates = sorted(primary.rglob("threshold_calibration.json"))
    if not candidates:
        raise AuditError("could not find existing validation threshold_calibration.json under pilot root")
    dynamic_hash = _checkpoint_model_hash_from_payload(dynamic.path)
    compatible: list[Path] = []
    for candidate in candidates:
        try:
            payload = _read_json(candidate, "threshold calibration")
        except AuditError:
            continue
        if payload.get("split") != "val":
            continue
        if payload.get("checkpoint_model_hash") == dynamic_hash:
            compatible.append(candidate)
    if len(compatible) != 1:
        raise AuditError("expected exactly one dynamic validation threshold calibration matching best_budget checkpoint")
    return compatible[0]


def _discover_tokens_dir(primary: Path) -> Path:
    candidates = [path for path in primary.rglob("tokens") if path.is_dir() and any(path.glob("*.npz"))]
    if len(candidates) != 1:
        raise AuditError("expected exactly one nonempty saved-token directory under pilot root")
    return candidates[0]


def _manifest_dir_from_config(config: Mapping[str, Any]) -> Path:
    data = config.get("data")
    value = data.get("manifest_dir") if isinstance(data, Mapping) else None
    path = Path(value).expanduser().resolve() if isinstance(value, (str, Path)) else None
    if path is None or not path.is_dir() or any(not (path / f"{split}.jsonl").is_file() for split in ("train", "val", "test")):
        raise AuditError("dynamic checkpoint config does not point to a complete manifest directory")
    return path


def _static_rate(config: Mapping[str, Any]) -> float:
    model = config.get("model")
    gate = model.get("gate") if isinstance(model, Mapping) else None
    return _finite_probability(gate.get("static_rate") if isinstance(gate, Mapping) else None, "model.gate.static_rate")


def _provenance(
    *,
    primary: Path,
    baseline: Path,
    artifacts: Mapping[str, CheckpointArtifact],
    manifest_dir: Path,
    threshold_path: Path,
    destination: Path,
    device: torch.device,
) -> dict[str, Any]:
    manifest_paths = {split: manifest_dir / f"{split}.jsonl" for split in ("train", "val", "test")}
    resolved = {
        label: artifact.resolved_config_path
        for label, artifact in artifacts.items()
        if artifact.resolved_config_path is not None
    }
    return {
        "audit_time_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_output(("rev-parse", "HEAD")),
        "git_dirty": bool(_git_output(("status", "--porcelain"))),
        "environment": _environment_details(device),
        "inputs": {
            "pilot_root": str(primary),
            "baseline_root": str(baseline),
            "checkpoints": {
                label: {"path": str(artifact.path), "sha256": _sha256_file(artifact.path)}
                for label, artifact in artifacts.items()
            },
            "manifests": {split: {"path": str(path), "sha256": _sha256_file(path)} for split, path in manifest_paths.items()},
            "resolved_configs": {
                label: {"path": str(path), "sha256": _sha256_file(path)} for label, path in resolved.items()
            },
            "threshold_calibration": {"path": str(threshold_path), "sha256": _sha256_file(threshold_path)},
        },
        "outputs": {"decision_audit": str(destination)},
    }


def _environment_details(device: torch.device) -> dict[str, Any]:
    gpu: dict[str, Any] | None = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        gpu = {"name": properties.name, "memory_bytes": int(properties.total_memory)}
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "requested_device": str(device),
        "gpu": gpu,
    }


def _module_state_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        # ``view(torch.uint8)`` rejects zero-dimensional buffers (for example
        # quantizer scalar counters).  NumPy serializes both scalar and dense
        # contiguous tensors faithfully without changing the state being hashed.
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _checkpoint_model_hash_from_payload(path: Path) -> str:
    payload = load_checkpoint(path, map_location="cpu")
    config = payload.get("config")
    if not isinstance(config, Mapping):
        raise AuditError("checkpoint is missing config")
    manifest = _manifest_dir_from_config(config)
    model = _load_adaptive_model(
        CheckpointArtifact("dynamic", path, deepcopy(dict(config)), path.parents[2], None), manifest, torch.device("cpu")
    )
    from compression.format import model_hash_for_adaptive
    return model_hash_for_adaptive(model)


def _load_csv_token_counts(path: Path) -> list[int]:
    return [int(row["token_count"]) for row in _read_csv(path)]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise AuditError(f"expected CSV is missing: '{path}'")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise AuditError(f"CSV is empty: '{path}'")
    return rows


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AuditError(f"could not read {label} at '{path}': {error}") from error
    if not isinstance(payload, dict):
        raise AuditError(f"{label} must be a JSON object: '{path}'")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _existing_directory(value: str | Path, name: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{name} does not exist or is not a directory: '{path}'")
    return path


def _resolve_device(value: str | torch.device) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise AuditError("CUDA device was requested for the decision audit but PyTorch cannot use CUDA")
    return device


def _finite_probability(value: object, name: str) -> float:
    number = _finite_number(value, name)
    if not 0.0 <= number <= 1.0:
        raise AuditError(f"{name} must lie in [0, 1]")
    return number


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(float(value)):
        raise AuditError(f"{name} must be a finite number")
    return float(value)


def _git_output(args: Sequence[str]) -> str:
    try:
        result = subprocess.run(["git", *args], cwd=Path(__file__).resolve().parent, text=True, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", default=os.environ.get("PILOT_ROOT", "/data5/lll_sh/outputs/pilot_gatefix"))
    parser.add_argument("--baseline-root", default=os.environ.get("BASELINE_ROOT", "/data5/lll_sh/outputs/pilot"))
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cpu"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the decision audit CLI and print only the final artifact path."""
    args = _parse_args(argv)
    try:
        decision = run_decision_audit(pilot_root=args.pilot_root, baseline_root=args.baseline_root, device=args.device)
    except Exception as error:
        print(f"pilot decision audit failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"decision": str(Path(args.pilot_root).resolve() / "decision_audit" / "decision.json"), "recommended_next_prompt": decision["recommended_next_prompt"]}))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
