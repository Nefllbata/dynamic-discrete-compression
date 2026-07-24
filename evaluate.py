"""Read-only unified evaluation and fair comparison for convolutional VQ models."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from numbers import Real
from pathlib import Path
import subprocess
from typing import Any

import torch
from torch.utils.data import DataLoader

from compression.bitrate import adaptive_token_bitrate, fixed_token_bitrate, serialized_bits
from compression.format import TokenPacket, load_packet, model_hash_for_adaptive, save_packet
from compression.provenance import (
    TokenRecord,
    canonical_json_sha256,
    file_sha256,
    packet_semantic_hash,
    token_set_manifest_hash,
)
from datasets.image_folder import build_dataloaders
from losses.reconstruction import reconstruction_loss
from metrics.image_metrics import dead_code_fraction, image_metrics
from metrics.token_metrics import (
    ThresholdCalibration,
    canonical_score_set_hash,
    calibrate_gate_probabilities,
    deterministic_static_mask,
    ema_usage,
)
from models.adaptive_cfrvq import AdaptiveCFRVQ, AdaptiveOutput
from models.vqvae import FixedVQVAE, FixedVQOutput
from inference.canonical import (
    CanonicalGateRecord,
    canonical_collect_gate_scores,
    canonical_decode_packets,
    canonical_direct_reconstruction_batch,
    canonical_encode_batch,
)
from inference.profile import canonical_profile, profile_from_config, validate_inference_config
from train import build_model
from utils.checkpoint import load_checkpoint, validate_checkpoint_compatibility
from utils.checkpoint_contract import validate_checkpoint_contract
from utils.config import load_config
from utils.logging import configure_console_logger


_SPLITS = frozenset({"train", "val", "test"})
THRESHOLD_SCHEMA_VERSION = 2
_THRESHOLD_COMPARISON_OPERATOR = ">="
_THRESHOLD_SCORE_DOMAIN = "gate_probability"
_ADAPTIVE_MODES = frozenset({"coarse", "full", "dynamic", "static"})
_EVALUATION_MODES = frozenset({"fixed_vq", *_ADAPTIVE_MODES, "decode_from_saved_tokens"})
_PER_IMAGE_FIELDS = (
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
)
_COMPARISON_FIELDS = (
    "baseline_run",
    "run",
    "comparison_kind",
    "model_name",
    "architecture_id",
    "gate_mode",
    "image_count",
    "payload_tokens_mean",
    "side_bits_mean",
    "total_core_bits_mean",
    "core_bpp_mean",
    "mse_mean",
    "psnr_mean",
    "ssim_mean",
    "paired_mse_delta_vs_baseline",
    "paired_psnr_delta_vs_baseline",
    "paired_ssim_delta_vs_baseline",
)


@dataclass(frozen=True)
class EvaluationResult:
    """Locations and summary values produced by :func:`evaluate_checkpoint`."""

    output_dir: Path
    metrics_path: Path
    per_image_path: Path
    reconstruction_dir: Path
    split: str
    image_count: int
    metrics: Mapping[str, Any]
    threshold_calibration_path: Path | None = None


@dataclass(frozen=True)
class _PerImageRecord:
    """Typed internal row used for CSV writing and aggregate evaluation metrics."""

    sample_id: str
    path: str
    split: str
    model_name: str
    gate_mode: str
    threshold: float | None
    mse: float
    psnr: float
    ssim: float
    lpips: float | None
    selected_groups: int
    token_count: int
    token_bits: int
    mask_bits: int
    core_bits: int
    core_bpp: float
    serialized_bytes: int | None
    gate_probability_mean: float | None
    gate_probability_std: float | None
    coarse_perplexity: float | None
    fine_perplexity: float | None


def calibrate_gate_threshold(
    model: AdaptiveCFRVQ,
    val_loader: DataLoader[Any] | Sequence[Mapping[str, object]],
    target_rate: float,
    candidate_thresholds: Sequence[float] | None = None,
) -> ThresholdCalibration:
    """Calibrate one hard threshold using validation gate probabilities only.

    The model is temporarily switched to evaluation mode and evaluated under
    ``no_grad``.  It is never optimized, and its original training flag is
    restored before returning.  Candidate scoring uses only hard gate rates,
    not reconstruction quality or any test data.
    """
    if not isinstance(model, AdaptiveCFRVQ) and not (
        hasattr(model, "eval") and hasattr(model, "train") and callable(model)
    ):
        raise ValueError("model must provide eval(), train(), and adaptive gate outputs")
    # Production calibration is intentionally canonical and goes through the
    # complete B=1 model route.  Keep the tiny probability-only fallback for
    # pure metric unit tests, which do not represent a deployable model.
    if isinstance(model, AdaptiveCFRVQ):
        calibration, _records = _canonical_calibrate_gate_threshold(
            model,
            val_loader,
            target_rate=target_rate,
            candidate_thresholds=candidate_thresholds,
        )
        return calibration

    prior_training = bool(getattr(model, "training", False))
    probability_batches: list[torch.Tensor] = []
    model_device = _module_device(model)
    try:
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                if not isinstance(batch, Mapping) or "image" not in batch:
                    raise ValueError("validation loader batches must contain an image tensor")
                images = batch["image"]
                if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0:
                    raise ValueError("validation loader image batches must be nonempty NCHW tensors")
                if model_device is not None:
                    images = images.to(model_device)
                output = model(images, gate_mode="dynamic", threshold=0.5)
                probabilities = getattr(output, "gate_probs", None)
                if not isinstance(probabilities, torch.Tensor):
                    raise ValueError("adaptive model output must provide gate_probs")
                probability_batches.append(probabilities.detach().to(device="cpu"))
    finally:
        model.train(prior_training)
    if not probability_batches:
        raise ValueError("validation loader produced no batches for threshold calibration")
    return calibrate_gate_probabilities(
        torch.cat(probability_batches, dim=0),
        target_rate=target_rate,
        candidate_thresholds=candidate_thresholds,
    )


def _canonical_calibrate_gate_threshold(
    model: AdaptiveCFRVQ,
    val_loader: DataLoader[Any] | Sequence[Mapping[str, object]],
    *,
    target_rate: float,
    candidate_thresholds: Sequence[float] | None,
) -> tuple[ThresholdCalibration, list[CanonicalGateRecord]]:
    """Collect validation scores through the canonical B=1 route and sort IDs."""
    records: list[CanonicalGateRecord] = []
    model_device = _module_device(model)
    if model_device is None:  # pragma: no cover - adaptive model always has params
        raise ValueError("adaptive model has no parameter device")
    for batch in val_loader:
        if not isinstance(batch, Mapping) or "image" not in batch:
            raise ValueError("validation loader batches must contain an image tensor")
        images = batch["image"]
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0:
            raise ValueError("validation loader image batches must be nonempty NCHW tensors")
        raw_ids = batch.get("id")
        if isinstance(raw_ids, Sequence) and not isinstance(raw_ids, (str, bytes)):
            sample_ids = _string_sequence(raw_ids, "id", images.shape[0])
        else:
            sample_ids = [str(len(records) + index) for index in range(images.shape[0])]
        records.extend(canonical_collect_gate_scores(model, images.to(model_device), sample_ids))
    if not records:
        raise ValueError("validation loader produced no batches for threshold calibration")
    ordered = sorted(records, key=lambda record: record.sample_id)
    if len({record.sample_id for record in ordered}) != len(ordered):
        raise ValueError("validation gate calibration sample IDs must be unique")
    probabilities = torch.cat([record.gate_scores for record in ordered], dim=0)
    return (
        calibrate_gate_probabilities(
            probabilities,
            target_rate=target_rate,
            candidate_thresholds=candidate_thresholds,
        ),
        ordered,
    )


def evaluate_checkpoint(
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
    *,
    split: str,
    output_dir: str | Path,
    device: torch.device | str | None = None,
    gate_mode: str | None = None,
    threshold: float | None = None,
    threshold_file: str | Path | None = None,
    calibrate_threshold: bool = False,
    candidate_thresholds: Sequence[float] | None = None,
    tokens_path: str | Path | None = None,
    strict_manifest_hash: bool = False,
    lpips: bool = False,
    inference_profile: str | None = None,
    official: bool = False,
    allow_dirty_git: bool = False,
) -> EvaluationResult:
    """Evaluate a compatible fixed/adaptive checkpoint without model updates.

    Dynamic test evaluation needs either an explicit ``threshold`` or a
    calibration file produced from validation data.  Static masks are derived
    deterministically once and shared by every image.  ``tokens_path`` selects
    independent decoding from saved packets; packet names must match manifest
    sample IDs exactly.
    """
    active_config = _as_plain_config(config)
    validate_inference_config(active_config)
    selected_split = _validate_split(split)
    runtime_device = _resolve_device(device)
    selected_mode = _resolve_evaluation_mode(active_config, gate_mode, tokens_path)
    selected_profile = profile_from_config(active_config).name if inference_profile is None else inference_profile
    if selected_profile not in {"canonical", "fast"}:
        raise ValueError("inference_profile must be 'canonical' or 'fast'")
    _validate_official_request(
        official=official,
        profile_name=selected_profile,
        selected_mode=selected_mode,
        threshold_file=threshold_file,
        calibrate_threshold=calibrate_threshold,
        git_dirty=_git_is_dirty(),
        allow_dirty_git=allow_dirty_git,
    )
    if calibrate_threshold and selected_split != "val":
        raise ValueError("threshold calibration is allowed only on the validation split")
    if calibrate_threshold and selected_mode != "dynamic":
        raise ValueError("--calibrate-threshold requires adaptive dynamic evaluation")
    if selected_mode == "decode_from_saved_tokens" and tokens_path is None:
        raise ValueError("decode_from_saved_tokens evaluation requires tokens_path")

    checkpoint_payload = load_checkpoint(checkpoint_path, map_location="cpu")
    checkpoint_sha256 = file_sha256(checkpoint_path)
    checkpoint_config = checkpoint_payload["config"]
    if not isinstance(checkpoint_config, Mapping):  # Defensive after checkpoint validation.
        raise ValueError("checkpoint config must be a mapping")
    validate_checkpoint_compatibility(checkpoint_config, active_config)
    if official:
        validate_checkpoint_contract(
            checkpoint_payload,
            expected_config=active_config,
            require_current_schema=True,
        )
    active_config["_runtime_checkpoint_sha256"] = checkpoint_sha256

    loaders = build_dataloaders(active_config)
    loader = loaders.get(selected_split)
    if loader is None:  # pragma: no cover - frozen loader keys
        raise ValueError(f"no data loader was built for split '{selected_split}'")
    _require_nonempty_loader(loader, selected_split)
    manifest_hash = _manifest_hash(loader, selected_split)
    manifest_bundle_hash = _manifest_bundle_hash(active_config)

    model = build_model(active_config).to(runtime_device)
    _restore_model_weights(model, checkpoint_payload["model"])
    model.eval()
    _ensure_mode_matches_model(model, selected_mode)
    ema_before = _ema_snapshot(model)
    checkpoint_model_hash = _checkpoint_model_hash(model)
    logger = configure_console_logger("dynamic_discrete_compression.evaluate")

    destination = _prepare_output_directory(output_dir)
    reconstruction_dir = destination / "reconstructions"
    reconstruction_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = destination / "metrics.json"
    per_image_path = destination / "per_image.csv"
    calibration_path: Path | None = None
    packet_dir: Path | None = None
    official_packet_records: list[TokenRecord] = []
    direct_packet_max_abs_error = 0.0

    resolved_threshold: float | None = None
    if selected_mode == "dynamic":
        resolved_threshold, calibration, calibration_records = _resolve_dynamic_threshold(
            config=active_config,
            model=model,
            loader=loader,
            split=selected_split,
            threshold=threshold,
            threshold_file=threshold_file,
            calibrate_threshold=calibrate_threshold,
            candidate_thresholds=candidate_thresholds,
            manifest_hash=manifest_hash,
            manifest_bundle_hash=manifest_bundle_hash,
            strict_manifest_hash=strict_manifest_hash,
            logger=logger,
        )
        if calibration is not None:
            calibration_path = destination / "threshold_calibration.json"
            assert isinstance(model, AdaptiveCFRVQ)
            if calibration_records is None:  # pragma: no cover - resolver invariant
                raise RuntimeError("canonical calibration records were not retained")
            _write_json(
                calibration_path,
                _build_threshold_calibration_payload(
                    threshold=calibration.threshold,
                    hard_rate=calibration.hard_rate,
                    average_tokens=calibration.average_tokens,
                    target_rate=_target_rate(active_config),
                    model_hash=checkpoint_model_hash,
                    checkpoint_sha256=checkpoint_sha256,
                    validation_manifest_hash=manifest_hash,
                    manifest_bundle_hash=manifest_bundle_hash,
                    input_score_set_hash=_gate_score_set_hash(calibration_records),
                    git_commit=_git_commit(),
                    cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                ),
            )

    static_mask = _static_mask_from_config(active_config, runtime_device) if selected_mode == "static" else None
    saved_packets = (
        _packets_by_sample_id(tokens_path, loader) if selected_mode == "decode_from_saved_tokens" else None
    )
    lpips_status = _lpips_status(lpips)
    rows: list[_PerImageRecord] = []
    saved_reconstructions = 0
    ssim_weight = _optional_nonnegative_real(active_config, "loss", "ssim_weight", default=0.0)

    with per_image_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_PER_IMAGE_FIELDS)
        writer.writeheader()
        with torch.no_grad():
            for batch in loader:
                images, sample_ids, paths = _unpack_batch(batch, runtime_device)
                if selected_mode == "decode_from_saved_tokens":
                    assert saved_packets is not None
                    packet_pairs = [saved_packets[sample_id] for sample_id in sample_ids]
                    packets = [pair[0] for pair in packet_pairs]
                    reconstruction = model.decode_tokens(packets)  # type: ignore[union-attr]
                    batch_rows = _decoded_packet_rows(
                        model_name=_model_name(active_config),
                        split=selected_split,
                        sample_ids=sample_ids,
                        paths=paths,
                        packets=packet_pairs,
                        reconstruction=reconstruction,
                        targets=images,
                        source_gate_mode=_configured_gate_mode(active_config),
                    )
                elif isinstance(model, FixedVQVAE):
                    output = model(images)
                    batch_rows = _fixed_rows(
                        output=output,
                        model_name="fixed_vq",
                        split=selected_split,
                        sample_ids=sample_ids,
                        paths=paths,
                        targets=images,
                    )
                    reconstruction = output.reconstruction
                else:
                    assert isinstance(model, AdaptiveCFRVQ)
                    if selected_mode == "dynamic" and selected_profile == "canonical" and official:
                        assert resolved_threshold is not None
                        packets = canonical_encode_batch(model, images, resolved_threshold, sample_ids)
                        direct = canonical_direct_reconstruction_batch(model, images, resolved_threshold)
                        reconstruction = canonical_decode_packets(model, packets)
                        difference = float((direct - reconstruction).abs().max().item())
                        direct_packet_max_abs_error = max(direct_packet_max_abs_error, difference)
                        if official and difference != 0.0:
                            raise RuntimeError(
                                "official canonical direct and TokenPacket reconstructions differ "
                                f"(max_abs_error={difference})"
                            )
                        if packet_dir is None:
                            packet_dir = destination / "tokens"
                            packet_dir.mkdir(parents=True, exist_ok=False)
                        packet_pairs: list[tuple[TokenPacket, Path]] = []
                        for sample_id, packet in zip(sample_ids, packets, strict=True):
                            assert packet_dir is not None
                            packet_path = save_packet(packet_dir / f"{sample_id}.npz", packet)
                            packet_pairs.append((packet, packet_path))
                            official_packet_records.append(TokenRecord(sample_id, packet))
                        batch_rows = _decoded_packet_rows(
                            model_name="adaptive_cfrvq",
                            split=selected_split,
                            sample_ids=sample_ids,
                            paths=paths,
                            packets=packet_pairs,
                            reconstruction=reconstruction,
                            targets=images,
                            source_gate_mode="dynamic",
                        )
                    else:
                        output = model(
                            images,
                            gate_mode=selected_mode,
                            threshold=0.5 if resolved_threshold is None else resolved_threshold,
                            static_mask=static_mask,
                        )
                        batch_rows = _adaptive_rows(
                            output=output,
                            model_name="adaptive_cfrvq",
                            split=selected_split,
                            gate_mode=selected_mode,
                            threshold=resolved_threshold,
                            sample_ids=sample_ids,
                            paths=paths,
                            targets=images,
                            kc=model.coarse_codebook_size,
                            kf=model.fine_codebook_size,
                        )
                        reconstruction = output.reconstruction

                _validate_reconstruction_batch(reconstruction, images)
                # Retain historic aggregate loss fields without making any loss
                # participate in threshold choice or checkpoint mutation.
                loss = reconstruction_loss(reconstruction, images, ssim_weight=ssim_weight)
                _require_finite_tensor(loss.total, "evaluation reconstruction loss")
                for row in batch_rows:
                    writer.writerow(_csv_row(row))
                rows.extend(batch_rows)

                remaining = _max_reconstructions(active_config) - saved_reconstructions
                if remaining > 0:
                    saved_reconstructions += _save_reconstruction_pairs(
                        reconstruction_dir,
                        originals=images,
                        reconstructions=reconstruction,
                        start_index=saved_reconstructions,
                        maximum=remaining,
                    )

    if not rows:
        raise ValueError(f"the {selected_split} dataset is empty; cannot evaluate")
    _assert_ema_unchanged(model, ema_before)
    metrics = _aggregate_metrics(
        rows,
        config=active_config,
        model=model,
        split=selected_split,
        gate_mode=selected_mode,
        threshold=resolved_threshold,
        manifest_hash=manifest_hash,
        manifest_bundle_hash=manifest_bundle_hash,
        checkpoint_model_hash=checkpoint_model_hash,
        lpips_status=lpips_status,
    )
    metrics["official"] = bool(official)
    metrics["metric_source"] = "token_packet_decode" if official else "direct_or_saved_token"
    metrics["inference_profile"] = selected_profile
    metrics["checkpoint_sha256"] = checkpoint_sha256
    metrics["git_commit"] = _git_commit()
    metrics["git_dirty"] = _git_is_dirty()
    metrics["direct_packet_max_abs_error"] = direct_packet_max_abs_error if selected_mode == "dynamic" and selected_profile == "canonical" else None
    if official_packet_records:
        metrics["token_set_manifest_hash"] = token_set_manifest_hash(official_packet_records)
    if threshold_file is not None:
        metrics["threshold_file_hash"] = file_sha256(threshold_file)
    _write_json(metrics_path, metrics)
    if official and selected_mode == "dynamic":
        _write_json(
            destination / "diagnostic_direct_metrics.json",
            {
                "diagnostic_only": True,
                "metric_source": "direct_canonical_forward",
                "direct_packet_max_abs_error": direct_packet_max_abs_error,
                "official_metric_source": "token_packet_decode",
            },
        )
    logger.info(
        "Evaluated model=%s split=%s mode=%s images=%d mse=%.6f psnr=%s ssim=%.6f",
        metrics["model_name"],
        selected_split,
        selected_mode,
        len(rows),
        float(metrics["mse_mean"]),
        _format_metric_for_log(metrics["psnr_mean"]),
        float(metrics["ssim_mean"]),
    )
    return EvaluationResult(
        output_dir=destination,
        metrics_path=metrics_path,
        per_image_path=per_image_path,
        reconstruction_dir=reconstruction_dir,
        split=selected_split,
        image_count=len(rows),
        metrics=metrics,
        threshold_calibration_path=calibration_path,
    )


def compare_evaluation_runs(
    run_dirs: Sequence[str | Path],
    *,
    output_dir: str | Path,
) -> Path:
    """Create a paired quality/bit-accounting comparison for evaluation runs.

    Every run must have nonempty artifacts and exactly the same sample ID set;
    this prevents unrelated per-image means from being presented as a paired
    comparison.  The first run is the baseline.
    """
    if isinstance(run_dirs, (str, bytes)) or not isinstance(run_dirs, Sequence) or len(run_dirs) < 2:
        raise ValueError("compare requires at least two evaluation run directories")
    loaded = [_load_comparison_run(path) for path in run_dirs]
    baseline = loaded[0]
    baseline_ids = set(baseline.rows)
    for run in loaded[1:]:
        if set(run.rows) != baseline_ids:
            raise ValueError("per-image sample id sets must match for paired comparison")
    destination = _prepare_output_directory(output_dir)
    comparison_path = destination / "comparison.csv"
    with comparison_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COMPARISON_FIELDS)
        writer.writeheader()
        for index, run in enumerate(loaded):
            writer.writerow(_comparison_row(baseline, run, index == 0))
    return comparison_path


@dataclass(frozen=True)
class _ComparisonRun:
    """Validated comparison inputs keyed by immutable sample ID."""

    directory: Path
    metrics: Mapping[str, Any]
    rows: Mapping[str, Mapping[str, str]]


def _load_comparison_run(path: str | Path) -> _ComparisonRun:
    """Load one nonempty metrics/CSV pair with unique rows and required columns."""
    directory = Path(path).expanduser().resolve()
    metrics_path = directory / "metrics.json"
    csv_path = directory / "per_image.csv"
    if not metrics_path.is_file() or not csv_path.is_file():
        raise FileNotFoundError(f"comparison run '{directory}' needs metrics.json and per_image.csv")
    try:
        parsed = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read comparison metrics '{metrics_path}': {error}") from error
    if not isinstance(parsed, Mapping):
        raise ValueError(f"comparison metrics '{metrics_path}' must be a JSON object")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"comparison per-image CSV is empty: '{csv_path}'")
    required = {"id", "mse", "psnr", "ssim", "token_count", "mask_bits", "core_bits", "core_bpp"}
    if not required.issubset(rows[0]):
        missing = ", ".join(sorted(required.difference(rows[0])))
        raise ValueError(f"comparison per-image CSV is missing required fields: {missing}")
    by_id = {row.get("id", ""): row for row in rows}
    if "" in by_id or len(by_id) != len(rows):
        raise ValueError(f"comparison per-image CSV has missing or duplicate sample id values: '{csv_path}'")
    return _ComparisonRun(directory=directory, metrics=dict(parsed), rows=by_id)


def _comparison_row(
    baseline: _ComparisonRun,
    run: _ComparisonRun,
    is_baseline: bool,
) -> dict[str, str | int | float]:
    """Summarize one run and its ID-aligned quality deltas against baseline."""
    rows = list(run.rows.values())
    baseline_rows = baseline.rows
    payload = _mean([_csv_float(row, "token_count") for row in rows])
    side = _mean([_csv_float(row, "mask_bits") for row in rows])
    core = _mean([_csv_float(row, "core_bits") for row in rows])
    mse = _mean([_csv_float(row, "mse") for row in rows])
    psnr = _mean([_csv_float(row, "psnr") for row in rows])
    ssim = _mean([_csv_float(row, "ssim") for row in rows])
    paired = {
        name: _mean(
            [
                _csv_float(run.rows[sample_id], name) - _csv_float(baseline_rows[sample_id], name)
                for sample_id in sorted(run.rows)
            ]
        )
        for name in ("mse", "psnr", "ssim")
    }
    return {
        "baseline_run": str(baseline.directory),
        "run": str(run.directory),
        "comparison_kind": "baseline" if is_baseline else _comparison_kind(baseline, run),
        "model_name": str(run.metrics.get("model_name", rows[0].get("model_name", ""))),
        "architecture_id": str(run.metrics.get("architecture_id", "unknown")),
        "gate_mode": str(run.metrics.get("gate_mode", rows[0].get("gate_mode", ""))),
        "image_count": len(rows),
        "payload_tokens_mean": payload,
        "side_bits_mean": side,
        "total_core_bits_mean": core,
        "core_bpp_mean": _mean([_csv_float(row, "core_bpp") for row in rows]),
        "mse_mean": mse,
        "psnr_mean": psnr,
        "ssim_mean": ssim,
        "paired_mse_delta_vs_baseline": paired["mse"],
        "paired_psnr_delta_vs_baseline": paired["psnr"],
        "paired_ssim_delta_vs_baseline": paired["ssim"],
    }


def _comparison_kind(baseline: _ComparisonRun, run: _ComparisonRun) -> str:
    """Label the requested fixed/dynamic, payload, or total-bit fair view."""
    baseline_rows = list(baseline.rows.values())
    run_rows = list(run.rows.values())
    baseline_model = str(baseline.metrics.get("model_name", baseline_rows[0].get("model_name", "")))
    run_model = str(run.metrics.get("model_name", run_rows[0].get("model_name", "")))
    baseline_mode = str(baseline.metrics.get("gate_mode", baseline_rows[0].get("gate_mode", "")))
    run_mode = str(run.metrics.get("gate_mode", run_rows[0].get("gate_mode", "")))
    if {baseline_model, run_model} == {"fixed_vq", "adaptive_cfrvq"} and "dynamic" in {baseline_mode, run_mode}:
        return "fixed_256_vs_dynamic"
    payload_delta = abs(
        _mean([_csv_float(row, "token_count") for row in baseline_rows])
        - _mean([_csv_float(row, "token_count") for row in run_rows])
    )
    if payload_delta <= 0.5:
        return "payload_token_matched"
    core_delta = abs(
        _mean([_csv_float(row, "core_bits") for row in baseline_rows])
        - _mean([_csv_float(row, "core_bits") for row in run_rows])
    )
    if core_delta <= 8.0:
        return "total_bit_matched"
    return "unmatched"


def _resolve_dynamic_threshold(
    *,
    config: Mapping[str, Any],
    model: AdaptiveCFRVQ | FixedVQVAE,
    loader: DataLoader[Any],
    split: str,
    threshold: float | None,
    threshold_file: str | Path | None,
    calibrate_threshold: bool,
    candidate_thresholds: Sequence[float] | None,
    manifest_hash: str,
    manifest_bundle_hash: str,
    strict_manifest_hash: bool,
    logger: logging.Logger,
) -> tuple[float, ThresholdCalibration | None, list[CanonicalGateRecord] | None]:
    """Resolve dynamic threshold from explicit, validation-file, or calibration input."""
    if not isinstance(model, AdaptiveCFRVQ):
        raise ValueError("dynamic evaluation requires an AdaptiveCFRVQ model")
    if threshold is not None and threshold_file is not None:
        raise ValueError("provide either threshold or threshold_file, not both")
    if calibrate_threshold and (threshold is not None or threshold_file is not None):
        raise ValueError("calibration cannot be combined with threshold or threshold_file")
    if calibrate_threshold:
        calibration, records = _canonical_calibrate_gate_threshold(
            model,
            loader,
            target_rate=_target_rate(config),
            candidate_thresholds=(None if candidate_thresholds is None else _threshold_candidates(candidate_thresholds)),
        )
        return calibration.threshold, calibration, records
    if threshold is not None:
        return _validate_probability(threshold, "threshold"), None, None
    if threshold_file is not None:
        payload = _load_threshold_file(threshold_file)
        checkpoint_sha256 = _active_checkpoint_sha256(config)
        # ``evaluate_checkpoint`` installs the actual checkpoint hash in this
        # private config field before resolving.  It avoids extending frozen
        # public model/checkpoint interfaces while keeping validation strict.
        expected_checkpoint_sha256 = checkpoint_sha256
        if expected_checkpoint_sha256 is None:
            raise RuntimeError("internal checkpoint SHA-256 provenance was not initialized")
        allow_legacy = _allow_legacy_threshold_file(config)
        try:
            return (
                _validate_threshold_payload(
                    payload,
                    expected_model_hash=model_hash_for_adaptive(model),
                    expected_checkpoint_sha256=expected_checkpoint_sha256,
                    expected_manifest_bundle_hash=manifest_bundle_hash,
                    allow_legacy=allow_legacy,
                ),
                None,
                None,
            )
        except ValueError:
            if strict_manifest_hash:
                raise
            raise
    if split == "test":
        raise ValueError(
            "dynamic test evaluation requires a calibrated threshold_file or explicit threshold"
        )
    gate = _model_gate(config)
    return _validate_probability(gate.get("threshold"), "model.gate.threshold"), None, None


def _fixed_rows(
    *,
    output: FixedVQOutput,
    model_name: str,
    split: str,
    sample_ids: Sequence[str],
    paths: Sequence[str],
    targets: torch.Tensor,
) -> list[_PerImageRecord]:
    """Build one extended row per fixed-VQ reconstruction."""
    metrics = image_metrics(output.reconstruction, targets)
    cost = fixed_token_bitrate(256, output.usage.numel())
    perplexity = _scalar(output.perplexity, "fixed perplexity")
    return [
        _PerImageRecord(
            sample_id=sample_ids[index],
            path=paths[index],
            split=split,
            model_name=model_name,
            gate_mode="fixed_vq",
            threshold=None,
            mse=_tensor_item(metrics.mse[index]),
            psnr=_tensor_item(metrics.psnr[index]),
            ssim=_tensor_item(metrics.ssim[index]),
            lpips=None,
            selected_groups=0,
            token_count=256,
            token_bits=cost.token_bits,
            mask_bits=0,
            core_bits=cost.core_bits,
            core_bpp=cost.bpp,
            serialized_bytes=None,
            gate_probability_mean=None,
            gate_probability_std=None,
            coarse_perplexity=perplexity,
            fine_perplexity=None,
        )
        for index in range(len(sample_ids))
    ]


def _adaptive_rows(
    *,
    output: AdaptiveOutput,
    model_name: str,
    split: str,
    gate_mode: str,
    threshold: float | None,
    sample_ids: Sequence[str],
    paths: Sequence[str],
    targets: torch.Tensor,
    kc: int,
    kf: int,
) -> list[_PerImageRecord]:
    """Build per-image adaptive quality, gate, and logical-cost records."""
    metrics = image_metrics(output.reconstruction, targets)
    coarse_perplexity = _scalar(output.coarse_perplexity, "coarse perplexity")
    fine_perplexity = _scalar(output.fine_perplexity, "fine perplexity")
    rows: list[_PerImageRecord] = []
    mask_bits = 64 if gate_mode == "dynamic" else 0
    for index in range(len(sample_ids)):
        tokens = int(output.token_count[index].item())
        cost = adaptive_token_bitrate(tokens, kc, kf, mask_bits=mask_bits)
        probabilities = output.gate_probs[index]
        rows.append(
            _PerImageRecord(
                sample_id=sample_ids[index],
                path=paths[index],
                split=split,
                model_name=model_name,
                gate_mode=gate_mode,
                threshold=threshold if gate_mode == "dynamic" else None,
                mse=_tensor_item(metrics.mse[index]),
                psnr=_tensor_item(metrics.psnr[index]),
                ssim=_tensor_item(metrics.ssim[index]),
                lpips=None,
                selected_groups=(tokens - 64) // 4,
                token_count=tokens,
                token_bits=cost.token_bits,
                mask_bits=cost.mask_bits,
                core_bits=cost.core_bits,
                core_bpp=cost.bpp,
                serialized_bytes=None,
                gate_probability_mean=_tensor_item(probabilities.mean()),
                gate_probability_std=_tensor_item(probabilities.std(unbiased=False)),
                coarse_perplexity=coarse_perplexity,
                fine_perplexity=fine_perplexity,
            )
        )
    return rows


def _decoded_packet_rows(
    *,
    model_name: str,
    split: str,
    sample_ids: Sequence[str],
    paths: Sequence[str],
    packets: Sequence[tuple[TokenPacket, Path]],
    reconstruction: torch.Tensor,
    targets: torch.Tensor,
    source_gate_mode: str,
) -> list[_PerImageRecord]:
    """Build rows for independent token decoding without encoder/gate statistics."""
    metrics = image_metrics(reconstruction, targets)
    rows: list[_PerImageRecord] = []
    for index, (packet, token_path) in enumerate(packets):
        tokens = 64 + int(packet.fine_indices.size)
        mask_bits = 64 if source_gate_mode == "dynamic" else 0
        cost = adaptive_token_bitrate(tokens, packet.kc, packet.kf, mask_bits=mask_bits)
        rows.append(
            _PerImageRecord(
                sample_id=sample_ids[index],
                path=paths[index],
                split=split,
                model_name=model_name,
                gate_mode="decode_from_saved_tokens",
                threshold=None,
                mse=_tensor_item(metrics.mse[index]),
                psnr=_tensor_item(metrics.psnr[index]),
                ssim=_tensor_item(metrics.ssim[index]),
                lpips=None,
                selected_groups=(tokens - 64) // 4,
                token_count=tokens,
                token_bits=cost.token_bits,
                mask_bits=cost.mask_bits,
                core_bits=cost.core_bits,
                core_bpp=cost.bpp,
                serialized_bytes=serialized_bits(token_path) // 8,
                gate_probability_mean=None,
                gate_probability_std=None,
                coarse_perplexity=None,
                fine_perplexity=None,
            )
        )
    return rows


def _aggregate_metrics(
    rows: Sequence[_PerImageRecord],
    *,
    config: Mapping[str, Any],
    model: FixedVQVAE | AdaptiveCFRVQ,
    split: str,
    gate_mode: str,
    threshold: float | None,
    manifest_hash: str,
    manifest_bundle_hash: str,
    checkpoint_model_hash: str,
    lpips_status: str,
) -> dict[str, Any]:
    """Aggregate quality, hard-token, codebook, and provenance metrics."""
    token_values = [float(row.token_count) for row in rows]
    selected_groups = [float(row.selected_groups) for row in rows]
    metrics: dict[str, Any] = {
        "split": split,
        "image_count": len(rows),
        "model_name": _model_name(config),
        "architecture_id": _model_name(config),
        "gate_mode": gate_mode,
        "threshold": threshold,
        "manifest_hash": manifest_hash,
        "manifest_bundle_hash": manifest_bundle_hash,
        "checkpoint_model_hash": checkpoint_model_hash,
        "lpips_status": lpips_status,
        "mse_mean": _mean([row.mse for row in rows]),
        "mse_std": _std([row.mse for row in rows]),
        "psnr_mean": _mean([row.psnr for row in rows]),
        "psnr_std": _std([row.psnr for row in rows]),
        "ssim_mean": _mean([row.ssim for row in rows]),
        "ssim_std": _std([row.ssim for row in rows]),
        "token_min": min(token_values),
        "token_max": max(token_values),
        "token_mean": _mean(token_values),
        "token_std": _std(token_values),
        "token_p10": _quantile(token_values, 0.10),
        "token_p25": _quantile(token_values, 0.25),
        "token_p50": _quantile(token_values, 0.50),
        "token_p75": _quantile(token_values, 0.75),
        "token_p90": _quantile(token_values, 0.90),
        "payload_tokens_mean": _mean(token_values),
        "token_bits_mean": _mean([float(row.token_bits) for row in rows]),
        "mask_bits_mean": _mean([float(row.mask_bits) for row in rows]),
        "core_bits_mean": _mean([float(row.core_bits) for row in rows]),
        "core_bpp_mean": _mean([row.core_bpp for row in rows]),
        "token_bits": _mean([float(row.token_bits) for row in rows]),
        "mask_bits": _mean([float(row.mask_bits) for row in rows]),
        "core_bits": _mean([float(row.core_bits) for row in rows]),
        "bpp": _mean([row.core_bpp for row in rows]),
        "coarse_perplexity_mean": _optional_mean([row.coarse_perplexity for row in rows]),
        "fine_perplexity_mean": _optional_mean([row.fine_perplexity for row in rows]),
        # Historic aliases retain existing fixed-VQ consumer compatibility.
        "mse": _mean([row.mse for row in rows]),
        "psnr": _mean([row.psnr for row in rows]),
        "ssim": _mean([row.ssim for row in rows]),
        "token_count": int(round(_mean(token_values))),
    }
    dead_threshold = _optional_nonnegative_real(config, "metrics", "dead_code_usage_threshold", default=0.0)
    if isinstance(model, FixedVQVAE):
        metrics["all_zero_mask_fraction"] = None
        metrics["all_one_mask_fraction"] = None
        metrics["gate_rate"] = None
        usage = ema_usage(model.quantizer.ema_cluster_size)
        metrics["perplexity"] = metrics["coarse_perplexity_mean"]
        metrics["dead_code_fraction"] = float(dead_code_fraction(usage, dead_threshold).item())
    else:
        metrics["all_zero_mask_fraction"] = _mean([float(value == 0.0) for value in selected_groups])
        metrics["all_one_mask_fraction"] = _mean([float(value == 64.0) for value in selected_groups])
        metrics["gate_rate"] = _mean([value / 64.0 for value in selected_groups])
        coarse_usage = ema_usage(model.coarse_quantizer.ema_cluster_size)
        fine_usage = ema_usage(model.fine_quantizer.ema_cluster_size)
        metrics["coarse_dead_code_fraction"] = float(dead_code_fraction(coarse_usage, dead_threshold).item())
        metrics["fine_dead_code_fraction"] = float(dead_code_fraction(fine_usage, dead_threshold).item())
    return metrics


def _validate_official_request(
    *,
    official: bool,
    profile_name: str,
    selected_mode: str,
    threshold_file: str | Path | None,
    calibrate_threshold: bool,
    git_dirty: bool,
    allow_dirty_git: bool,
) -> None:
    """Reject noncanonical/dirty shortcut paths before any evaluator writes."""
    if not official:
        return
    if profile_name != "canonical":
        raise ValueError("official evaluation requires canonical inference profile")
    if git_dirty and not allow_dirty_git:
        raise ValueError("official evaluation refuses a dirty git worktree; pass --allow-dirty-git to override")
    if selected_mode == "dynamic" and (threshold_file is None or calibrate_threshold):
        raise ValueError("official dynamic evaluation requires a schema-v2 validation threshold file")


def _resolve_evaluation_mode(
    config: Mapping[str, Any],
    requested_mode: str | None,
    tokens_path: str | Path | None,
) -> str:
    """Choose one supported evaluator mode without changing model configuration."""
    if tokens_path is not None:
        if requested_mode is not None and requested_mode != "decode_from_saved_tokens":
            raise ValueError("tokens_path requires gate_mode='decode_from_saved_tokens' or no gate_mode")
        return "decode_from_saved_tokens"
    model_name = _model_name(config)
    if model_name == "fixed_vq":
        if requested_mode is not None and requested_mode != "fixed_vq":
            raise ValueError("fixed_vq evaluation does not accept adaptive gate modes")
        return "fixed_vq"
    if requested_mode is None:
        return _configured_gate_mode(config)
    if requested_mode not in _ADAPTIVE_MODES:
        allowed = ", ".join(sorted(_EVALUATION_MODES))
        raise ValueError(f"gate_mode must be one of {allowed}")
    return requested_mode


def _ensure_mode_matches_model(model: FixedVQVAE | AdaptiveCFRVQ, mode: str) -> None:
    """Reject model/mode pairs before any inference artifacts are created."""
    if isinstance(model, FixedVQVAE) and mode != "fixed_vq":
        raise ValueError("fixed model supports only fixed_vq evaluation")
    if isinstance(model, AdaptiveCFRVQ) and mode == "fixed_vq":
        raise ValueError("adaptive model cannot be evaluated as fixed_vq")
    if mode == "decode_from_saved_tokens" and not isinstance(model, AdaptiveCFRVQ):
        raise ValueError("decode_from_saved_tokens requires AdaptiveCFRVQ")


def _static_mask_from_config(config: Mapping[str, Any], device: torch.device) -> torch.Tensor:
    """Read the deterministic shared static rate used by static evaluation."""
    gate = _model_gate(config)
    rate = gate.get("static_rate")
    if rate is None:
        raise ValueError("model.gate.static_rate is required for static evaluation")
    if isinstance(rate, bool) or not isinstance(rate, Real):
        raise ValueError("model.gate.static_rate must be a finite real number in [0, 1]")
    return deterministic_static_mask(float(rate)).to(device=device)


def _packets_by_sample_id(
    tokens_path: str | Path | None,
    loader: DataLoader[Any],
) -> dict[str, tuple[TokenPacket, Path]]:
    """Load token files and require exact filename-ID agreement with a manifest."""
    if tokens_path is None:  # Defensive after mode selection.
        raise ValueError("tokens_path is required")
    source = Path(tokens_path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"tokens path does not exist: '{source}'")
    if source.is_file():
        files = [source]
    elif source.is_dir():
        files = sorted((path.resolve() for path in source.rglob("*.npz") if path.is_file()), key=str)
    else:
        raise ValueError(f"tokens path must be a file or directory, got '{source}'")
    if not files:
        raise ValueError(f"tokens path contains no .npz files: '{source}'")
    packet_map: dict[str, tuple[TokenPacket, Path]] = {}
    for token_path in files:
        sample_id = token_path.stem
        if sample_id in packet_map:
            raise ValueError(f"duplicate token filename sample id '{sample_id}'")
        packet_map[sample_id] = (load_packet(token_path), token_path)
    dataset = getattr(loader, "dataset", None)
    records = getattr(dataset, "_records", None)
    if records is None:
        raise ValueError("decode evaluation loader must expose manifest records")
    manifest_ids = {hashlib.sha256(record.path.encode("utf-8")).hexdigest() for record in records}
    if set(packet_map) != manifest_ids:
        raise ValueError("saved token sample ids must match the evaluation manifest exactly")
    return packet_map


def _ema_snapshot(model: FixedVQVAE | AdaptiveCFRVQ) -> dict[str, torch.Tensor]:
    """Clone all EMA buffers relevant to an inference immutability assertion."""
    if isinstance(model, FixedVQVAE):
        return {
            "quantizer.ema_cluster_size": model.quantizer.ema_cluster_size.detach().clone(),
            "quantizer.ema_embed": model.quantizer.ema_embed.detach().clone(),
        }
    return {
        "coarse.ema_cluster_size": model.coarse_quantizer.ema_cluster_size.detach().clone(),
        "coarse.ema_embed": model.coarse_quantizer.ema_embed.detach().clone(),
        "fine.ema_cluster_size": model.fine_quantizer.ema_cluster_size.detach().clone(),
        "fine.ema_embed": model.fine_quantizer.ema_embed.detach().clone(),
    }


def _assert_ema_unchanged(model: FixedVQVAE | AdaptiveCFRVQ, before: Mapping[str, torch.Tensor]) -> None:
    """Fail loudly if an evaluation/calibration path mutated any EMA state."""
    after = _ema_snapshot(model)
    if set(after) != set(before) or any(not torch.equal(after[name], before[name]) for name in before):
        raise RuntimeError("EMA buffers changed during evaluation; expected eval-only inference")


def _checkpoint_model_hash(model: FixedVQVAE | AdaptiveCFRVQ) -> str:
    """Hash loaded model structure/state without including checkpoint file paths."""
    if isinstance(model, AdaptiveCFRVQ):
        return model_hash_for_adaptive(model)
    digest = hashlib.sha256()
    digest.update(b"fixed_vq-evaluation-v1")
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().to(device="cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(tuple(value.shape)).encode("ascii"))
        # Scalar EMA lifecycle buffers cannot be reinterpreted with
        # ``view(torch.uint8)``.  NumPy preserves contiguous scalar and dense
        # tensor bytes while dtype and shape are already part of this hash.
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _manifest_hash(loader: DataLoader[Any], split: str) -> str:
    """Hash raw selected-manifest bytes for threshold/result provenance."""
    dataset = getattr(loader, "dataset", None)
    path = getattr(dataset, "manifest_path", None)
    if not isinstance(path, Path):
        raise ValueError(f"{split} loader dataset does not expose manifest_path")
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise OSError(f"could not hash manifest '{path}': {error}") from error


def _manifest_bundle_hash(config: Mapping[str, Any]) -> str:
    """Hash all named manifests for calibration provenance across val/test splits."""
    data = config.get("data")
    if not isinstance(data, Mapping) or not isinstance(data.get("manifest_dir"), (str, Path)):
        raise ValueError("Configuration field 'data.manifest_dir' must be a path string")
    manifest_dir = Path(data["manifest_dir"]).expanduser().resolve()
    digest = hashlib.sha256()
    for split_name in sorted(_SPLITS):
        manifest_path = manifest_dir / f"{split_name}.jsonl"
        try:
            digest.update(split_name.encode("ascii"))
            digest.update(manifest_path.read_bytes())
        except OSError as error:
            raise OSError(
                f"could not hash manifest bundle entry '{manifest_path}': {error}"
            ) from error
    return digest.hexdigest()


def _load_threshold_file(path: str | Path) -> Mapping[str, Any]:
    """Read one calibration JSON object without accepting arbitrary structures."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"threshold calibration file does not exist: '{source}'")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read threshold calibration '{source}': {error}") from error
    if not isinstance(payload, Mapping):
        raise ValueError("threshold calibration file must contain a JSON object")
    return payload


def _build_threshold_calibration_payload(
    *,
    threshold: float,
    hard_rate: float,
    average_tokens: float,
    target_rate: float,
    model_hash: str,
    checkpoint_sha256: str,
    validation_manifest_hash: str,
    manifest_bundle_hash: str,
    input_score_set_hash: str,
    git_commit: str | None,
    cublas_workspace_config: str | None,
) -> dict[str, Any]:
    """Create the immutable schema-v2 threshold calibration provenance object."""
    value = _validate_probability(threshold, "threshold")
    return {
        "schema_version": THRESHOLD_SCHEMA_VERSION,
        "split": "val",
        "threshold": value,
        "threshold_hex": value.hex(),
        "comparison_operator": _THRESHOLD_COMPARISON_OPERATOR,
        "score_domain": _THRESHOLD_SCORE_DOMAIN,
        "target_rate": _validate_probability(target_rate, "target_rate"),
        "achieved_validation_rate": float(hard_rate),
        "average_validation_tokens": float(average_tokens),
        # Compatibility aliases retained for existing reader scripts.  Schema
        # v2 callers should prefer the explicit validation-qualified names.
        "actual_average_hard_rate": float(hard_rate),
        "average_tokens": float(average_tokens),
        "model_hash": model_hash,
        "checkpoint_model_hash": model_hash,
        "checkpoint_sha256": checkpoint_sha256,
        "validation_manifest_hash": validation_manifest_hash,
        "manifest_bundle_hash": manifest_bundle_hash,
        "git_commit": git_commit,
        "inference_profile": asdict(canonical_profile()),
        "CUBLAS_WORKSPACE_CONFIG": cublas_workspace_config,
        "input_score_set_hash": input_score_set_hash,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


def _validate_threshold_payload(
    payload: Mapping[str, Any],
    *,
    expected_model_hash: str,
    expected_checkpoint_sha256: str,
    expected_manifest_bundle_hash: str | None,
    allow_legacy: bool,
) -> float:
    """Validate canonical v2 threshold provenance before official tokenization."""
    if payload.get("schema_version") != THRESHOLD_SCHEMA_VERSION:
        if not allow_legacy:
            raise ValueError(
                "threshold calibration must use schema v2 canonical provenance; "
                "pass --allow-legacy-threshold-file only for non-official compatibility"
            )
        return _validate_probability(payload.get("threshold"), "threshold_file.threshold")
    if payload.get("split") != "val":
        raise ValueError("threshold_file must originate from validation calibration")
    threshold = _validate_probability(payload.get("threshold"), "threshold_file.threshold")
    threshold_hex = payload.get("threshold_hex")
    if not isinstance(threshold_hex, str):
        raise ValueError("threshold_file.threshold_hex must be a string")
    try:
        reconstructed = float.fromhex(threshold_hex)
    except ValueError as error:
        raise ValueError("threshold_file.threshold_hex is invalid") from error
    if reconstructed != threshold:
        raise ValueError("threshold_file threshold and threshold_hex do not match")
    if payload.get("comparison_operator") != _THRESHOLD_COMPARISON_OPERATOR:
        raise ValueError("threshold_file comparison_operator is incompatible with canonical >= gating")
    if payload.get("score_domain") != _THRESHOLD_SCORE_DOMAIN:
        raise ValueError("threshold_file score_domain is incompatible with gate probabilities")
    profile = payload.get("inference_profile")
    if profile != asdict(canonical_profile()):
        raise ValueError("threshold_file was not calibrated with the canonical inference profile")
    checks: list[tuple[str, str]] = [
        ("model_hash", expected_model_hash),
        ("checkpoint_sha256", expected_checkpoint_sha256),
    ]
    if expected_manifest_bundle_hash is not None:
        checks.append(("manifest_bundle_hash", expected_manifest_bundle_hash))
    for field, expected in checks:
        if payload.get(field) != expected:
            raise ValueError(f"threshold_file {field} does not match the current evaluation provenance")
    return threshold


def _gate_score_set_hash(records: Sequence[CanonicalGateRecord]) -> str:
    """Hash canonical validation IDs, transformed inputs, and FP32 gate scores."""
    return canonical_score_set_hash(
        [(record.sample_id, record.input_tensor_hash, record.gate_scores) for record in records]
    )


def _git_commit() -> str | None:
    """Return the local source commit if available, without exposing any path."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_is_dirty() -> bool:
    """Return whether source files differ from the current local commit."""
    try:
        return bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return True


def _allow_legacy_threshold_file(config: Mapping[str, Any]) -> bool:
    """Read the explicit non-official legacy threshold compatibility switch."""
    inference = config.get("inference")
    if not isinstance(inference, Mapping):
        return False
    value = inference.get("allow_legacy_threshold_file", False)
    if not isinstance(value, bool):
        raise TypeError("Configuration field 'inference.allow_legacy_threshold_file' must be bool")
    return value


def _active_checkpoint_sha256(config: Mapping[str, Any]) -> str | None:
    """Read an evaluator-private provenance value populated after loading a checkpoint."""
    value = config.get("_runtime_checkpoint_sha256")
    return value if isinstance(value, str) else None


def _target_rate(config: Mapping[str, Any]) -> float:
    """Read the configured final dynamic target rate for validation calibration."""
    budget = config.get("budget")
    if not isinstance(budget, Mapping):
        raise ValueError("Configuration field 'budget' must be a mapping for dynamic calibration")
    return _validate_probability(budget.get("target_rate_final"), "budget.target_rate_final")


def _threshold_candidates(values: Sequence[float]) -> tuple[float, ...]:
    """Validate an explicitly requested deterministic calibration candidate set."""
    candidates: Sequence[float] = values
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence) or not candidates:
        raise ValueError("candidate_thresholds must be a nonempty sequence")
    return tuple(sorted({_validate_probability(value, "candidate threshold") for value in candidates}))


def _model_gate(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the adaptive gate mapping with a clear configuration path."""
    model = config.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("Configuration field 'model' must be a mapping")
    gate = model.get("gate")
    if not isinstance(gate, Mapping):
        raise ValueError("Configuration field 'model.gate' must be a mapping")
    return gate


def _configured_gate_mode(config: Mapping[str, Any]) -> str:
    """Read and validate the configured adaptive execution mode."""
    mode = _model_gate(config).get("mode")
    if not isinstance(mode, str) or mode not in _ADAPTIVE_MODES:
        allowed = ", ".join(sorted(_ADAPTIVE_MODES))
        raise ValueError(f"Configuration field 'model.gate.mode' must be one of {allowed}")
    return mode


def _model_name(config: Mapping[str, Any]) -> str:
    """Read one known checkpoint model name from a loaded config mapping."""
    model = config.get("model")
    if not isinstance(model, Mapping) or not isinstance(model.get("name"), str):
        raise ValueError("Configuration field 'model.name' must be a string")
    return str(model["name"])


def _optional_nonnegative_real(config: Mapping[str, Any], section: str, key: str, *, default: float) -> float:
    """Read optional nonnegative configuration numbers with full dotted errors."""
    values = config.get(section)
    if values is None:
        return default
    if not isinstance(values, Mapping):
        raise ValueError(f"Configuration field '{section}' must be a mapping")
    value = values.get(key, default)
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"Configuration field '{section}.{key}' must be a finite nonnegative real")
    return float(value)


def _max_reconstructions(config: Mapping[str, Any]) -> int:
    """Read optional reconstruction-artifact cap without accepting booleans."""
    values = config.get("evaluation")
    if not isinstance(values, Mapping):
        raise ValueError("Configuration field 'evaluation' must be a mapping")
    value = values.get("max_reconstructions", 0)
    if type(value) is not int or value < 0:
        raise ValueError("Configuration field 'evaluation.max_reconstructions' must be nonnegative")
    return value


def _lpips_status(enabled: bool) -> str:
    """Return an honest LPIPS state without importing/downloading weights by default."""
    if not enabled:
        return "not_requested"
    try:
        import lpips  # noqa: F401
    except ImportError:
        return "unavailable: install lpips; automatic downloads are disabled"
    return "unavailable: automatic LPIPS weight downloads are disabled; provide local evaluation separately"


def _csv_row(row: _PerImageRecord) -> dict[str, str | int | float]:
    """Convert one typed record into the required stable CSV schema."""
    return {
        "id": row.sample_id,
        "path": row.path,
        "split": row.split,
        "model_name": row.model_name,
        "gate_mode": row.gate_mode,
        "threshold": _csv_optional(row.threshold),
        "mse": _csv_number(row.mse),
        "psnr": _csv_number(row.psnr),
        "ssim": _csv_number(row.ssim),
        "lpips": _csv_optional(row.lpips),
        "selected_groups": row.selected_groups,
        "token_count": row.token_count,
        "token_bits": row.token_bits,
        "mask_bits": row.mask_bits,
        "core_bits": row.core_bits,
        "core_bpp": _csv_number(row.core_bpp),
        "serialized_bytes": _csv_optional(row.serialized_bytes),
        "gate_probability_mean": _csv_optional(row.gate_probability_mean),
        "gate_probability_std": _csv_optional(row.gate_probability_std),
        "coarse_perplexity": _csv_optional(row.coarse_perplexity),
        "fine_perplexity": _csv_optional(row.fine_perplexity),
    }


def _csv_optional(value: int | float | None) -> str | int:
    """Leave unavailable optional metrics blank rather than inventing values."""
    if value is None:
        return ""
    if isinstance(value, int):
        return value
    return _csv_number(value)


def _csv_number(value: float) -> str:
    """Format finite and infinite metrics deterministically for CSV/JSON provenance."""
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0.0 else "-inf"
    return repr(value)


def _mean(values: Sequence[float]) -> float:
    """Return a finite/inf-aware arithmetic mean for a nonempty sequence."""
    if not values:
        raise ValueError("cannot average an empty sequence")
    if any(math.isnan(value) for value in values):
        return float("nan")
    if any(math.isinf(value) and value > 0.0 for value in values):
        return float("inf")
    if any(math.isinf(value) and value < 0.0 for value in values):
        return float("-inf")
    return sum(values) / len(values)


def _std(values: Sequence[float]) -> float:
    """Return population standard deviation, preserving undefined infinite cases."""
    mean = _mean(values)
    if not math.isfinite(mean):
        return float("nan")
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _quantile(values: Sequence[float], quantile: float) -> float:
    """Return a deterministic linearly interpolated quantile for nonempty values."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _optional_mean(values: Sequence[float | None]) -> float | None:
    """Average available optional scalars or retain absence as ``None``."""
    present = [value for value in values if value is not None]
    return None if not present else _mean(present)


def _csv_float(row: Mapping[str, str], key: str) -> float:
    """Parse one required finite CSV number for fair-comparison arithmetic."""
    raw = row.get(key)
    if raw is None or raw == "":
        raise ValueError(f"comparison CSV field '{key}' must be populated")
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"comparison CSV field '{key}' must be numeric") from error
    if not math.isfinite(value):
        raise ValueError(f"comparison CSV field '{key}' must be finite")
    return value


def _tensor_item(value: torch.Tensor) -> float:
    """Read one finite scalar tensor and preserve legal infinite PSNR values."""
    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise RuntimeError("expected one scalar metric tensor")
    numeric = float(value.detach().item())
    if math.isnan(numeric):
        raise RuntimeError("evaluation metric is NaN")
    return numeric


def _scalar(value: torch.Tensor, name: str) -> float:
    """Read one required finite scalar tensor with a descriptive metric name."""
    numeric = _tensor_item(value)
    if not math.isfinite(numeric):
        raise RuntimeError(f"{name} must be finite")
    return numeric


def _validate_reconstruction_batch(reconstruction: torch.Tensor, target: torch.Tensor) -> None:
    """Confirm output bounds/shape before loss and image metric computation."""
    if reconstruction.shape != target.shape:
        raise RuntimeError("evaluation reconstruction shape does not match target images")
    if not torch.isfinite(reconstruction).all():
        raise RuntimeError("evaluation reconstruction is NaN or Inf")
    if reconstruction.amin().item() < 0.0 or reconstruction.amax().item() > 1.0:
        raise RuntimeError("evaluation reconstruction values must lie in [0, 1]")


def _require_finite_tensor(value: torch.Tensor, name: str) -> None:
    """Reject nonfinite evaluator losses before they are persisted as artifacts."""
    if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
        raise RuntimeError(f"{name} is NaN or Inf during evaluation")


def _as_plain_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Make the exact dictionary shape expected by the frozen data-loader API."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    return dict(config)


def _validate_split(split: str) -> str:
    """Return one frozen manifest split name or name invalid caller input."""
    if not isinstance(split, str) or split not in _SPLITS:
        raise ValueError(f"split must be one of {', '.join(sorted(_SPLITS))}, got {split!r}")
    return split


def _validate_probability(value: object, name: str) -> float:
    """Require one finite non-boolean probability in the closed unit interval."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be a finite real number in [0, 1]")
    return float(value)


def _resolve_device(device: torch.device | str | None) -> torch.device:
    """Choose CUDA when available or validate an explicit device selection."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        resolved = torch.device(device)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"device must be a valid torch device, got {device!r}") from error
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA evaluation was requested but CUDA is not available")
    return resolved


def _module_device(model: object) -> torch.device | None:
    """Return a parameter device, allowing probability-only test stand-ins."""
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return None
    try:
        return next(parameters()).device
    except StopIteration:
        return None


def _restore_model_weights(model: torch.nn.Module, state: object) -> None:
    """Strictly restore only model state from a validated trainer checkpoint."""
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint model state must be a mapping")
    try:
        model.load_state_dict(state, strict=True)
    except Exception as error:
        raise ValueError(f"checkpoint model state is incompatible with the current model: {error}") from error


def _require_nonempty_loader(loader: DataLoader[Any], split: str) -> None:
    """Reject selected empty manifest data before writing evaluation artifacts."""
    dataset = getattr(loader, "dataset", None)
    if dataset is None or len(dataset) == 0:
        raise ValueError(f"the {split} dataset is empty; cannot evaluate")


def _prepare_output_directory(output_dir: str | Path) -> Path:
    """Create a new/empty destination without deleting prior evaluation results."""
    if not isinstance(output_dir, (str, Path)) or (isinstance(output_dir, str) and not output_dir):
        raise ValueError("output_dir must be a non-empty str or pathlib.Path")
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        if not destination.is_dir():
            raise ValueError(f"output_dir must be a directory, got file '{destination}'")
        if any(destination.iterdir()):
            raise FileExistsError(f"output_dir already exists and is not empty: '{destination}'")
    else:
        destination.mkdir(parents=True, exist_ok=False)
    return destination


def _unpack_batch(batch: object, device: torch.device) -> tuple[torch.Tensor, list[str], list[str]]:
    """Move one frozen manifest batch to device with metadata validation."""
    if not isinstance(batch, Mapping) or not {"image", "id", "path"}.issubset(batch):
        raise ValueError("data loader batch must contain image, id, and path fields")
    images = batch["image"]
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0:
        raise ValueError("data loader image batch must have nonempty shape [B,C,H,W]")
    sample_ids = _string_sequence(batch["id"], "id", images.shape[0])
    paths = _string_sequence(batch["path"], "path", images.shape[0])
    return images.to(device, non_blocking=device.type == "cuda"), sample_ids, paths


def _string_sequence(value: object, name: str, count: int) -> list[str]:
    """Normalize one collated metadata field into exactly ``count`` strings."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != count:
        raise ValueError(f"data loader batch field '{name}' must be a string sequence of length {count}")
    if not all(isinstance(item, str) for item in value):
        raise ValueError(f"data loader batch field '{name}' must contain only strings")
    return list(value)


def _save_reconstruction_pairs(
    directory: Path,
    *,
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    start_index: int,
    maximum: int,
) -> int:
    """Save a bounded number of original/reconstruction PNG pairs."""
    if maximum <= 0:
        return 0
    from torchvision.utils import save_image

    count = min(maximum, originals.shape[0])
    try:
        for offset in range(count):
            image_index = start_index + offset
            save_image(originals[offset].detach().to(device="cpu", dtype=torch.float32), directory / f"original_{image_index:04d}.png")
            save_image(reconstructions[offset].detach().to(device="cpu", dtype=torch.float32), directory / f"reconstruction_{image_index:04d}.png")
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(f"could not save reconstruction artifacts in '{directory}': {error}") from error
    return count


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Persist strict JSON while representing unavailable nonfinite values honestly."""
    try:
        path.write_text(
            json.dumps(_json_safe(payload), allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as error:
        raise RuntimeError(f"could not write JSON artifact '{path}': {error}") from error


def _json_safe(value: Any) -> Any:
    """Recursively make metrics JSON legal without inventing replacement numbers."""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0.0 else "-inf"
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    return value


def _format_metric_for_log(value: object) -> str:
    """Format a finite/infinite aggregate metric for one concise log message."""
    if isinstance(value, str):
        return value
    return f"{float(value):.6f}"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse evaluation or comparison command lines without training controls."""
    parser = argparse.ArgumentParser(description="Evaluate fixed/adaptive VQ checkpoints or compare evaluation runs.")
    parser.add_argument("--config", help="YAML configuration for evaluation")
    parser.add_argument("--checkpoint", help="Compatible checkpoint for evaluation")
    parser.add_argument("--split", choices=sorted(_SPLITS), help="Manifest split for evaluation")
    parser.add_argument("--device", help="Optional torch device such as cpu or cuda")
    parser.add_argument("--output-dir", required=True, help="New or empty evaluation/comparison output directory")
    parser.add_argument("--mode", choices=sorted(_EVALUATION_MODES), help="Optional explicit evaluation mode")
    parser.add_argument("--threshold", type=float, help="Explicit dynamic hard-gate threshold")
    parser.add_argument("--threshold-file", help="Validation threshold_calibration.json")
    parser.add_argument("--calibrate-threshold", action="store_true", help="Calibrate dynamic threshold on validation only")
    parser.add_argument("--candidate-thresholds", type=float, nargs="+", help="Optional candidate threshold grid")
    parser.add_argument("--tokens", help="Saved TokenPacket file/directory for independent decode evaluation")
    parser.add_argument("--strict-manifest-hash", action="store_true", help="Reject threshold files from a different manifest")
    parser.add_argument("--lpips", action="store_true", help="Request optional LPIPS only when local dependencies/weights exist")
    parser.add_argument("--inference-profile", choices=("canonical", "fast"), help="Canonical is required for official dynamic metrics")
    parser.add_argument("--official", action="store_true", help="Measure official dynamic quality from decoded TokenPackets")
    parser.add_argument("--allow-dirty-git", action="store_true", help="Explicitly allow non-reproducible official evaluation")
    parser.add_argument("--allow-legacy-threshold-file", action="store_true", help="Allow legacy threshold JSON only for non-official compatibility")
    parser.add_argument("--compare", nargs="+", help="Two or more evaluation directories to compare")
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run unified evaluation or an ID-aligned fair-comparison table."""
    args = _parse_args(argv)
    if args.compare is not None:
        if args.config or args.checkpoint or args.split:
            raise ValueError("--compare cannot be combined with --config, --checkpoint, or --split")
        comparison = compare_evaluation_runs(args.compare, output_dir=args.output_dir)
        configure_console_logger("dynamic_discrete_compression.evaluate").info("Wrote comparison: %s", comparison)
        return 0
    if not args.config or not args.checkpoint or not args.split:
        raise ValueError("evaluation requires --config, --checkpoint, and --split")
    config = load_config(args.config, overrides=args.overrides)
    if args.allow_legacy_threshold_file:
        inference = config.get("inference")
        if not isinstance(inference, dict):
            raise ValueError("--allow-legacy-threshold-file requires an inference config mapping")
        inference["allow_legacy_threshold_file"] = True
    if args.official and args.allow_legacy_threshold_file:
        raise ValueError("official evaluation cannot use a legacy threshold file")
    evaluate_checkpoint(
        config,
        args.checkpoint,
        split=args.split,
        output_dir=args.output_dir,
        device=args.device,
        gate_mode=args.mode,
        threshold=args.threshold,
        threshold_file=args.threshold_file,
        calibrate_threshold=args.calibrate_threshold,
        candidate_thresholds=args.candidate_thresholds,
        tokens_path=args.tokens,
        strict_manifest_hash=args.strict_manifest_hash,
        lpips=args.lpips,
        inference_profile=args.inference_profile,
        official=args.official,
        allow_dirty_git=args.allow_dirty_git,
    )
    return 0


__all__ = [
    "EvaluationResult",
    "calibrate_gate_threshold",
    "compare_evaluation_runs",
    "evaluate_checkpoint",
    "main",
]


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
