"""Inspect completed real-image pilot artifacts without training or calibration.

The module deliberately consumes files produced by ``scripts/run_pilot.sh``.
It never changes a model, checkpoint, threshold, or manifest.  A failing pilot
still emits a machine-readable health report so that an experiment can be
stopped with evidence rather than silently retried with altered criteria.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn.functional as functional
import yaml

# The inspector is normally the last command before a package audit.  Its local
# imports must not create a cache artifact that would invalidate that audit.
sys.dont_write_bytecode = True

# ``python scripts/inspect_pilot.py`` makes ``scripts/`` the import root.  Keep
# the documented direct CLI usable from any caller directory without requiring
# package installation.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from compression.bitrate import adaptive_token_bitrate, packet_bitrate
from compression.format import TokenFormatError, load_packet
from datasets.image_folder import build_dataloaders
from metrics.complexity import compute_complexity_metrics, normalize_complexity_metrics
from models.adaptive_cfrvq import AdaptiveCFRVQ
from train import build_model
from utils.checkpoint import load_checkpoint


_EVALUATION_DIRS = {
    "fixed": "evaluations/fixed_test",
    "coarse": "evaluations/shared_coarse_test",
    "full": "evaluations/shared_full_test",
    "dynamic": "evaluations/dynamic_r050_test",
    "static": "evaluations/static_192_test",
    "saved_tokens": "evaluations/dynamic_r050_saved_tokens",
}
_CHECKPOINT_FILES = (
    "fixed/checkpoints/last.pt",
    "fixed/checkpoints/best.pt",
    "shared/checkpoints/last.pt",
    "shared/checkpoints/shared_pretrain.pt",
    "dynamic_r050/checkpoints/last.pt",
    "dynamic_r050/checkpoints/best.pt",
    "dynamic_r050/checkpoints/best_budget.pt",
    "dynamic_r050/checkpoints/checkpoint_selection.json",
    "static_192/checkpoints/last.pt",
    "static_192/checkpoints/best.pt",
)
_PLOT_NAMES = {
    "token_histogram": "token_histogram.png",
    "gate_probability_histogram": "gate_probability_histogram.png",
    "coarse_full_quality_gap": "coarse_full_quality_gap.png",
    "training_health": "training_health.png",
}


def evaluate_health(evidence: Mapping[str, object]) -> dict[str, Any]:
    """Classify a pilot against fixed health rules without changing thresholds.

    The input is intentionally plain data so the decision policy can be tested
    independently from checkpoint loading and is serialized verbatim under the
    ``metrics`` field of ``pilot_health.json``.
    """
    blockers: list[str] = []
    warnings: list[str] = []

    def flag(condition: bool, message: str) -> None:
        if condition:
            blockers.append(message)

    def warn(condition: bool, message: str) -> None:
        if condition:
            warnings.append(message)

    def number(name: str) -> float:
        value = evidence.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            blockers.append(f"missing or non-numeric pilot metric: {name}")
            return math.nan
        converted = float(value)
        if not math.isfinite(converted):
            blockers.append(f"non-finite pilot metric: {name}")
        return converted

    flag(evidence.get("numeric_finite") is not True, "training/evaluation logs contain NaN or Inf")
    flag(evidence.get("checkpoint_complete") is not True, "required pilot checkpoint artifact is missing")
    warn(evidence.get("loss_decreased") is not True, "loss did not show a decreasing first-to-last trend")

    selected_epoch = number("selected_epoch")
    ramp_epochs = number("dynamic_ramp_epochs")
    flag(selected_epoch < ramp_epochs, "best_budget checkpoint was selected before the post-ramp window")
    warn(evidence.get("constraint_satisfied") is not True, "best_budget checkpoint used the rate-error fallback")

    full_psnr = number("full_psnr")
    coarse_psnr = number("coarse_psnr")
    full_mse = number("full_mse")
    coarse_mse = number("coarse_mse")
    flag(full_psnr <= coarse_psnr or full_mse >= coarse_mse, "full endpoint is not better than coarse endpoint")
    warn(full_psnr - coarse_psnr < 0.2, "full endpoint PSNR gain over coarse is below 0.2 dB")

    calibrated_rate = number("calibrated_hard_rate")
    flag(abs(calibrated_rate - 0.5) > 0.02, "validation threshold calibration misses rho=0.50 by more than 0.02")
    token_mean = number("test_token_mean")
    token_std = number("test_token_std")
    flag(not 187.0 <= token_mean <= 197.0, "dynamic test average tokens are outside [187, 197]")
    flag(token_std == 0.0, "dynamic token standard deviation is zero")
    warn(token_std < 4.0, "dynamic token standard deviation is below the recommended 4")
    warn(number("test_token_mode_fraction") >= 0.8, "dynamic token-count mode accounts for at least 80% of images")
    warn(number("all_zero_fraction") >= 0.2, "all-zero dynamic masks occur in at least 20% of images")
    warn(number("all_one_fraction") >= 0.2, "all-one dynamic masks occur in at least 20% of images")
    warn(evidence.get("gate_probabilities_collapsed") is True, "gate probabilities are concentrated near one collapse point")
    flag(evidence.get("gate_gradient_seen") is not True, "no finite non-zero gate gradient was logged during dynamic training")

    coarse_perplexity = number("coarse_perplexity")
    fine_perplexity = number("fine_perplexity")
    flag(coarse_perplexity <= 0.0, "coarse codebook perplexity is not positive")
    flag(fine_perplexity <= 1.0, "fine codebook perplexity is at most 1")
    warn(number("fine_dead_code_fraction") > 0.9, "fine dead-code fraction exceeds 0.9")

    codec_error = number("codec_max_abs_error")
    flag(codec_error > 1e-6, "saved-token reconstruction differs from direct dynamic reconstruction")
    flag(evidence.get("codec_token_match") is not True, "saved TokenPacket token counts differ from direct dynamic outputs")
    flag(evidence.get("codec_core_bits_match") is not True, "saved TokenPacket core bits differ from direct dynamic outputs")
    flag(evidence.get("codec_has_only_discrete_arrays") is not True, "a TokenPacket contains a continuous feature array")
    flag(number("codec_mask_bits") != 64.0, "dynamic TokenPacket side-information mask is not accounted as 64 bits")
    flag(evidence.get("dynamic_endpoint_only") is True, "dynamic output is always the 64-token or 320-token endpoint")

    status = "fail" if blockers else "warning" if warnings else "pass"
    return {
        "status": status,
        "blockers": blockers,
        "warnings": warnings,
        "metrics": _jsonable(dict(evidence)),
    }


def write_inspection_outputs(
    root: str | Path,
    *,
    report: Mapping[str, Any],
    summary_rows: Sequence[Mapping[str, object]],
    token_values: Sequence[float],
    gate_probabilities: Sequence[float],
    training_series: Mapping[str, Sequence[float]],
) -> dict[str, Path]:
    """Write pilot health JSON/CSV/text and four headless diagnostic figures."""
    destination = Path(root).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        "health": destination / "pilot_health.json",
        "summary": destination / "pilot_summary.csv",
        "failure_reasons": destination / "pilot_failure_reasons.txt",
        **{name: destination / filename for name, filename in _PLOT_NAMES.items()},
    }
    paths["health"].write_text(
        json.dumps(_jsonable(dict(report)), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_summary_csv(paths["summary"], summary_rows)
    _write_failure_reasons(paths["failure_reasons"], report)
    _plot_token_histogram(paths["token_histogram"], token_values)
    _plot_gate_histogram(paths["gate_probability_histogram"], gate_probabilities)
    _plot_coarse_full_gap(paths["coarse_full_quality_gap"], summary_rows)
    _plot_training_health(paths["training_health"], training_series)
    return paths


def inspect_pilot(
    root: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Inspect a completed pilot directory and write the required deliverables.

    Codec verification intentionally recomputes direct dynamic reconstructions
    from the saved dynamic checkpoint and compares them against decoded token
    packets.  This verifies the independent decode path rather than trusting a
    precomputed metric file.
    """
    destination = Path(root).expanduser().resolve()
    if not destination.is_dir():
        raise FileNotFoundError(f"pilot root does not exist or is not a directory: '{destination}'")

    collection_errors: list[str] = []
    metadata = _read_json(destination / "pilot_run.json", collection_errors, "pilot metadata")
    metric_files = {
        name: destination / relative / "metrics.json" for name, relative in _EVALUATION_DIRS.items()
    }
    metrics = {
        name: _read_json(path, collection_errors, f"{name} evaluation metrics")
        for name, path in metric_files.items()
    }
    for name, relative in _EVALUATION_DIRS.items():
        per_image_path = destination / relative / "per_image.csv"
        if not per_image_path.is_file():
            collection_errors.append(f"missing {name} evaluation per-image CSV: {per_image_path}")
    dynamic_rows = _read_csv(
        destination / _EVALUATION_DIRS["dynamic"] / "per_image.csv",
        collection_errors,
        "dynamic per-image CSV",
    )
    selection = _read_json(
        destination / "dynamic_r050/checkpoints/checkpoint_selection.json",
        collection_errors,
        "dynamic checkpoint selection",
    )
    calibration = _read_json(
        destination / _EVALUATION_DIRS["dynamic"].replace("test", "val") / "threshold_calibration.json",
        collection_errors,
        "dynamic validation threshold calibration",
    )
    checkpoint_complete = all((destination / relative).is_file() for relative in _CHECKPOINT_FILES)
    if not checkpoint_complete:
        collection_errors.append("one or more required pilot checkpoints are missing")

    training = _collect_training_health(destination, collection_errors)
    evidence = _base_evidence(
        metrics=metrics,
        dynamic_rows=dynamic_rows,
        selection=selection,
        calibration=calibration,
        checkpoint_complete=checkpoint_complete,
        training=training,
    )
    codec = _validate_saved_tokens(destination, metadata, calibration, device, collection_errors)
    evidence.update(codec)
    local_probabilities = codec.get("local_gate_probabilities")
    if isinstance(local_probabilities, Sequence):
        evidence["gate_probabilities_collapsed"] = _collapsed_probabilities(local_probabilities)
    content_metrics = _content_relationships(dynamic_rows, collection_errors)
    evidence.update(content_metrics)
    report = evaluate_health(evidence)
    report["blockers"] = collection_errors + list(report["blockers"])
    if collection_errors:
        report["status"] = "fail"
    report["artifact_paths"] = {
        "root": str(destination),
        "manifest_dir": str(metadata.get("manifest_dir", "")) if isinstance(metadata, Mapping) else "",
        "dynamic_checkpoint": str(destination / "dynamic_r050/checkpoints/best_budget.pt"),
        "dynamic_tokens": str(destination / "tokens"),
    }
    report["commit_hash"] = (
        metadata.get("commit_hash")
        if isinstance(metadata.get("commit_hash"), str)
        else _git_commit(destination)
    )
    report["manifest_hash"] = _manifest_hash_from_metadata(metadata, collection_errors)
    dynamic_checkpoint = destination / "dynamic_r050/checkpoints/best_budget.pt"
    report["checkpoint_hash"] = _sha256_file(dynamic_checkpoint) if dynamic_checkpoint.is_file() else None
    if isinstance(report.get("metrics"), dict) and isinstance(metadata, Mapping):
        report["metrics"].update(
            {
                "pilot_device": metadata.get("device"),
                "pilot_batch_size": metadata.get("batch_size"),
                "pilot_duration_seconds": metadata.get("duration_seconds"),
                "manifest_split_counts": metadata.get("split_counts"),
            }
        )

    summary_rows = _summary_rows(metrics)
    token_values = _numeric_column(dynamic_rows, "token_count", collection_errors)
    gate_values = (
        [float(value) for value in local_probabilities]
        if isinstance(local_probabilities, Sequence)
        else _numeric_column(dynamic_rows, "gate_probability_mean", collection_errors)
    )
    training_series = training["series"] if isinstance(training.get("series"), Mapping) else {}
    write_inspection_outputs(
        destination,
        report=report,
        summary_rows=summary_rows,
        token_values=token_values,
        gate_probabilities=gate_values,
        training_series=training_series,
    )
    return report


def _base_evidence(
    *,
    metrics: Mapping[str, Mapping[str, Any]],
    dynamic_rows: Sequence[Mapping[str, str]],
    selection: Mapping[str, Any],
    calibration: Mapping[str, Any],
    checkpoint_complete: bool,
    training: Mapping[str, Any],
) -> dict[str, object]:
    """Translate standard artifacts into the fixed health-policy input schema."""
    token_values = _numeric_column(dynamic_rows, "token_count", [])
    gate_values = _numeric_column(dynamic_rows, "gate_probability_mean", [])
    token_mode_fraction = _mode_fraction(token_values)
    selected_epoch = _finite_metric(selection, "selected_epoch")
    ramp = _finite_metric(training.get("dynamic_config", {}), "dynamic_ramp_epochs")
    local_gate_values = training.get("gate_values", gate_values)
    return {
        "numeric_finite": bool(training.get("numeric_finite", False)) and _all_metric_values_finite(metrics),
        "loss_decreased": bool(training.get("loss_decreased", False)),
        "checkpoint_complete": checkpoint_complete,
        "selected_epoch": selected_epoch,
        "dynamic_ramp_epochs": ramp,
        "constraint_satisfied": selection.get("constraint_satisfied") is True,
        "full_psnr": _finite_metric(metrics.get("full", {}), "psnr_mean"),
        "coarse_psnr": _finite_metric(metrics.get("coarse", {}), "psnr_mean"),
        "full_mse": _finite_metric(metrics.get("full", {}), "mse_mean"),
        "coarse_mse": _finite_metric(metrics.get("coarse", {}), "mse_mean"),
        "calibrated_hard_rate": _finite_metric(calibration, "actual_average_hard_rate"),
        "test_token_mean": _finite_metric(metrics.get("dynamic", {}), "token_mean"),
        "test_token_std": _finite_metric(metrics.get("dynamic", {}), "token_std"),
        "test_token_mode_fraction": token_mode_fraction,
        "all_zero_fraction": _finite_metric(metrics.get("dynamic", {}), "all_zero_mask_fraction"),
        "all_one_fraction": _finite_metric(metrics.get("dynamic", {}), "all_one_mask_fraction"),
        "gate_probabilities_collapsed": _collapsed_probabilities(local_gate_values),
        "gate_gradient_seen": bool(training.get("gate_gradient_seen", False)),
        "coarse_perplexity": _finite_metric(metrics.get("dynamic", {}), "coarse_perplexity_mean"),
        "fine_perplexity": _finite_metric(metrics.get("dynamic", {}), "fine_perplexity_mean"),
        "fine_dead_code_fraction": _finite_metric(metrics.get("dynamic", {}), "fine_dead_code_fraction"),
        "codec_max_abs_error": math.nan,
        "codec_token_match": False,
        "codec_core_bits_match": False,
        "codec_has_only_discrete_arrays": False,
        "codec_mask_bits": math.nan,
        "dynamic_endpoint_only": bool(token_values) and all(value in (64.0, 320.0) for value in token_values),
    }


def _collect_training_health(root: Path, errors: list[str]) -> dict[str, Any]:
    """Scan all JSONL training logs for numerical and gate-gradient evidence."""
    output_names = ("fixed", "shared", "dynamic_r050", "static_192")
    numeric_finite = True
    train_totals: list[float] = []
    val_totals: list[float] = []
    gate_values: list[float] = []
    gate_gradient_seen = False
    for name in output_names:
        epochs = _read_jsonl(root / name / "logs/epochs.jsonl", errors, f"{name} epoch log")
        steps = _read_jsonl(root / name / "logs/train.jsonl", errors, f"{name} training log")
        for record in [*epochs, *steps]:
            if not _tree_numbers_finite(record):
                numeric_finite = False
        for record in epochs:
            train = record.get("train")
            val = record.get("val")
            if isinstance(train, Mapping):
                value = _finite_metric(train, "total")
                if math.isfinite(value):
                    train_totals.append(value)
            if isinstance(val, Mapping):
                value = _finite_metric(val, "total")
                if math.isfinite(value):
                    val_totals.append(value)
        for record in steps:
            probability = _finite_metric(record, "gate_probability_mean")
            if math.isfinite(probability):
                gate_values.append(probability)
            gradient = _finite_metric(record, "gate_parameter_grad_norm")
            if math.isfinite(gradient) and gradient > 0.0:
                gate_gradient_seen = True

    dynamic_config: dict[str, float] = {"dynamic_ramp_epochs": math.nan}
    resolved = root / "dynamic_r050/resolved_config.yaml"
    if resolved.is_file():
        try:
            loaded = yaml.safe_load(resolved.read_text(encoding="utf-8"))
            phases = loaded["train"]["phases"]
            dynamic_config["dynamic_ramp_epochs"] = float(phases["dynamic_ramp_epochs"])
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
            errors.append(f"could not read dynamic ramp configuration: {error}")
    else:
        errors.append(f"missing dynamic resolved config: {resolved}")
    return {
        "numeric_finite": numeric_finite,
        "loss_decreased": bool(train_totals) and train_totals[-1] < train_totals[0],
        "gate_gradient_seen": gate_gradient_seen,
        "gate_values": gate_values,
        "dynamic_config": dynamic_config,
        "series": {"train_total": train_totals, "val_total": val_totals},
    }


def _validate_saved_tokens(
    root: Path,
    metadata: Mapping[str, Any],
    calibration: Mapping[str, Any],
    device: str | torch.device,
    errors: list[str],
) -> dict[str, object]:
    """Directly compare every saved token packet with a dynamic model forward."""
    defaults: dict[str, object] = {
        "codec_max_abs_error": math.nan,
        "codec_token_match": False,
        "codec_core_bits_match": False,
        "codec_has_only_discrete_arrays": False,
        "codec_mask_bits": math.nan,
        "residual_gate_spearman": math.nan,
    }
    checkpoint_path = root / "dynamic_r050/checkpoints/best_budget.pt"
    token_dir = root / "tokens"
    threshold = _finite_metric(calibration, "threshold")
    if not checkpoint_path.is_file() or not token_dir.is_dir() or not math.isfinite(threshold):
        errors.append("cannot perform codec validation: checkpoint, token directory, or calibrated threshold is missing")
        return defaults
    try:
        runtime = torch.device(device)
        if runtime.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA codec inspection was requested but CUDA is unavailable")
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        config = checkpoint["config"]
        if not isinstance(config, Mapping):
            raise ValueError("dynamic checkpoint config is not a mapping")
        model = build_model(config).to(runtime)
        if not isinstance(model, AdaptiveCFRVQ):
            raise ValueError("dynamic checkpoint did not construct AdaptiveCFRVQ")
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        loader = build_dataloaders(config)["test"]
        maximum = 0.0
        tokens_match = True
        bits_match = True
        discrete_only = True
        mask_bits = 64
        gate_values: list[float] = []
        residual_values: list[float] = []
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(runtime)
                sample_ids = [str(value) for value in batch["id"]]
                output = model(images, gate_mode="dynamic", threshold=threshold)
                packets = []
                for sample_id in sample_ids:
                    packet_path = token_dir / f"{sample_id}.npz"
                    if not packet_path.is_file():
                        raise FileNotFoundError(f"missing TokenPacket for test id {sample_id}: {packet_path}")
                    packets.append(load_packet(packet_path))
                    discrete_only = discrete_only and _packet_has_only_discrete_arrays(packet_path)
                decoded = model.decode_tokens(packets)
                maximum = max(maximum, float((output.reconstruction - decoded).abs().max().item()))
                for index, packet in enumerate(packets):
                    rate = packet_bitrate(packet)
                    direct_tokens = int(output.token_count[index].item())
                    expected = adaptive_token_bitrate(direct_tokens, packet.kc, packet.kf, mask_bits=64)
                    tokens_match = tokens_match and rate.token_count == direct_tokens
                    bits_match = bits_match and rate.core_bits == expected.core_bits and rate.mask_bits == 64
                    mask_bits = rate.mask_bits
                z_f = model.encoder(images)
                coarse = model.coarse_quantizer(model.coarse_head(z_f))
                base = model.coarse_upsampler(coarse.quantized)
                residual = z_f - base.detach()
                gate_features = torch.cat(
                    (functional.avg_pool2d(z_f, 2), functional.avg_pool2d(residual.abs(), 2)),
                    dim=1,
                )
                _logits, probabilities = model.gate(gate_features)
                gate_values.extend(probabilities.flatten().detach().cpu().tolist())
                residual_energy = functional.avg_pool2d(residual.abs().mean(dim=1, keepdim=True), 2)
                residual_values.extend(residual_energy.flatten().detach().cpu().tolist())
        defaults.update(
            {
                "codec_max_abs_error": maximum,
                "codec_token_match": tokens_match,
                "codec_core_bits_match": bits_match,
                "codec_has_only_discrete_arrays": discrete_only,
                "codec_mask_bits": mask_bits,
                "residual_gate_spearman": _spearman(gate_values, residual_values),
                "local_gate_probabilities": gate_values,
            }
        )
    except (OSError, ValueError, KeyError, RuntimeError, TokenFormatError) as error:
        errors.append(f"codec validation failed: {error}")
    return defaults


def _content_relationships(
    rows: Sequence[Mapping[str, str]],
    errors: list[str],
) -> dict[str, object]:
    """Report complexity/token and complexity/quality relationships from real paths."""
    paths = [Path(row.get("path", "")) for row in rows]
    if not rows or any(not path.is_file() for path in paths):
        errors.append("cannot compute content relationships: dynamic per-image paths are missing")
        return {
            "complexity_token_spearman": math.nan,
            "complexity_psnr_spearman": math.nan,
            "complexity_ssim_spearman": math.nan,
            "low_complexity_token_mean": math.nan,
            "high_complexity_token_mean": math.nan,
        }
    try:
        raw = [compute_complexity_metrics(path) for path in paths]
        edge = torch.cat([metric.edge_energy for metric in raw])
        high = torch.cat([metric.high_frequency_energy for metric in raw])
        complexity = normalize_complexity_metrics(type(raw[0])(edge, high)).complexity.tolist()
        tokens = _numeric_column(rows, "token_count", errors)
        psnr = _numeric_column(rows, "psnr", errors)
        ssim = _numeric_column(rows, "ssim", errors)
        lower = float(np.quantile(complexity, 0.25))
        upper = float(np.quantile(complexity, 0.75))
        low = [token for token, value in zip(tokens, complexity, strict=True) if value <= lower]
        high_values = [token for token, value in zip(tokens, complexity, strict=True) if value >= upper]
        return {
            "complexity_token_spearman": _spearman(complexity, tokens),
            "complexity_psnr_spearman": _spearman(complexity, psnr),
            "complexity_ssim_spearman": _spearman(complexity, ssim),
            "low_complexity_token_mean": _mean_or_nan(low),
            "high_complexity_token_mean": _mean_or_nan(high_values),
        }
    except (OSError, RuntimeError, ValueError) as error:
        errors.append(f"content relationship computation failed: {error}")
        return {
            "complexity_token_spearman": math.nan,
            "complexity_psnr_spearman": math.nan,
            "complexity_ssim_spearman": math.nan,
            "low_complexity_token_mean": math.nan,
            "high_complexity_token_mean": math.nan,
        }


def _read_json(path: Path, errors: list[str], label: str) -> Mapping[str, Any]:
    """Read one required JSON object while retaining a reportable failure."""
    if not path.is_file():
        errors.append(f"missing {label}: {path}")
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"could not read {label}: {error}")
        return {}
    if not isinstance(value, Mapping):
        errors.append(f"{label} must be a JSON object: {path}")
        return {}
    return value


def _read_jsonl(path: Path, errors: list[str], label: str) -> list[Mapping[str, Any]]:
    """Read strict nonempty JSONL records while preserving all parse errors."""
    if not path.is_file():
        errors.append(f"missing {label}: {path}")
        return []
    records: list[Mapping[str, Any]] = []
    try:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            parsed = json.loads(line)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"line {line_number} is not a JSON object")
            records.append(parsed)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        errors.append(f"could not read {label}: {error}")
        return []
    if not records:
        errors.append(f"{label} has no records: {path}")
    return records


def _read_csv(path: Path, errors: list[str], label: str) -> list[dict[str, str]]:
    """Read an artifact CSV and require at least one row."""
    if not path.is_file():
        errors.append(f"missing {label}: {path}")
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as error:
        errors.append(f"could not read {label}: {error}")
        return []
    if not rows:
        errors.append(f"{label} is empty: {path}")
    return rows


def _finite_metric(mapping: object, field: str) -> float:
    """Return one finite artifact number, or NaN for the health classifier."""
    if not isinstance(mapping, Mapping):
        return math.nan
    value = mapping.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.nan
    parsed = float(value)
    return parsed if math.isfinite(parsed) else math.nan


def _numeric_column(rows: Sequence[Mapping[str, str]], field: str, errors: list[str]) -> list[float]:
    """Parse one finite CSV column and append a clear error on malformed rows."""
    values: list[float] = []
    for index, row in enumerate(rows, start=2):
        try:
            value = float(row[field])
        except (KeyError, TypeError, ValueError):
            errors.append(f"CSV field '{field}' is missing or invalid at row {index}")
            return []
        if not math.isfinite(value):
            errors.append(f"CSV field '{field}' is non-finite at row {index}")
            return []
        values.append(value)
    return values


def _all_metric_values_finite(metrics: Mapping[str, Mapping[str, Any]]) -> bool:
    """Ensure existing numeric evaluation aggregates are not NaN/Inf."""
    if not metrics:
        return False
    for metric in metrics.values():
        for value in metric.values():
            if isinstance(value, float) and not math.isfinite(value):
                return False
    return all(bool(metric) for metric in metrics.values())


def _tree_numbers_finite(value: object) -> bool:
    """Recursively reject non-finite scalar numbers in JSONL logs."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, Mapping):
        return all(_tree_numbers_finite(item) for item in value.values())
    if isinstance(value, Sequence):
        return all(_tree_numbers_finite(item) for item in value)
    return False


def _mode_fraction(values: Sequence[float]) -> float:
    """Return the dominant exact token count's fraction, preserving ties."""
    if not values:
        return math.nan
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return max(counts.values()) / len(values)


def _collapsed_probabilities(values: object) -> bool:
    """Flag a set concentrated entirely near 0, 0.5, or 1 without changing it."""
    if not isinstance(values, Sequence) or not values:
        return True
    parsed = [float(value) for value in values]
    if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in parsed):
        return True
    return any(all(abs(value - center) <= 0.02 for value in parsed) for center in (0.0, 0.5, 1.0))


def _packet_has_only_discrete_arrays(path: Path) -> bool:
    """Reject any floating payload from a supposedly discrete packet container."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            return not any(np.issubdtype(archive[name].dtype, np.floating) for name in archive.files)
    except (OSError, ValueError):
        return False


def _spearman(left: Sequence[float], right: Sequence[float]) -> float:
    """Compute tie-aware Spearman correlation without an optional SciPy dependency."""
    if len(left) != len(right) or len(left) < 2:
        return math.nan
    left_array = np.asarray(left, dtype=np.float64)
    right_array = np.asarray(right, dtype=np.float64)
    if not np.isfinite(left_array).all() or not np.isfinite(right_array).all():
        return math.nan
    left_ranks = _average_ranks(left_array)
    right_ranks = _average_ranks(right_array)
    left_centered = left_ranks - left_ranks.mean()
    right_centered = right_ranks - right_ranks.mean()
    denominator = float(np.sqrt((left_centered**2).sum() * (right_centered**2).sum()))
    return math.nan if denominator == 0.0 else float((left_centered * right_centered).sum() / denominator)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return one-based average ranks for equal values."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def _summary_rows(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, object]]:
    """Build a compact one-row-per-evaluation pilot summary CSV source."""
    rows: list[dict[str, object]] = []
    for name in ("fixed", "coarse", "full", "dynamic", "static", "saved_tokens"):
        metric = metrics.get(name, {})
        rows.append(
            {
                "name": name,
                "psnr": _finite_metric(metric, "psnr_mean"),
                "mse": _finite_metric(metric, "mse_mean"),
                "ssim": _finite_metric(metric, "ssim_mean"),
                "token_mean": _finite_metric(metric, "token_mean"),
                "core_bits_mean": _finite_metric(metric, "core_bits_mean"),
            }
        )
    return rows


def _manifest_hash_from_metadata(metadata: Mapping[str, Any], errors: list[str]) -> str | None:
    """Hash exact manifest bytes from the run metadata without inspecting images."""
    manifest_value = metadata.get("manifest_dir") if isinstance(metadata, Mapping) else None
    if not isinstance(manifest_value, str) or not manifest_value:
        errors.append("pilot metadata lacks manifest_dir")
        return None
    directory = Path(manifest_value)
    digest = hashlib.sha256()
    try:
        for name in ("train.jsonl", "val.jsonl", "test.jsonl", "classes.txt"):
            path = directory / name
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    except OSError as error:
        errors.append(f"could not hash pilot manifests: {error}")
        return None
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    """Hash an existing checkpoint in bounded streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(root: Path) -> str:
    """Return the repository commit when available without leaking paths."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unknown"
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else "unknown"


def _write_summary_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write a stable union-schema CSV even when an inspection has failures."""
    fields = sorted({key for row in rows for key in row}) or ["name"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: _csv_value(row.get(key)) for key in fields} for row in rows])


def _write_failure_reasons(path: Path, report: Mapping[str, Any]) -> None:
    """Write a human-readable companion to the machine-readable health JSON."""
    lines = [f"status: {report.get('status', 'fail')}"]
    blockers = report.get("blockers", [])
    warnings = report.get("warnings", [])
    lines.append("blockers:")
    lines.extend(f"- {value}" for value in blockers if isinstance(value, str))
    lines.append("warnings:")
    lines.extend(f"- {value}" for value in warnings if isinstance(value, str))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_token_histogram(path: Path, values: Sequence[float]) -> None:
    """Save token-count distribution with an honest missing-data annotation."""
    figure, axis = plt.subplots(figsize=(6, 4))
    if values:
        axis.hist(values, bins=min(20, max(1, len(set(values)))), color="#4477aa", edgecolor="white")
    else:
        axis.text(0.5, 0.5, "No dynamic token data", ha="center", va="center", transform=axis.transAxes)
    axis.set(title="Dynamic token distribution", xlabel="Token count", ylabel="Images")
    _save_figure(figure, path)


def _plot_gate_histogram(path: Path, values: Sequence[float]) -> None:
    """Save empirical gate-probability distribution without fabricated values."""
    figure, axis = plt.subplots(figsize=(6, 4))
    if values:
        axis.hist(values, bins=20, range=(0.0, 1.0), color="#cc6677", edgecolor="white")
    else:
        axis.text(0.5, 0.5, "No gate-probability data", ha="center", va="center", transform=axis.transAxes)
    axis.set(title="Dynamic gate probabilities", xlabel="Probability", ylabel="Images")
    _save_figure(figure, path)


def _plot_coarse_full_gap(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Save endpoint PSNR comparison from supplied summary rows only."""
    values = {str(row.get("name")): row.get("psnr") for row in rows}
    labels = [label for label in ("coarse", "full") if isinstance(values.get(label), (int, float)) and math.isfinite(float(values[label]))]
    figure, axis = plt.subplots(figsize=(6, 4))
    if labels:
        axis.bar(labels, [float(values[label]) for label in labels], color=["#999999", "#44aa99"])
    else:
        axis.text(0.5, 0.5, "No endpoint PSNR data", ha="center", va="center", transform=axis.transAxes)
    axis.set(title="Coarse versus full endpoint quality", xlabel="Endpoint", ylabel="PSNR (dB)")
    _save_figure(figure, path)


def _plot_training_health(path: Path, series: Mapping[str, Sequence[float]]) -> None:
    """Save available loss curves without filling absent series with zeros."""
    figure, axis = plt.subplots(figsize=(6, 4))
    drew = False
    for name, values in series.items():
        finite = [float(value) for value in values if isinstance(value, (int, float)) and math.isfinite(float(value))]
        if finite:
            axis.plot(range(len(finite)), finite, label=name)
            drew = True
    if drew:
        axis.legend()
    else:
        axis.text(0.5, 0.5, "No finite training-loss data", ha="center", va="center", transform=axis.transAxes)
    axis.set(title="Training health", xlabel="Epoch record", ylabel="Loss")
    _save_figure(figure, path)


def _save_figure(figure: plt.Figure, path: Path) -> None:
    """Write compact report figures at the required minimum resolution."""
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _mean_or_nan(values: Sequence[float]) -> float:
    """Return a finite mean when values exist, otherwise an explicit NaN marker."""
    return float(np.mean(values)) if values else math.nan


def _csv_value(value: object) -> object:
    """Keep CSV output readable while avoiding literal NaN claims."""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def _jsonable(value: object) -> object:
    """Replace non-finite values with null so health JSON remains standards-compliant."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_jsonable(item) for item in value]
    return value


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the read-only pilot inspection command line."""
    parser = argparse.ArgumentParser(description="Inspect a completed CA-CFRVQ pilot without training")
    parser.add_argument("--root", required=True, help="Pilot output root, normally $OUTPUT_ROOT/pilot")
    parser.add_argument("--device", default="cpu", help="Device for exact codec recomputation (default: cpu)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run inspection and return nonzero when its fixed health policy fails."""
    args = _parse_args(argv)
    report = inspect_pilot(args.root, device=args.device)
    print(json.dumps({"status": report["status"], "health": "pilot_health.json"}, sort_keys=True))
    return 0 if report["status"] in {"pass", "warning"} else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
