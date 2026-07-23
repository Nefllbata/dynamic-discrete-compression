"""Validation-only selection audit for controlled fine-codebook full pilots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from audit_codebook_lifecycle import collect_fine_codebook_usage
from datasets.image_folder import build_dataloaders
from train import build_model
from utils.checkpoint import load_checkpoint
from utils.config import load_config


_VARIANTS = ("random_baseline", "kmeans_only", "kmeans_recycle")


def _source_revision() -> str | None:
    """Return the source commit that produced this validation-only audit."""
    try:
        value = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return value or None


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read JSON '{path}': {error}") from error
    if not isinstance(value, Mapping):
        raise ValueError(f"JSON '{path}' must be an object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_variant_usage(
    *,
    run_dir: Path,
    config_path: Path,
    manifest_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    config = load_config(str(config_path), overrides=[f"data.manifest_dir={manifest_dir}"])
    checkpoint_path = run_dir / "checkpoints" / "last.pt"
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    loaders = build_dataloaders(config)
    return collect_fine_codebook_usage(
        model,
        [loaders["val"]],
        device=device,
        gate_mode="full",
        assignment_scope="all_candidates",
    )


def _metrics(run_dir: Path) -> Mapping[str, Any]:
    path = run_dir / "evaluations" / "val_full" / "metrics.json"
    return _read_json(path)


def _contains_nonfinite(path: Path) -> bool:
    for file_path in (path / "logs" / "train.jsonl", path / "logs" / "epochs.jsonl"):
        if not file_path.is_file():
            return True
        text = file_path.read_text(encoding="utf-8").lower()
        if '"nan"' in text or '"inf"' in text or "nan" in text or "inf" in text:
            return True
    return False


def _recycling_stats(run_dir: Path) -> tuple[int, int]:
    path = run_dir / "logs" / "codebook_recycling.jsonl"
    if not path.is_file():
        return 0, 0
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    code_ids = {int(code) for event in events for code in event.get("revived_code_ids", [])}
    return len(events), len(code_ids)


def _float(mapping: Mapping[str, Any], key: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"missing finite metric '{key}'")
    return float(value)


def _eligibility(row: Mapping[str, Any], random_row: Mapping[str, Any], coarse: Mapping[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if bool(row["training_nonfinite"]):
        reasons.append("training_nan_or_inf")
    if float(row["psnr"]) <= float(coarse["psnr"]):
        reasons.append("full_psnr_not_above_coarse")
    if float(row["psnr"]) < float(random_row["psnr"]) - 0.05:
        reasons.append("psnr_more_than_0.05db_below_random")
    if float(row["ssim"]) < float(random_row["ssim"]) - 0.005:
        reasons.append("ssim_more_than_0.005_below_random")
    if float(row["quantization_error"]) > float(random_row["quantization_error"]) * 1.05:
        reasons.append("quantization_error_more_than_5pct_above_random")
    return not reasons, reasons


def _material_usage(row: Mapping[str, Any], random_row: Mapping[str, Any]) -> bool:
    return (
        int(row["active_code_count"]) >= 64
        and int(row["active_code_count"]) >= 2 * int(random_row["active_code_count"])
        and float(row["aggregate_perplexity"]) >= 1.5 * float(random_row["aggregate_perplexity"])
        and float(row["zero_count_dead_fraction"]) <= 0.875
    )


def _plot(rows: list[Mapping[str, Any]], destination: Path) -> None:
    labels = [str(row["variant"]) for row in rows]
    def bars(key: str, filename: str, title: str) -> None:
        figure, axis = plt.subplots(figsize=(7, 4), dpi=150)
        axis.bar(labels, [float(row[key]) for row in rows])
        axis.set_title(title)
        axis.set_ylabel(key.replace("_", " "))
        figure.tight_layout()
        figure.savefig(destination / filename)
        plt.close(figure)
    bars("active_code_count", "code_usage_histograms.png", "Validation aggregate active fine codes")
    bars("aggregate_perplexity", "perplexity_curves.png", "Validation aggregate fine perplexity")
    bars("quantization_error", "quantization_error_curves.png", "Validation fine quantization error")
    bars("recycling_event_count", "recycling_events.png", "Full-phase recycling events")
    bars("psnr", "training_curves.png", "Validation full PSNR")


def audit_codebook_variants(root: str | Path, *, device: str | torch.device = "cpu") -> Path:
    """Aggregate validation usage and choose one eligible codebook strategy only."""
    base = Path(root).expanduser().resolve()
    device_value = torch.device(device)
    metadata = _read_json(base / "pilot_metadata.json")
    manifest_dir = Path(str(metadata["manifest_dir"])).expanduser().resolve()
    common_metrics = _metrics(base / "common_coarse")
    coarse = {"psnr": _float(common_metrics, "psnr_mean"), "mse": _float(common_metrics, "mse_mean")}
    config_map = {
        "random_baseline": Path(__file__).resolve().parent / "configs/pilot_codebook/full_random.yaml",
        "kmeans_only": Path(__file__).resolve().parent / "configs/pilot_codebook/full_kmeans.yaml",
        "kmeans_recycle": Path(__file__).resolve().parent / "configs/pilot_codebook/full_kmeans_recycle.yaml",
    }
    rows: list[dict[str, Any]] = []
    for variant in _VARIANTS:
        run_dir = base / variant
        metrics = _metrics(run_dir)
        usage = _load_variant_usage(
            run_dir=run_dir,
            config_path=config_map[variant],
            manifest_dir=manifest_dir,
            device=device_value,
        )
        recycling_events, unique_recycled = _recycling_stats(run_dir)
        rows.append(
            {
                "variant": variant,
                "mse": _float(metrics, "mse_mean"),
                "psnr": _float(metrics, "psnr_mean"),
                "ssim": _float(metrics, "ssim_mean"),
                "active_code_count": int(usage["active_code_count"]),
                "ema_active_code_count": int(usage["ema_active_code_count"]),
                "zero_count_dead_fraction": float(usage["zero_count_dead_fraction"]),
                "ema_cluster_size_dead_fraction": float(usage["ema_cluster_size_dead_fraction"]),
                "aggregate_perplexity": float(usage["aggregate_perplexity"]),
                "top1_mass": float(usage["top1_mass"]),
                "top5_mass": float(usage["top5_mass"]),
                "top10_mass": float(usage["top10_mass"]),
                "top20_mass": float(usage["top20_mass"]),
                "usage_gini": float(usage["usage_gini"]),
                "quantization_error": float(usage["nearest_code_quantization_error_distribution"]["mean"]),
                "residual_norm": float(usage["residual_norm_distribution"]["mean"]),
                "full_minus_coarse_psnr": _float(metrics, "psnr_mean") - coarse["psnr"],
                "full_minus_coarse_mse": _float(metrics, "mse_mean") - coarse["mse"],
                "training_nonfinite": _contains_nonfinite(run_dir),
                "recycling_event_count": recycling_events,
                "recycled_unique_code_count": unique_recycled,
                "checkpoint_sha256": _sha256(run_dir / "checkpoints" / "last.pt"),
            }
        )
    random_row = next(row for row in rows if row["variant"] == "random_baseline")
    for row in rows:
        eligible, reasons = _eligibility(row, random_row, coarse)
        row["quality_eligible"] = eligible
        row["quality_rejection_reasons"] = reasons
        row["material_usage_improvement"] = _material_usage(row, random_row)
    candidates = [row for row in rows if row["variant"] != "random_baseline" and row["quality_eligible"] and row["material_usage_improvement"]]
    if not candidates:
        selected, status = None, "repair_failed"
    else:
        kmeans = next((row for row in candidates if row["variant"] == "kmeans_only"), None)
        recycle = next((row for row in candidates if row["variant"] == "kmeans_recycle"), None)
        if kmeans is None:
            selected = recycle
        elif recycle is None:
            selected = kmeans
        else:
            recycle_better = (
                float(recycle["aggregate_perplexity"]) >= float(kmeans["aggregate_perplexity"]) * 1.10
                or int(recycle["active_code_count"]) >= math.ceil(int(kmeans["active_code_count"]) * 1.10)
                or float(recycle["quantization_error"]) <= float(kmeans["quantization_error"]) * 0.97
            )
            selected = recycle if recycle_better else kmeans
        status = "pass"
    destination = base
    with (destination / "validation_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparison = {"common_coarse": coarse, "variants": rows}
    (destination / "validation_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    _plot(rows, destination)
    selected_name = None if selected is None else str(selected["variant"])
    selection = {
        "selected_variant": selected_name,
        "selection_status": status,
        "quality_eligibility": {str(row["variant"]): row["quality_eligible"] for row in rows},
        "material_usage_improvement": {str(row["variant"]): row["material_usage_improvement"] for row in rows},
        "rejection_reasons": {str(row["variant"]): row["quality_rejection_reasons"] for row in rows},
        "val_metrics": rows,
        "code_usage_metrics": rows,
        "selected_checkpoint_sha256": None if selected is None else selected["checkpoint_sha256"],
        "common_coarse_checkpoint_sha256": _sha256(base / "common_coarse" / "checkpoints" / "coarse_end.pt"),
        "initial_centers_sha256": None if selected is None else _read_json(base / selected_name / "logs" / "codebook_initialization.json").get("initial_centers_sha256"),
        "manifest_hash": hashlib.sha256((manifest_dir / "val.jsonl").read_bytes()).hexdigest(),
        "git_commit": _source_revision(),
    }
    (destination / "codebook_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    repaired_but_quality_rejected = any(
        row["variant"] != "random_baseline"
        and row["material_usage_improvement"]
        and not row["quality_eligible"]
        for row in rows
    )
    decision = {
        "recommendation": (
            "proceed_dynamic_codebook_pilot"
            if status == "pass"
            else "keep_original_codebook_and_report_limitation"
            if repaired_but_quality_rejected
            else "investigate_codebook_training_bug"
        ),
        "selection_status": status,
        "selected_variant": selected_name,
        "test_has_not_been_used_for_selection": True,
        "git_commit": _source_revision(),
    }
    (destination / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    return destination / "codebook_selection.json"


def write_selected_test_lifecycle(root: str | Path, *, device: str | torch.device = "cpu") -> Path:
    """Write the selected full-mode test lifecycle only after validation selection."""
    base = Path(root).expanduser().resolve()
    selection = _read_json(base / "codebook_selection.json")
    if selection.get("selection_status") != "pass" or not isinstance(selection.get("selected_variant"), str):
        raise ValueError("selected test lifecycle requires validation selection_status='pass'")
    variant = str(selection["selected_variant"])
    config_path = {
        "random_baseline": Path(__file__).resolve().parent / "configs/pilot_codebook/full_random.yaml",
        "kmeans_only": Path(__file__).resolve().parent / "configs/pilot_codebook/full_kmeans.yaml",
        "kmeans_recycle": Path(__file__).resolve().parent / "configs/pilot_codebook/full_kmeans_recycle.yaml",
    }[variant]
    metadata = _read_json(base / "pilot_metadata.json")
    manifest_dir = Path(str(metadata["manifest_dir"])).expanduser().resolve()
    config = load_config(str(config_path), overrides=[f"data.manifest_dir={manifest_dir}"])
    checkpoint = load_checkpoint(base / variant / "checkpoints" / "last.pt", map_location="cpu")
    model = build_model(config).to(torch.device(device))
    model.load_state_dict(checkpoint["model"], strict=True)
    loaders = build_dataloaders(config)
    lifecycle = collect_fine_codebook_usage(
        model,
        [loaders["test"]],
        device=torch.device(device),
        gate_mode="full",
        assignment_scope="all_candidates",
    )
    destination = base / "selected_test" / "codebook_lifecycle.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(lifecycle, indent=2) + "\n", encoding="utf-8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--selected-test", action="store_true")
    args = parser.parse_args()
    if args.selected_test:
        write_selected_test_lifecycle(args.root, device=args.device)
    else:
        audit_codebook_variants(args.root, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
