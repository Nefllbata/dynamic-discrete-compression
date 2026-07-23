"""Read-only localization of adaptive inference batch-size differences.

This is an audit program, not a trainer: it restores one checkpoint, takes
state snapshots, and refuses to continue if any parameter or buffer changes.
The four modes mirror the deployment investigation from ordinary FP32 batching
to the canonical one-image profile.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch.nn import functional as functional

from compression.format import load_packet
from compression.provenance import packet_semantic_hash
from datasets.image_folder import build_dataloaders
from inference.canonical import canonical_encode_batch, canonical_stage_tensors
from inference.profile import canonical_inference_context
from models.adaptive_cfrvq import AdaptiveCFRVQ
from train import build_model
from utils.checkpoint import load_checkpoint, validate_checkpoint_compatibility
from utils.config import load_config


_FLOAT_STAGES = ("z_f", "z_c", "base", "residual", "fine_quantized", "gate_logits", "gate_scores")
_DISCRETE_STAGES = ("coarse_indices", "fine_indices")
_MODES = ("current_fast_fp32", "no_tf32", "deterministic_backend", "canonical_microbatch1")


@dataclass(frozen=True)
class _SampleStages:
    sample_id: str
    stages: Mapping[str, torch.Tensor]
    packet_hash: str
    token_count: int


def run_determinism_ablation(
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
    *,
    split: str,
    output_dir: str | Path,
    device: str | torch.device = "cpu",
    threshold: float,
    batch_sizes: Sequence[int] = (1, 8, 32),
    modes: Sequence[str] = _MODES,
) -> dict[str, Any]:
    """Compare all required numerical modes without changing model state."""
    if split not in {"val", "test"}:
        raise ValueError("split must be val or test")
    destination = _prepare_output(output_dir)
    runtime_device = torch.device(device)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    saved_config = checkpoint.get("config")
    if not isinstance(saved_config, Mapping):
        raise ValueError("checkpoint config must be a mapping")
    validate_checkpoint_compatibility(saved_config, config)
    model = build_model(config).to(runtime_device)
    if not isinstance(model, AdaptiveCFRVQ):
        raise ValueError("determinism audit requires model.name=adaptive_cfrvq")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    before = _state_snapshot(model)

    timings: dict[str, dict[int, float]] = {}
    summary: dict[str, Any] = {"split": split, "threshold": threshold, "modes": {}, "timing_seconds": timings}
    per_image: list[dict[str, Any]] = []
    if not modes or any(mode not in _MODES for mode in modes):
        raise ValueError(f"modes must be a nonempty subset of {', '.join(_MODES)}")
    for mode in modes:
        timings[mode] = {}
        summary["modes"][mode] = {}
        for batch_size in batch_sizes:
            comparison, rows, elapsed = _stream_compare_mode(
                model, config, split=split, mode=mode, batch_size=int(batch_size),
                threshold=threshold, device=runtime_device,
            )
            timings[mode][int(batch_size)] = elapsed
            summary["modes"][mode][str(batch_size)] = comparison
            per_image.extend(rows)
    if _state_snapshot(model) != before:
        raise RuntimeError("determinism audit changed model parameters or buffers")
    _write_json(destination / "determinism_ablation.json", summary)
    _write_csv(destination / "determinism_per_image.csv", per_image)
    (destination / "determinism_summary.md").write_text(_summary_markdown(summary), encoding="utf-8")
    return summary


def combine_determinism_ablations(
    input_dirs: Sequence[str | Path],
    *,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Merge independently completed audit modes without recomputing tensors."""
    if not input_dirs:
        raise ValueError("input_dirs must be nonempty")
    destination = _prepare_output(output_dir)
    merged: dict[str, Any] = {"modes": {}, "timing_seconds": {}}
    rows: list[dict[str, str]] = []
    for directory in input_dirs:
        source = Path(directory).resolve()
        payload = _load_json(source / "determinism_ablation.json")
        modes = payload.get("modes")
        timings = payload.get("timing_seconds")
        if not isinstance(modes, Mapping) or not isinstance(timings, Mapping):
            raise ValueError(f"invalid determinism input '{source}'")
        overlap = set(merged["modes"]).intersection(modes)
        if overlap:
            raise ValueError(f"duplicate determinism mode(s): {', '.join(sorted(overlap))}")
        merged["modes"].update(modes)
        merged["timing_seconds"].update(timings)
        with (source / "determinism_per_image.csv").open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
        merged["split"] = payload.get("split")
        merged["threshold"] = payload.get("threshold")
    _write_json(destination / "determinism_ablation.json", merged)
    _write_csv(destination / "determinism_per_image.csv", rows)
    (destination / "determinism_summary.md").write_text(_summary_markdown(merged), encoding="utf-8")
    return merged


def _stream_compare_mode(
    model: AdaptiveCFRVQ,
    config: Mapping[str, Any],
    *,
    split: str,
    mode: str,
    batch_size: int,
    threshold: float,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    """Compare one outer batch size against a just-in-time B=1 reference.

    The audit previously retained every latent for 400 images before comparing
    them.  This intentionally recomputes a small B=1 reference for each
    candidate image, trading audit time for bounded memory and preserving the
    exact numerical paths being compared.
    """
    loader = build_dataloaders(_copy_config_with_batch_size(config, batch_size))[split]
    aggregate = _ComparisonAccumulator()
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with _mode_context(model, device, mode):
        for batch in loader:
            images, sample_ids = _batch_images_ids(batch, device)
            candidates = _stage_entries_for_mode(model, images, sample_ids, threshold, mode)
            for index, candidate in enumerate(candidates):
                if batch_size == 1 or mode == "canonical_microbatch1":
                    # A B=1 outer batch is already its own reference.  The
                    # canonical helper is B=1 internally for every outer
                    # batch, so recomputing it would only waste audit time.
                    reference = candidate
                else:
                    reference = _stage_entries_for_mode(
                        model,
                        images[index : index + 1].contiguous(),
                        [sample_ids[index]],
                        threshold,
                        mode,
                    )[0]
                aggregate.update(reference, candidate)
                rows.append(
                    {
                        "mode": mode,
                        "batch_size": batch_size,
                        "id": candidate.sample_id,
                        "packet_semantic_hash_match": reference.packet_hash == candidate.packet_hash,
                        "token_difference": candidate.token_count - reference.token_count,
                        "hard_mask_exact": bool(torch.equal(reference.stages["hard_mask"], candidate.stages["hard_mask"])),
                    }
                )
                if reference is not candidate:
                    del reference
            del candidates
    return aggregate.finalize(), rows, time.perf_counter() - started


@dataclass
class _ComparisonAccumulator:
    """Constant-memory summaries for one reference/candidate stage stream."""

    float_max: dict[str, float] = None  # type: ignore[assignment]
    float_sum: dict[str, float] = None  # type: ignore[assignment]
    float_count: dict[str, int] = None  # type: ignore[assignment]
    float_equal: dict[str, int] = None  # type: ignore[assignment]
    discrete_equal_samples: dict[str, int] = None  # type: ignore[assignment]
    discrete_flips: dict[str, int] = None  # type: ignore[assignment]
    discrete_count: dict[str, int] = None  # type: ignore[assignment]
    sample_count: int = 0
    packet_matches: int = 0
    max_token_delta: int = 0
    packet_pairs: list[tuple[str, str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.float_max = {stage: 0.0 for stage in _FLOAT_STAGES}
        self.float_sum = {stage: 0.0 for stage in _FLOAT_STAGES}
        self.float_count = {stage: 0 for stage in _FLOAT_STAGES}
        self.float_equal = {stage: 0 for stage in _FLOAT_STAGES}
        stages = (*_DISCRETE_STAGES, "hard_mask")
        self.discrete_equal_samples = {stage: 0 for stage in stages}
        self.discrete_flips = {stage: 0 for stage in stages}
        self.discrete_count = {stage: 0 for stage in stages}
        self.packet_pairs = []

    def update(self, reference: _SampleStages, candidate: _SampleStages) -> None:
        if reference.sample_id != candidate.sample_id:
            raise ValueError("streamed determinism records lost sample ID alignment")
        self.sample_count += 1
        self.packet_matches += int(reference.packet_hash == candidate.packet_hash)
        self.max_token_delta = max(self.max_token_delta, abs(candidate.token_count - reference.token_count))
        self.packet_pairs.append((candidate.sample_id, candidate.packet_hash))
        for stage in _FLOAT_STAGES:
            delta = (reference.stages[stage] - candidate.stages[stage]).abs()
            self.float_max[stage] = max(self.float_max[stage], float(delta.max().item()))
            self.float_sum[stage] += float(delta.sum().item())
            self.float_count[stage] += int(delta.numel())
            self.float_equal[stage] += int(torch.eq(reference.stages[stage], candidate.stages[stage]).sum().item())
        for stage in (*_DISCRETE_STAGES, "hard_mask"):
            equal = torch.eq(reference.stages[stage], candidate.stages[stage])
            self.discrete_equal_samples[stage] += int(bool(equal.all()))
            self.discrete_flips[stage] += int((~equal).sum().item())
            self.discrete_count[stage] += int(equal.numel())

    def finalize(self) -> dict[str, Any]:
        if self.sample_count == 0:
            raise ValueError("determinism stream was empty")
        return {
            "float_stages": {
                stage: {
                    "max_abs_difference": self.float_max[stage],
                    "mean_abs_difference": self.float_sum[stage] / self.float_count[stage],
                    "exact_equal_fraction": self.float_equal[stage] / self.float_count[stage],
                }
                for stage in _FLOAT_STAGES
            },
            "discrete_stages": {
                stage: {
                    "exact_sample_match_rate": self.discrete_equal_samples[stage] / self.sample_count,
                    "element_flip_fraction": self.discrete_flips[stage] / self.discrete_count[stage],
                }
                for stage in (*_DISCRETE_STAGES, "hard_mask")
            },
            "packet_semantic_hash_match_rate": self.packet_matches / self.sample_count,
            "max_per_image_token_difference": self.max_token_delta,
            "token_set_manifest_hash": _hash_packet_hash_pairs(self.packet_pairs),
        }


def _stage_entries_for_mode(
    model: AdaptiveCFRVQ,
    images: torch.Tensor,
    sample_ids: Sequence[str],
    threshold: float,
    mode: str,
) -> list[_SampleStages]:
    if mode == "canonical_microbatch1":
        packets = canonical_encode_batch(model, images, threshold, sample_ids)
        entries: list[_SampleStages] = []
        for index, packet in enumerate(packets):
            stages = canonical_stage_tensors(model, images[index : index + 1])
            # ``canonical_stage_tensors`` intentionally exposes raw scores;
            # the audit alone applies its immutable calibrated comparison.
            stages["hard_mask"] = stages["gate_scores"] >= threshold
            entries.append(
                _SampleStages(
                    sample_id=sample_ids[index],
                    stages=stages,
                    packet_hash=packet_semantic_hash(packet),
                    token_count=64 + int(packet.fine_indices.size),
                )
            )
        return entries
    return _batch_stages(model, images, sample_ids, threshold)


class _mode_context:
    """Select one audit backend while retaining a single structured exit path."""
    def __init__(self, model: AdaptiveCFRVQ, device: torch.device, mode: str) -> None:
        self.model, self.device, self.mode = model, device, mode
        self.inner: Any = None

    def __enter__(self) -> None:
        if self.mode in {"deterministic_backend", "canonical_microbatch1"}:
            self.inner = canonical_inference_context(self.model, next(self.model.parameters()).device)
        else:
            self.inner = _ordinary_backend_context(self.mode)
        self.inner.__enter__()

    def __exit__(self, *args: object) -> None:
        assert self.inner is not None
        self.inner.__exit__(*args)


def compare_fresh_canonical_runs(
    run_a: str | Path,
    run_b: str | Path,
    *,
    output_path: str | Path,
) -> dict[str, Any]:
    """Compare two independently launched canonical calibration/encoding runs."""
    first, second = Path(run_a).resolve(), Path(run_b).resolve()
    calibration_a = _load_json(first / "val" / "threshold_calibration.json")
    calibration_b = _load_json(second / "val" / "threshold_calibration.json")
    keys = ("threshold_hex", "input_score_set_hash", "model_hash", "checkpoint_sha256")
    calibration_equal = {key: calibration_a.get(key) == calibration_b.get(key) for key in keys}
    rows_a, rows_b = _load_per_image(first / "test" / "per_image.csv"), _load_per_image(second / "test" / "per_image.csv")
    if set(rows_a) != set(rows_b):
        raise ValueError("fresh canonical runs have different test sample IDs")
    per_image_equal = {
        sample_id: {
            "token_count": rows_a[sample_id]["token_count"] == rows_b[sample_id]["token_count"],
            "core_bits": rows_a[sample_id]["core_bits"] == rows_b[sample_id]["core_bits"],
            "packet_semantic_hash": packet_semantic_hash(load_packet(first / "test" / "tokens" / f"{sample_id}.npz"))
            == packet_semantic_hash(load_packet(second / "test" / "tokens" / f"{sample_id}.npz")),
        }
        for sample_id in sorted(rows_a)
    }
    metrics_a, metrics_b = _load_json(first / "test" / "metrics.json"), _load_json(second / "test" / "metrics.json")
    metric_keys = ("mse_mean", "psnr_mean", "ssim_mean", "token_mean", "core_bits_mean", "direct_packet_max_abs_error")
    metrics_equal = {key: metrics_a.get(key) == metrics_b.get(key) for key in metric_keys}
    result = {
        "threshold_fields_equal": calibration_equal,
        "per_image_match_count": len(per_image_equal),
        "per_image_all_equal": all(all(values.values()) for values in per_image_equal.values()),
        "metrics_equal": metrics_equal,
        "fresh_process_pass": all(calibration_equal.values()) and all(metrics_equal.values()) and all(all(values.values()) for values in per_image_equal.values()),
    }
    destination = Path(output_path).resolve()
    if destination.exists():
        raise FileExistsError(f"fresh-process comparison already exists: '{destination}'")
    _write_json(destination, result)
    return result


def _collect_mode(
    model: AdaptiveCFRVQ,
    config: Mapping[str, Any],
    *,
    split: str,
    batch_size: int,
    mode: str,
    threshold: float,
    device: torch.device,
) -> tuple[list[_SampleStages], float]:
    active = _copy_config_with_batch_size(config, batch_size)
    loader = build_dataloaders(active)[split]
    started = time.perf_counter()
    entries: list[_SampleStages] = []
    if mode == "canonical_microbatch1":
        for batch in loader:
            images, ids = _batch_images_ids(batch, device)
            packets = canonical_encode_batch(model, images, threshold, ids)
            for index, packet in enumerate(packets):
                stages = canonical_stage_tensors(model, images[index : index + 1])
                entries.append(
                    _SampleStages(
                        sample_id=ids[index],
                        stages=stages,
                        packet_hash=packet_semantic_hash(packet),
                        token_count=64 + int(packet.fine_indices.size),
                    )
                )
    elif mode == "deterministic_backend":
        with canonical_inference_context(model, device):
            for batch in loader:
                images, ids = _batch_images_ids(batch, device)
                entries.extend(_batch_stages(model, images, ids, threshold))
    else:
        with _ordinary_backend_context(mode):
            with torch.inference_mode():
                for batch in loader:
                    images, ids = _batch_images_ids(batch, device)
                    entries.extend(_batch_stages(model, images, ids, threshold))
    elapsed = time.perf_counter() - started
    if len({entry.sample_id for entry in entries}) != len(entries):
        raise ValueError("determinism input split has duplicate sample IDs")
    return entries, elapsed


def _batch_stages(
    model: AdaptiveCFRVQ,
    images: torch.Tensor,
    sample_ids: Sequence[str],
    threshold: float,
) -> list[_SampleStages]:
    """Capture the raw model stages for one ordinary outer batch."""
    z_f = model.encoder(images)
    z_c = model.coarse_head(z_f)
    coarse = model.coarse_quantizer(z_c)
    base = model.coarse_upsampler(coarse.quantized)
    residual = z_f - base.detach()
    features = torch.cat((functional.avg_pool2d(z_f, 2, 2), functional.avg_pool2d(residual.abs(), 2, 2)), dim=1)
    logits, probabilities = model.gate(features)
    hard = probabilities >= threshold
    fine = model.fine_quantizer(residual, mask=None)
    packets = model.encode_to_tokens(images, threshold=threshold)
    output: list[_SampleStages] = []
    for index, packet in enumerate(packets):
        output.append(
            _SampleStages(
                sample_id=sample_ids[index],
                stages={
                    "z_f": z_f[index : index + 1].detach().cpu(),
                    "z_c": z_c[index : index + 1].detach().cpu(),
                    "coarse_indices": coarse.indices[index : index +1].detach().cpu(),
                    "base": base[index : index + 1].detach().cpu(),
                    "residual": residual[index : index + 1].detach().cpu(),
                    "fine_indices": fine.indices[index : index + 1].detach().cpu(),
                    "fine_quantized": fine.quantized[index : index + 1].detach().cpu(),
                    "gate_logits": logits[index : index + 1].detach().cpu(),
                    "gate_scores": probabilities[index : index + 1].detach().cpu(),
                    "hard_mask": hard[index : index + 1].detach().cpu(),
                },
                packet_hash=packet_semantic_hash(packet),
                token_count=64 + int(packet.fine_indices.size),
            )
        )
    return output


def _compare_stages(
    reference: Mapping[str, _SampleStages],
    candidate: Mapping[str, _SampleStages],
    *,
    mode: str,
    batch_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if set(reference) != set(candidate):
        raise ValueError("determinism comparison sample IDs differ")
    rows: list[dict[str, Any]] = []
    float_summary: dict[str, Any] = {}
    discrete_summary: dict[str, Any] = {}
    for stage in _FLOAT_STAGES:
        diffs = []
        equals = []
        for sample_id in sorted(reference):
            left, right = reference[sample_id].stages[stage], candidate[sample_id].stages[stage]
            delta = (left - right).abs()
            diffs.append(delta)
            equals.append(torch.eq(left, right))
        all_diffs = torch.cat([value.reshape(-1) for value in diffs])
        all_equals = torch.cat([value.reshape(-1) for value in equals])
        float_summary[stage] = {
            "max_abs_difference": float(all_diffs.max().item()),
            "mean_abs_difference": float(all_diffs.mean().item()),
            "exact_equal_fraction": float(all_equals.float().mean().item()),
        }
    for stage in (*_DISCRETE_STAGES, "hard_mask"):
        same_samples, flips = [], []
        for sample_id in sorted(reference):
            left, right = reference[sample_id].stages[stage], candidate[sample_id].stages[stage]
            same_samples.append(bool(torch.equal(left, right)))
            flips.append(float((left != right).float().mean().item()))
        discrete_summary[stage] = {
            "exact_sample_match_rate": sum(same_samples) / len(same_samples),
            "element_flip_fraction": sum(flips) / len(flips),
        }
    packet_match = [reference[key].packet_hash == candidate[key].packet_hash for key in sorted(reference)]
    token_deltas = [candidate[key].token_count - reference[key].token_count for key in sorted(reference)]
    for sample_id in sorted(reference):
        rows.append({
            "mode": mode,
            "batch_size": batch_size,
            "id": sample_id,
            "packet_semantic_hash_match": reference[sample_id].packet_hash == candidate[sample_id].packet_hash,
            "token_difference": candidate[sample_id].token_count - reference[sample_id].token_count,
            "hard_mask_exact": bool(torch.equal(reference[sample_id].stages["hard_mask"], candidate[sample_id].stages["hard_mask"])),
        })
    return {
        "float_stages": float_summary,
        "discrete_stages": discrete_summary,
        "packet_semantic_hash_match_rate": sum(packet_match) / len(packet_match),
        "max_per_image_token_difference": max(abs(value) for value in token_deltas),
        "token_set_manifest_hash": _packet_hash_set_hash(candidate),
    }, rows


def _by_id(entries: Sequence[_SampleStages]) -> dict[str, _SampleStages]:
    return {entry.sample_id: entry for entry in entries}


def _packet_hash_set_hash(entries: Mapping[str, _SampleStages]) -> str:
    """Hash stable ID/semantic-hash pairs where packets themselves are not retained."""
    digest = hashlib.sha256()
    for sample_id in sorted(entries):
        digest.update(sample_id.encode("utf-8"))
        digest.update(entries[sample_id].packet_hash.encode("ascii"))
    return digest.hexdigest()


def _hash_packet_hash_pairs(entries: Sequence[tuple[str, str]]) -> str:
    """Hash one stream's ID/semantic-hash pairs without retaining packets."""
    digest = hashlib.sha256()
    for sample_id, packet_hash in sorted(entries):
        digest.update(sample_id.encode("utf-8"))
        digest.update(packet_hash.encode("ascii"))
    return digest.hexdigest()


def _batch_images_ids(batch: object, device: torch.device) -> tuple[torch.Tensor, list[str]]:
    if not isinstance(batch, Mapping):
        raise ValueError("loader batch must be a mapping")
    images, ids = batch.get("image"), batch.get("id")
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise ValueError("loader batch image must be NCHW")
    if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)) or len(ids) != images.shape[0]:
        raise ValueError("loader batch id must align with images")
    if any(not isinstance(value, str) or not value for value in ids):
        raise ValueError("loader IDs must be non-empty strings")
    return images.to(device=device, dtype=torch.float32), list(ids)


class _ordinary_backend_context:
    """Temporarily disable TF32 only for the requested noncanonical ablation."""
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.previous: tuple[bool, bool] | None = None

    def __enter__(self) -> None:
        if self.mode == "no_tf32":
            self.previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        elif self.mode != "current_fast_fp32":
            raise ValueError(f"unsupported ordinary audit mode '{self.mode}'")

    def __exit__(self, *_args: object) -> None:
        if self.previous is not None:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.previous


def _copy_config_with_batch_size(config: Mapping[str, Any], batch_size: int) -> dict[str, Any]:
    copied = json.loads(json.dumps(config))
    copied["data"]["batch_size"] = batch_size
    copied["data"]["num_workers"] = 0
    return copied


def _state_snapshot(model: torch.nn.Module) -> dict[str, bytes]:
    return {name: value.detach().cpu().contiguous().numpy().tobytes() for name, value in model.state_dict().items()}


def _prepare_output(path: str | Path) -> Path:
    destination = Path(path).resolve()
    if destination.exists():
        raise FileExistsError(f"determinism output exists; refusing to overwrite '{destination}'")
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = ("mode", "batch_size", "id", "packet_semantic_hash_match", "token_difference", "hard_mask_exact")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read audit JSON '{path}': {error}") from error
    if not isinstance(payload, Mapping):
        raise ValueError(f"audit JSON must be an object: '{path}'")
    return payload


def _load_per_image(path: Path) -> dict[str, Mapping[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output = {row.get("id", ""): row for row in rows}
    if not rows or "" in output or len(output) != len(rows):
        raise ValueError(f"invalid per-image CSV '{path}'")
    return output


def _summary_markdown(summary: Mapping[str, Any]) -> str:
    lines = ["# Inference determinism ablation", "", f"Split: `{summary['split']}`", ""]
    for mode, by_batch in summary["modes"].items():
        lines.append(f"## {mode}")
        for batch_size, result in by_batch.items():
            lines.append(f"- batch {batch_size}: packet semantic match {result['packet_semantic_hash_match_rate']:.4f}; max token delta {result['max_per_image_token_difference']}")
        lines.append("")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only canonical inference determinism ablation")
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--compare-runs", nargs=2, metavar=("RUN_A", "RUN_B"))
    parser.add_argument("--combine-dirs", nargs="+", metavar="AUDIT_DIR")
    parser.add_argument("--modes", nargs="+", choices=_MODES, default=list(_MODES))
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.compare_runs is not None:
        compare_fresh_canonical_runs(args.compare_runs[0], args.compare_runs[1], output_path=args.output_dir)
        return 0
    if args.combine_dirs is not None:
        combine_determinism_ablations(args.combine_dirs, output_dir=args.output_dir)
        return 0
    if not args.config or not args.checkpoint or args.threshold is None:
        raise ValueError("ablation requires --config, --checkpoint, and --threshold")
    config = load_config(args.config, overrides=args.overrides)
    run_determinism_ablation(config, args.checkpoint, split=args.split, output_dir=args.output_dir, device=args.device, threshold=args.threshold, modes=args.modes)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
