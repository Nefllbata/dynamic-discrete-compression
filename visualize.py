"""Reproducible, read-only report figures for evaluated VQ compression runs."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image

from compression.format import load_packet
from utils.logging import configure_console_logger


@dataclass(frozen=True)
class VisualizationResult:
    """Locations produced by :func:`create_report_figures`."""

    output_dir: Path
    selected_cases_path: Path
    figure_paths: Mapping[str, Path]


def select_cases(
    rows: Sequence[Mapping[str, str]],
    extra_ids: Sequence[str] = (),
    static_rows: Sequence[Mapping[str, str]] | None = None,
) -> dict[str, object]:
    """Choose transparent simple/complex and optional static-comparison cases.

    Complexity quartiles are recomputed using ``(complexity, id)`` ordering,
    so tie handling is independent of CSV row order.  Manual ids are appended
    in ``extra_ids`` and cannot replace default automatic selections.
    """
    validated = _validate_case_rows(rows)
    by_id = {row["id"]: row for row in validated}
    unknown = sorted(set(extra_ids).difference(by_id))
    if unknown:
        raise ValueError(f"--ids contains sample id absent from analysis rows: {unknown[0]}")
    ordered = sorted(validated, key=lambda row: (float(row["complexity"]), row["id"]))
    quartile_size = max(1, math.ceil(len(ordered) / 4))
    groups = {
        "low_complexity": ordered[:quartile_size],
        "high_complexity": ordered[-quartile_size:],
    }
    defaults: list[dict[str, str]] = []
    for group_name, group in groups.items():
        tokens = [int(row["token_count"]) for row in group]
        targets = (
            ("lowest_tokens", min(tokens)),
            ("highest_tokens", max(tokens)),
            ("median_tokens", median(tokens)),
        )
        for rule, target in targets:
            chosen = min(group, key=lambda row: (abs(int(row["token_count"]) - target), row["id"]))
            defaults.append({"id": chosen["id"], "rule": f"{group_name}_{rule}"})
    if static_rows is not None:
        static_by_id = {row.get("id", ""): row for row in static_rows}
        shared = sorted(set(by_id).intersection(static_by_id))
        if shared:
            deltas: list[tuple[float, str]] = []
            for sample_id in shared:
                dynamic_psnr = _float(by_id[sample_id], "psnr")
                static_psnr = _float(static_by_id[sample_id], "psnr")
                deltas.append((dynamic_psnr - static_psnr, sample_id))
            best = max(deltas, key=lambda item: (item[0], item[1]))[1]
            worst = min(deltas, key=lambda item: (item[0], item[1]))[1]
            defaults.extend(
                [
                    {"id": best, "rule": "dynamic_psnr_better_than_static_most"},
                    {"id": worst, "rule": "dynamic_psnr_worse_than_static_most"},
                ]
            )
    deduplicated: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in defaults:
        key = (item["id"], item["rule"])
        if key not in seen:
            deduplicated.append(item)
            seen.add(key)
    return {
        "selection_version": 1,
        "default_cases": deduplicated,
        "extra_ids": sorted(set(extra_ids)),
    }


def create_report_figures(
    results_dir: str | Path,
    output_dir: str | Path,
    *,
    analysis_csv: str | Path | None = None,
    fixed_results_dir: str | Path | None = None,
    static_results_dir: str | Path | None = None,
    coarse_results_dir: str | Path | None = None,
    full_results_dir: str | Path | None = None,
    tokens_dir: str | Path | None = None,
    train_log: str | Path | None = None,
    extra_ids: Sequence[str] = (),
) -> VisualizationResult:
    """Create report and debug figures from persisted evaluation artifacts only.

    Optional companion directories add fixed/static/coarse/full reconstructions.
    A token directory allows genuine 8-by-8 mask overlays and average spatial
    refinement frequency; without it, those panels explicitly state that mask
    data was not saved rather than reconstructing a mask through a gate.
    """
    run_dir = _require_directory(results_dir, "results_dir")
    source_csv = _find_analysis_csv(run_dir, analysis_csv)
    rows = _read_csv(source_csv, required={"id", "path", "complexity", "token_count", "psnr", "ssim"})
    static_rows = _read_optional_rows(static_results_dir)
    selected = select_cases(rows, extra_ids=extra_ids, static_rows=static_rows)
    destination = _prepare_output(output_dir)
    selected_path = destination / "selected_cases.json"
    _write_json(selected_path, selected)
    selected_ids = _selection_ids(selected)
    by_id = {row["id"]: row for row in rows}
    selected_rows = [by_id[sample_id] for sample_id in selected_ids]
    fixed_rows = _read_optional_rows(fixed_results_dir)
    coarse_rows = _read_optional_rows(coarse_results_dir)
    full_rows = _read_optional_rows(full_results_dir)
    masks = _load_masks(tokens_dir)
    figure_paths = _draw_all_figures(
        output_dir=destination,
        dynamic_dir=run_dir,
        dynamic_rows=rows,
        selected_rows=selected_rows,
        fixed_dir=_optional_directory(fixed_results_dir),
        fixed_rows=fixed_rows,
        static_dir=_optional_directory(static_results_dir),
        static_rows=static_rows,
        coarse_dir=_optional_directory(coarse_results_dir),
        coarse_rows=coarse_rows,
        full_dir=_optional_directory(full_results_dir),
        full_rows=full_rows,
        masks=masks,
        log_path=_find_log(run_dir, train_log),
    )
    return VisualizationResult(destination, selected_path, figure_paths)


def _validate_case_rows(rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    if not rows:
        raise ValueError("analysis rows are empty; cannot select report cases")
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        for name in ("id", "complexity", "token_count", "psnr", "ssim"):
            if name not in row or not str(row[name]).strip():
                raise ValueError(f"analysis rows are missing required field '{name}'")
        sample_id = str(row["id"])
        if sample_id in seen:
            raise ValueError(f"analysis rows contain duplicate sample id '{sample_id}'")
        seen.add(sample_id)
        _float(row, "complexity")
        token = _float(row, "token_count")
        if token < 0.0 or not token.is_integer():
            raise ValueError("analysis token_count values must be nonnegative integers")
        _float(row, "psnr")
        _float(row, "ssim")
        result.append(dict(row))
    return result


def _require_directory(value: str | Path, name: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{name} does not exist or is not a directory: '{path}'")
    return path


def _optional_directory(value: str | Path | None) -> Path | None:
    return None if value is None else _require_directory(value, "optional results directory")


def _prepare_output(value: str | Path) -> Path:
    path = Path(value).expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"visualization output directory already exists: '{path}'")
    path.mkdir(parents=True, exist_ok=False)
    return path


def _find_analysis_csv(run_dir: Path, explicit: str | Path | None) -> Path:
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
    else:
        path = run_dir / "analysis" / "per_image_with_complexity.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"analysis CSV does not exist: '{path}'. Run analyze_tokens.py first or supply --analysis-csv."
        )
    return path


def _read_optional_rows(directory: str | Path | None) -> list[dict[str, str]] | None:
    if directory is None:
        return None
    path = _require_directory(directory, "optional results directory") / "per_image.csv"
    return _read_csv(path, required={"id", "path", "psnr", "ssim", "token_count"})


def _read_csv(path: Path, *, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"result CSV does not exist: '{path}'")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        missing = sorted(required.difference(fields))
        if missing:
            raise ValueError(f"result CSV '{path}' is missing required fields: {', '.join(missing)}")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError(f"result CSV is empty: '{path}'")
    return rows


def _selection_ids(selected: Mapping[str, object]) -> list[str]:
    default_items = selected["default_cases"]
    if not isinstance(default_items, list):  # pragma: no cover - internal contract
        raise RuntimeError("invalid selected case contract")
    values = [str(item["id"]) for item in default_items if isinstance(item, Mapping)]
    values.extend(str(sample_id) for sample_id in selected["extra_ids"] if isinstance(selected["extra_ids"], list))
    return list(dict.fromkeys(values))


def _load_masks(tokens_dir: str | Path | None) -> dict[str, np.ndarray]:
    if tokens_dir is None:
        return {}
    directory = _require_directory(tokens_dir, "tokens_dir")
    masks: dict[str, np.ndarray] = {}
    for path in sorted(directory.glob("*.npz")):
        packet = load_packet(path)
        bits = np.unpackbits(packet.fine_mask_packed, bitorder="big")
        if bits.size != 64:
            raise ValueError(f"token mask is not 64 bits: '{path}'")
        masks[path.stem] = bits.reshape(8, 8).astype(np.float32)
    if not masks:
        raise ValueError(f"tokens_dir has no .npz TokenPacket files: '{directory}'")
    return masks


def _find_log(run_dir: Path, explicit: str | Path | None) -> Path | None:
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"training JSONL does not exist: '{path}'")
        return path
    candidate = run_dir / "logs" / "epochs.jsonl"
    return candidate if candidate.is_file() else None


def _draw_all_figures(
    *,
    output_dir: Path,
    dynamic_dir: Path,
    dynamic_rows: Sequence[Mapping[str, str]],
    selected_rows: Sequence[Mapping[str, str]],
    fixed_dir: Path | None,
    fixed_rows: Sequence[Mapping[str, str]] | None,
    static_dir: Path | None,
    static_rows: Sequence[Mapping[str, str]] | None,
    coarse_dir: Path | None,
    coarse_rows: Sequence[Mapping[str, str]] | None,
    full_dir: Path | None,
    full_rows: Sequence[Mapping[str, str]] | None,
    masks: Mapping[str, np.ndarray],
    log_path: Path | None,
) -> dict[str, Path]:
    paths = {
        "simple_complex_cases_report": output_dir / "simple_complex_cases_report.png",
        "simple_complex_cases_debug": output_dir / "simple_complex_cases_debug.png",
        "reconstruction_comparison_report": output_dir / "reconstruction_comparison_report.png",
        "reconstruction_comparison_debug": output_dir / "reconstruction_comparison_debug.png",
        "error_mask_report": output_dir / "error_mask_report.png",
        "error_mask_debug": output_dir / "error_mask_debug.png",
        "coarse_dynamic_full_report": output_dir / "coarse_dynamic_full_report.png",
        "coarse_dynamic_full_debug": output_dir / "coarse_dynamic_full_debug.png",
        "training_curves": output_dir / "training_curves.png",
        "spatial_refinement_frequency": output_dir / "spatial_refinement_frequency.png",
    }
    dynamic_by_id = {row["id"]: row for row in dynamic_rows}
    fixed_by_id = _by_id(fixed_rows)
    static_by_id = _by_id(static_rows)
    coarse_by_id = _by_id(coarse_rows)
    full_by_id = _by_id(full_rows)
    _draw_case_grid(selected_rows, dynamic_dir, dynamic_by_id, paths["simple_complex_cases_report"], debug=False)
    _draw_case_grid(selected_rows, dynamic_dir, dynamic_by_id, paths["simple_complex_cases_debug"], debug=True)
    _draw_comparison_grid(selected_rows, dynamic_dir, dynamic_by_id, fixed_dir, fixed_by_id, paths["reconstruction_comparison_report"], debug=False)
    _draw_comparison_grid(selected_rows, dynamic_dir, dynamic_by_id, fixed_dir, fixed_by_id, paths["reconstruction_comparison_debug"], debug=True)
    _draw_error_mask_grid(selected_rows, dynamic_dir, dynamic_by_id, masks, paths["error_mask_report"], debug=False)
    _draw_error_mask_grid(selected_rows, dynamic_dir, dynamic_by_id, masks, paths["error_mask_debug"], debug=True)
    _draw_rate_grid(selected_rows, dynamic_dir, dynamic_by_id, coarse_dir, coarse_by_id, full_dir, full_by_id, paths["coarse_dynamic_full_report"], debug=False)
    _draw_rate_grid(selected_rows, dynamic_dir, dynamic_by_id, coarse_dir, coarse_by_id, full_dir, full_by_id, paths["coarse_dynamic_full_debug"], debug=True)
    _draw_training_curves(log_path, paths["training_curves"])
    _draw_spatial_frequency(masks, paths["spatial_refinement_frequency"])
    if static_by_id:
        logging.getLogger(__name__).info("static comparison rows were used for deterministic case selection")
    return paths


def _by_id(rows: Sequence[Mapping[str, str]] | None) -> dict[str, Mapping[str, str]]:
    return {} if rows is None else {row["id"]: row for row in rows}


def _draw_case_grid(rows: Sequence[Mapping[str, str]], run_dir: Path, by_id: Mapping[str, Mapping[str, str]], path: Path, *, debug: bool) -> None:
    figure, axes = plt.subplots(max(1, len(rows)), 2, figsize=(7.0, max(2.6, 2.8 * len(rows))), squeeze=False)
    for row_index, row in enumerate(rows):
        original, reconstruction = _load_pair(run_dir, row, by_id)
        _show(axes[row_index, 0], original, _title("Original", row), debug)
        _show(axes[row_index, 1], reconstruction, _title("Dynamic reconstruction", row), debug)
    _save(figure, path)


def _draw_comparison_grid(rows: Sequence[Mapping[str, str]], dynamic_dir: Path, dynamic_by_id: Mapping[str, Mapping[str, str]], fixed_dir: Path | None, fixed_by_id: Mapping[str, Mapping[str, str]], path: Path, *, debug: bool) -> None:
    figure, axes = plt.subplots(max(1, len(rows)), 3, figsize=(10.5, max(2.6, 2.8 * len(rows))), squeeze=False)
    for index, row in enumerate(rows):
        original, dynamic = _load_pair(dynamic_dir, row, dynamic_by_id)
        fixed = _load_reconstruction(fixed_dir, fixed_by_id.get(row["id"]), fixed_by_id)
        _show(axes[index, 0], original, _title("Original", row), debug)
        _show(axes[index, 1], fixed, "Fixed reconstruction", debug)
        _show(axes[index, 2], dynamic, _title("Dynamic reconstruction", row), debug)
    _save(figure, path)


def _draw_error_mask_grid(rows: Sequence[Mapping[str, str]], run_dir: Path, by_id: Mapping[str, Mapping[str, str]], masks: Mapping[str, np.ndarray], path: Path, *, debug: bool) -> None:
    pairs = [_load_pair(run_dir, row, by_id) for row in rows]
    errors = [np.abs(original.astype(np.float32) - reconstruction.astype(np.float32)).mean(axis=2) for original, reconstruction in pairs if reconstruction is not None]
    maximum = max((float(error.max()) for error in errors), default=1.0)
    figure, axes = plt.subplots(max(1, len(rows)), 3, figsize=(10.5, max(2.6, 2.8 * len(rows))), squeeze=False)
    for index, (row, (original, reconstruction)) in enumerate(zip(rows, pairs, strict=True)):
        _show(axes[index, 0], original, _title("Original", row), debug)
        if reconstruction is None:
            _unavailable(axes[index, 1], "Absolute error unavailable", debug)
        else:
            error = np.abs(original.astype(np.float32) - reconstruction.astype(np.float32)).mean(axis=2)
            image = axes[index, 1].imshow(error, cmap="magma", vmin=0.0, vmax=maximum)
            axes[index, 1].set_title(
                f"Mean RGB absolute error\nTokens={row['token_count']}, core bits={row.get('core_bits', 'n/a')}, "
                f"PSNR={row['psnr']}, SSIM={row['ssim']}",
                fontsize=9,
            )
            figure.colorbar(image, ax=axes[index, 1], fraction=0.046)
            if not debug:
                axes[index, 1].axis("off")
        mask = masks.get(row["id"])
        if mask is None:
            _unavailable(axes[index, 2], "8×8 group mask not saved", debug)
        else:
            _show(
                axes[index, 2],
                original,
                f"Mask overlay ({int(mask.sum())} refined groups)",
                debug,
            )
            overlay = np.kron(mask, np.ones((max(1, original.shape[0] // 8), max(1, original.shape[1] // 8))))
            axes[index, 2].imshow(overlay[: original.shape[0], : original.shape[1]], cmap="viridis", alpha=0.38, vmin=0.0, vmax=1.0)
    _save(figure, path)


def _draw_rate_grid(rows: Sequence[Mapping[str, str]], dynamic_dir: Path, dynamic_by_id: Mapping[str, Mapping[str, str]], coarse_dir: Path | None, coarse_by_id: Mapping[str, Mapping[str, str]], full_dir: Path | None, full_by_id: Mapping[str, Mapping[str, str]], path: Path, *, debug: bool) -> None:
    figure, axes = plt.subplots(max(1, len(rows)), 3, figsize=(10.5, max(2.6, 2.8 * len(rows))), squeeze=False)
    for index, row in enumerate(rows):
        coarse = _load_reconstruction(coarse_dir, coarse_by_id.get(row["id"]), coarse_by_id)
        _original, dynamic = _load_pair(dynamic_dir, row, dynamic_by_id)
        full = _load_reconstruction(full_dir, full_by_id.get(row["id"]), full_by_id)
        _show(axes[index, 0], coarse, "Coarse-only reconstruction", debug)
        _show(axes[index, 1], dynamic, _title("Dynamic reconstruction", row), debug)
        _show(axes[index, 2], full, "Full reconstruction", debug)
    _save(figure, path)


def _load_pair(run_dir: Path, row: Mapping[str, str], by_id: Mapping[str, Mapping[str, str]]) -> tuple[np.ndarray | None, np.ndarray | None]:
    ordered_ids = list(by_id)
    try:
        index = ordered_ids.index(row["id"])
    except ValueError:  # pragma: no cover - selected row comes from same mapping
        return _load_original(row), None
    reconstruction_dir = run_dir / "reconstructions"
    original = _load_image(reconstruction_dir / f"original_{index:04d}.png")
    if original is None:
        original = _load_original(row)
    reconstruction = _load_image(reconstruction_dir / f"reconstruction_{index:04d}.png")
    return original, reconstruction


def _load_reconstruction(
    run_dir: Path | None,
    row: Mapping[str, str] | None,
    all_rows: Mapping[str, Mapping[str, str]],
) -> np.ndarray | None:
    if run_dir is None or row is None:
        return None
    return _load_pair(run_dir, row, all_rows)[1]


def _load_original(row: Mapping[str, str]) -> np.ndarray | None:
    return _load_image(Path(row["path"]).expanduser().resolve())


def _load_image(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        with Image.open(path) as source:
            return np.asarray(source.convert("RGB"))
    except Exception as error:
        raise RuntimeError(f"failed to decode visualization image '{path}'") from error


def _show(axis: Any, image: np.ndarray | None, title: str, debug: bool) -> None:
    if image is None:
        _unavailable(axis, f"{title}\nunavailable", debug)
        return
    axis.imshow(image)
    axis.set_title(title, fontsize=9)
    if not debug:
        axis.axis("off")
    else:
        axis.set_xlabel("x")
        axis.set_ylabel("y")


def _unavailable(axis: Any, text: str, debug: bool) -> None:
    axis.text(0.5, 0.5, text, ha="center", va="center", transform=axis.transAxes)
    axis.set_title(text.split("\n")[0], fontsize=9)
    if not debug:
        axis.axis("off")


def _title(prefix: str, row: Mapping[str, str]) -> str:
    bits = row.get("core_bits", "n/a")
    return f"{prefix}\nTokens={row['token_count']}, core bits={bits}, PSNR={row['psnr']}, SSIM={row['ssim']}"


def _draw_training_curves(log_path: Path | None, path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.0, 7.0))
    if log_path is None:
        logging.getLogger(__name__).warning("training epoch JSONL is unavailable; drawing annotated training panel")
        for axis in axes.flat:
            _unavailable(axis, "Training JSONL unavailable", debug=False)
        _save(figure, path)
        return
    records = _read_jsonl(log_path)
    _plot_curves(
        axes[0, 0],
        records,
        ("train_total_loss", "train_reconstruction_loss", "train_budget_loss"),
        "Training loss",
    )
    _plot_curves(axes[0, 1], records, ("val_psnr", "val_ssim"), "Validation quality")
    _plot_curves(axes[1, 0], records, ("avg_tokens", "min_tokens", "max_tokens", "std_tokens"), "Token statistics")
    _plot_curves(axes[1, 1], records, ("soft_rate", "hard_rate", "coarse_perplexity", "fine_perplexity"), "Gate rate / perplexity")
    _save(figure, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at '{path}' line {line_number}") from error
            if not isinstance(value, Mapping):
                raise ValueError(f"JSONL record at '{path}' line {line_number} must be an object")
            records.append(_flatten_epoch_record(value))
    if not records:
        raise ValueError(f"training JSONL is empty: '{path}'")
    return records


def _flatten_epoch_record(value: Mapping[str, Any]) -> dict[str, Any]:
    """Expose nested train/val epoch metrics under explicit plotting keys."""
    flattened = dict(value)
    for split in ("train", "val"):
        nested = value.get(split)
        if not isinstance(nested, Mapping):
            continue
        for name, metric in nested.items():
            flattened[f"{split}_{name}"] = metric
    return flattened


def _plot_curves(axis: Any, records: Sequence[Mapping[str, Any]], fields: Sequence[str], title: str) -> None:
    epochs = [record.get("epoch", index + 1) for index, record in enumerate(records)]
    drawn = False
    for field in fields:
        values: list[float] = []
        valid_epochs: list[float] = []
        for epoch, record in zip(epochs, records, strict=True):
            value = record.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
                valid_epochs.append(float(epoch))
                values.append(float(value))
        if values:
            axis.plot(valid_epochs, values, label=field)
            drawn = True
        else:
            logging.getLogger(__name__).warning("training field '%s' is missing; it is not plotted", field)
    axis.set(title=title, xlabel="Epoch")
    if drawn:
        axis.legend(fontsize=8)
    else:
        axis.text(0.5, 0.5, "Required fields unavailable", ha="center", va="center", transform=axis.transAxes)


def _draw_spatial_frequency(masks: Mapping[str, np.ndarray], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(5.2, 4.5))
    if masks:
        frequency = np.stack(list(masks.values()), axis=0).mean(axis=0)
        image = axis.imshow(frequency, cmap="viridis", vmin=0.0, vmax=1.0)
        figure.colorbar(image, ax=axis, label="Selection frequency")
        axis.set(title="Average spatial refinement frequency", xlabel="Coarse-grid column", ylabel="Coarse-grid row")
    else:
        logging.getLogger(__name__).warning("TokenPacket files were not supplied; spatial refinement frequency is unavailable")
        _unavailable(axis, "TokenPacket masks unavailable", debug=False)
    _save(figure, path)


def _save(figure: Any, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _float(row: Mapping[str, str], field: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"analysis field '{field}' must be a finite number") from error
    if not math.isfinite(value):
        raise ValueError(f"analysis field '{field}' must be a finite number")
    return value


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--analysis-csv")
    parser.add_argument("--fixed-results-dir")
    parser.add_argument("--static-results-dir")
    parser.add_argument("--coarse-results-dir")
    parser.add_argument("--full-results-dir")
    parser.add_argument("--tokens-dir")
    parser.add_argument("--train-log")
    parser.add_argument("--ids", nargs="*", default=[])
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Generate offline report figures without invoking any model."""
    args = _parse_args(argv)
    logger = configure_console_logger("dynamic_discrete_compression.visualize")
    result = create_report_figures(
        args.results_dir,
        args.output_dir,
        analysis_csv=args.analysis_csv,
        fixed_results_dir=args.fixed_results_dir,
        static_results_dir=args.static_results_dir,
        coarse_results_dir=args.coarse_results_dir,
        full_results_dir=args.full_results_dir,
        tokens_dir=args.tokens_dir,
        train_log=args.train_log,
        extra_ids=args.ids,
    )
    logger.info("Wrote report figures to %s", result.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
