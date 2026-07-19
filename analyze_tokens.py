"""Read-only complexity and token-allocation analysis for evaluation CSV files."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import csv
from dataclasses import dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import torch

from metrics.complexity import (
    RawComplexityMetrics,
    compute_complexity_metrics,
    normalize_complexity_metrics,
)
from utils.logging import configure_console_logger


_REQUIRED_COLUMNS = frozenset({"id", "path", "token_count", "mse", "psnr", "ssim"})
_COMPLEXITY_COLUMNS = (
    "edge_energy",
    "high_frequency_energy",
    "normalized_edge",
    "normalized_high_frequency",
    "complexity",
    "complexity_quartile",
)
_PLOT_FILENAMES = {
    "token_histogram": "token_histogram.png",
    "token_boxplot_by_complexity_quartile": "token_boxplot_by_complexity_quartile.png",
    "complexity_token_scatter": "complexity_token_scatter.png",
    "gate_probability_histogram": "gate_probability_histogram.png",
    "quality_vs_tokens": "quality_vs_tokens.png",
}


@dataclass(frozen=True)
class AnalysisResult:
    """Paths to read-only artifacts produced by :func:`analyze_per_image_csv`."""

    output_dir: Path
    summary_path: Path
    per_image_path: Path
    collapse_path: Path
    plot_paths: Mapping[str, Path]


def analyze_per_image_csv(
    per_image_csv: str | Path,
    *,
    manifest_path: str | Path | None = None,
    image_root: str | Path | None = None,
    output_dir: str | Path,
) -> AnalysisResult:
    """Attach P5/P95-normalized image complexity and write new analysis files.

    Exactly one image source is required.  A manifest maps stable sample ids to
    paths; an image root resolves relative CSV paths.  The source CSV is only
    read and is never overwritten.
    """
    source = _require_file(per_image_csv, "per-image CSV")
    rows, fieldnames = _read_rows(source)
    _validate_rows(rows, fieldnames, source)
    image_paths = _resolve_image_paths(rows, manifest_path=manifest_path, image_root=image_root)
    augmented = _append_complexity(rows, image_paths)
    _assign_quartiles(augmented)
    summary, collapse = _summaries(augmented)
    destination = _prepare_destination(output_dir)
    per_image_path = destination / "per_image_with_complexity.csv"
    summary_path = destination / "analysis_summary.json"
    collapse_path = destination / "collapse_diagnostics.json"
    output_fields = [*fieldnames, *[name for name in _COMPLEXITY_COLUMNS if name not in fieldnames]]
    _write_rows(per_image_path, augmented, output_fields)
    _write_json(summary_path, summary)
    _write_json(collapse_path, collapse)
    return AnalysisResult(
        output_dir=destination,
        summary_path=summary_path,
        per_image_path=per_image_path,
        collapse_path=collapse_path,
        plot_paths=_plot_analysis(augmented, destination),
    )


def _require_file(value: str | Path, name: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{name} does not exist or is not a file: '{path}'")
    return path


def _prepare_destination(value: str | Path) -> Path:
    path = Path(value).expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"analysis output directory already exists: '{path}'")
    path.mkdir(parents=True, exist_ok=False)
    return path


def _read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"per-image CSV has no header: '{path}'")
        rows = [dict(row) for row in reader]
        fields = list(reader.fieldnames)
    if not rows:
        raise ValueError(f"per-image CSV is empty: '{path}'")
    return rows, fields


def _validate_rows(rows: Sequence[Mapping[str, str]], fields: Sequence[str], source: Path) -> None:
    missing = sorted(_REQUIRED_COLUMNS.difference(fields))
    if missing:
        raise ValueError(f"per-image CSV is missing required columns: {', '.join(missing)}; source='{source}'")
    ids: set[str] = set()
    for line, row in enumerate(rows, start=2):
        sample_id = row["id"].strip()
        if not sample_id:
            raise ValueError(f"per-image CSV row {line} has an empty id")
        if sample_id in ids:
            raise ValueError(f"per-image CSV has duplicate sample id '{sample_id}'")
        ids.add(sample_id)
        if not row["path"].strip():
            raise ValueError(f"per-image CSV row {line} has an empty path")
        _nonnegative_int(row["token_count"], "token_count", line)
        for name in ("mse", "psnr", "ssim"):
            _finite_float(row[name], name, line)


def _resolve_image_paths(
    rows: Sequence[Mapping[str, str]], *, manifest_path: str | Path | None, image_root: str | Path | None
) -> list[Path]:
    if (manifest_path is None) == (image_root is None):
        raise ValueError("provide exactly one of manifest_path or image_root")
    if manifest_path is not None:
        mapping = _manifest_paths_by_id(_require_file(manifest_path, "manifest"))
        paths: list[Path] = []
        for row in rows:
            path = mapping.get(row["id"])
            if path is None:
                raise ValueError(f"sample id '{row['id']}' is absent from the supplied manifest")
            paths.append(path)
        return paths
    root = Path(image_root).expanduser().resolve()  # type: ignore[arg-type]
    if not root.is_dir():
        raise ValueError(f"image_root does not exist or is not a directory: '{root}'")
    result: list[Path] = []
    for row in rows:
        raw = Path(row["path"])
        path = raw.expanduser().resolve() if raw.is_absolute() else (root / raw).resolve()
        if not path.is_file():
            raise ValueError(f"could not resolve image for sample id '{row['id']}': '{path}'")
        result.append(path)
    return result


def _manifest_paths_by_id(path: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid manifest JSON at '{path}' line {line_number}") from error
            if not isinstance(record, Mapping) or not isinstance(record.get("path"), str):
                raise ValueError(f"manifest '{path}' line {line_number} must contain a string path")
            image_path = Path(record["path"]).expanduser().resolve()
            if not image_path.is_file():
                raise ValueError(f"manifest image path does not exist: '{image_path}'")
            sample_id = hashlib.sha256(str(image_path).encode("utf-8")).hexdigest()
            if sample_id in mapping:
                raise ValueError(f"manifest has duplicate normalized image path id '{sample_id}'")
            mapping[sample_id] = image_path
    if not mapping:
        raise ValueError(f"manifest is empty: '{path}'")
    return mapping


def _append_complexity(rows: Sequence[Mapping[str, str]], paths: Sequence[Path]) -> list[dict[str, str]]:
    edge_values: list[float] = []
    high_values: list[float] = []
    for path in paths:
        raw = compute_complexity_metrics(path)
        edge_values.append(float(raw.edge_energy.item()))
        high_values.append(float(raw.high_frequency_energy.item()))
    normalized = normalize_complexity_metrics(
        RawComplexityMetrics(
            edge_energy=torch.tensor(edge_values, dtype=torch.float64),
            high_frequency_energy=torch.tensor(high_values, dtype=torch.float64),
        )
    )
    result: list[dict[str, str]] = []
    for index, original in enumerate(rows):
        row = dict(original)
        row.update(
            edge_energy=_text(edge_values[index]),
            high_frequency_energy=_text(high_values[index]),
            normalized_edge=_text(float(normalized.normalized_edge[index])),
            normalized_high_frequency=_text(float(normalized.normalized_high_frequency[index])),
            complexity=_text(float(normalized.complexity[index])),
        )
        result.append(row)
    return result


def _assign_quartiles(rows: list[dict[str, str]]) -> None:
    ordered = sorted(rows, key=lambda row: (float(row["complexity"]), row["id"]))
    for index, row in enumerate(ordered):
        row["complexity_quartile"] = f"Q{min(4, 4 * index // len(ordered) + 1)}"


def _summaries(rows: Sequence[Mapping[str, str]]) -> tuple[dict[str, Any], dict[str, Any]]:
    tokens = [_nonnegative_int(row["token_count"], "token_count", index + 2) for index, row in enumerate(rows)]
    complexity = [_finite_float(row["complexity"], "complexity", index + 2) for index, row in enumerate(rows)]
    edge_energy = [_finite_float(row["edge_energy"], "edge_energy", index + 2) for index, row in enumerate(rows)]
    high_frequency = [_finite_float(row["high_frequency_energy"], "high_frequency_energy", index + 2) for index, row in enumerate(rows)]
    psnr = [_finite_float(row["psnr"], "psnr", index + 2) for index, row in enumerate(rows)]
    ssim = [_finite_float(row["ssim"], "ssim", index + 2) for index, row in enumerate(rows)]
    distribution = _distribution(tokens)
    mode, mode_count = _mode(tokens)
    mode_fraction = mode_count / len(tokens)
    selected = _selected_groups(rows)
    all_zero = None if selected is None else sum(value == 0 for value in selected) / len(selected)
    all_one = None if selected is None else sum(value == 64 for value in selected) / len(selected)
    token_rho = _spearman(complexity, [float(value) for value in tokens])
    notes: list[str] = []
    if token_rho is None:
        notes.append("complexity-token Spearman correlation is undefined for constant or singleton data")
    elif token_rho <= 0.0:
        notes.append("complexity-token Spearman correlation is non-positive; inspect allocation behavior")
    elif token_rho < 0.2:
        notes.append("complexity-token Spearman correlation is weak; inspect allocation behavior")
    collapse = {
        "possible_collapse": bool(distribution["std"] < 4.0 or mode_fraction > 0.8),
        "std_tokens": distribution["std"],
        "mode_token_count": mode,
        "mode_token_fraction": mode_fraction,
        "unique_token_counts": len(set(tokens)),
        "all_zero_mask_fraction": all_zero,
        "all_one_mask_fraction": all_one,
        "diagnostics": notes,
    }
    return (
        {
            "image_count": len(rows),
            "token_count": distribution,
            "complexity_token_spearman": token_rho,
            "complexity_psnr_spearman": _spearman(complexity, psnr),
            "complexity_ssim_spearman": _spearman(complexity, ssim),
            "complexity_normalization": {
                "edge_energy_p5": _float_quantile(edge_energy, 0.05),
                "edge_energy_p95": _float_quantile(edge_energy, 0.95),
                "high_frequency_energy_p5": _float_quantile(high_frequency, 0.05),
                "high_frequency_energy_p95": _float_quantile(high_frequency, 0.95),
            },
            "complexity_quartiles": _quartile_summary(rows),
            "all_zero_mask_fraction": all_zero,
            "all_one_mask_fraction": all_one,
            "unique_token_counts": len(set(tokens)),
            "mode_token_count": mode,
            "mode_token_fraction": mode_fraction,
            "possible_collapse": collapse["possible_collapse"],
            "diagnostics": notes,
        },
        collapse,
    )


def _selected_groups(rows: Sequence[Mapping[str, str]]) -> list[int] | None:
    if not all(row.get("selected_groups", "").strip() for row in rows):
        return None
    return [_nonnegative_int(row["selected_groups"], "selected_groups", index + 2) for index, row in enumerate(rows)]


def _distribution(values: Sequence[int]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {"mean": fmean(values), "std": pstdev(values), "min": min(values), "max": max(values), **{f"p{int(probability * 100)}": _quantile(ordered, probability) for probability in (0.1, 0.25, 0.5, 0.75, 0.9)}}


def _quantile(values: Sequence[int], probability: float) -> float:
    if len(values) == 1:
        return float(values[0])
    position = probability * (len(values) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    return float(values[lower] + (values[upper] - values[lower]) * (position - lower))


def _float_quantile(values: Sequence[float], probability: float) -> float:
    """Use the same linear P5/P95 convention as torch.quantile in analysis."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _mode(values: Sequence[int]) -> tuple[int, int]:
    counts = Counter(values)
    highest = max(counts.values())
    return min(value for value, count in counts.items() if count == highest), highest


def _spearman(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    a, b = _average_ranks(left), _average_ranks(right)
    a_mean, b_mean = fmean(a), fmean(b)
    numerator = sum((x - a_mean) * (y - b_mean) for x, y in zip(a, b, strict=True))
    denominator = math.sqrt(sum((x - a_mean) ** 2 for x in a) * sum((y - b_mean) ** 2 for y in b))
    return None if denominator == 0.0 else numerator / denominator


def _average_ranks(values: Sequence[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: (item[1], item[0]))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and ordered[stop][1] == ordered[start][1]:
            stop += 1
        rank = (start + 1 + stop) / 2.0
        for original_index, _value in ordered[start:stop]:
            ranks[original_index] = rank
        start = stop
    return ranks


def _quartile_summary(rows: Sequence[Mapping[str, str]]) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for label in ("Q1", "Q2", "Q3", "Q4"):
        group = [row for row in rows if row["complexity_quartile"] == label]
        if group:
            result[label] = {
                "image_count": len(group),
                "token_count_mean": fmean(_nonnegative_int(row["token_count"], "token_count", 0) for row in group),
                "psnr_mean": fmean(_finite_float(row["psnr"], "psnr", 0) for row in group),
                "ssim_mean": fmean(_finite_float(row["ssim"], "ssim", 0) for row in group),
            }
    return result


def _plot_analysis(rows: Sequence[Mapping[str, str]], output_dir: Path) -> dict[str, Path]:
    tokens = [_nonnegative_int(row["token_count"], "token_count", 0) for row in rows]
    complexity = [_finite_float(row["complexity"], "complexity", 0) for row in rows]
    psnr = [_finite_float(row["psnr"], "psnr", 0) for row in rows]
    ssim = [_finite_float(row["ssim"], "ssim", 0) for row in rows]
    paths = {name: output_dir / filename for name, filename in _PLOT_FILENAMES.items()}
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    axis.hist(tokens, bins=min(20, max(1, len(set(tokens)))), color="#4C78A8", edgecolor="white")
    axis.set(title="Token-count distribution", xlabel="Token count", ylabel="Image count")
    _save(figure, paths["token_histogram"])
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    labels = [label for label in ("Q1", "Q2", "Q3", "Q4") if any(row["complexity_quartile"] == label for row in rows)]
    axis.boxplot([[ _nonnegative_int(row["token_count"], "token_count", 0) for row in rows if row["complexity_quartile"] == label] for label in labels], tick_labels=labels)
    axis.set(title="Token count by complexity quartile", xlabel="Complexity quartile", ylabel="Token count")
    _save(figure, paths["token_boxplot_by_complexity_quartile"])
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    axis.scatter(complexity, tokens, color="#F58518", label="images")
    axis.set(title="Complexity versus token count", xlabel="Robust complexity", ylabel="Token count")
    axis.legend()
    _save(figure, paths["complexity_token_scatter"])
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    gates = _gate_values(rows)
    if gates:
        axis.hist(gates, bins=min(20, max(1, len(set(gates)))), range=(0.0, 1.0), color="#54A24B", edgecolor="white")
        axis.set(title="Gate-probability mean distribution", xlabel="Per-image gate probability mean", ylabel="Image count")
    else:
        logging.getLogger(__name__).warning("gate_probability_mean is unavailable; writing an annotated histogram panel")
        axis.text(0.5, 0.5, "Gate probability unavailable", ha="center", va="center", transform=axis.transAxes)
        axis.set(title="Gate-probability mean distribution", xlabel="Gate probability", ylabel="Image count")
    _save(figure, paths["gate_probability_histogram"])
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), sharex=True)
    axes[0].scatter(tokens, psnr, color="#E45756", label="PSNR")
    axes[0].set(title="PSNR versus tokens", xlabel="Token count", ylabel="PSNR (dB)")
    axes[0].legend()
    axes[1].scatter(tokens, ssim, color="#72B7B2", label="SSIM")
    axes[1].set(title="SSIM versus tokens", xlabel="Token count", ylabel="SSIM")
    axes[1].legend()
    _save(figure, paths["quality_vs_tokens"])
    return paths


def _gate_values(rows: Iterable[Mapping[str, str]]) -> list[float]:
    values: list[float] = []
    for line, row in enumerate(rows, start=2):
        raw = row.get("gate_probability_mean", "").strip()
        if raw:
            value = _finite_float(raw, "gate_probability_mean", line)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"gate_probability_mean at row {line} must lie in [0, 1]")
            values.append(value)
    return values


def _save(figure: Any, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _write_rows(path: Path, rows: Sequence[Mapping[str, str]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _nonnegative_int(value: object, name: str, line: int) -> int:
    try:
        number = float(str(value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} at row {line} must be a nonnegative integer") from error
    if not math.isfinite(number) or number < 0 or not number.is_integer():
        raise ValueError(f"{name} at row {line} must be a nonnegative integer")
    return int(number)


def _finite_float(value: object, name: str, line: int) -> float:
    try:
        number = float(str(value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} at row {line} must be a finite number") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} at row {line} must be a finite number")
    return number


def _text(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("derived complexity value is non-finite")
    return format(value, ".12g")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-image-csv", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--image-root")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run read-only analysis from the command line."""
    args = _parse_args(argv)
    logger = configure_console_logger("dynamic_discrete_compression.analyze_tokens")
    result = analyze_per_image_csv(args.per_image_csv, manifest_path=args.manifest, image_root=args.image_root, output_dir=args.output_dir)
    logger.info("Wrote token analysis artifacts to %s", result.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
