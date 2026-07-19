"""Offline token-analysis and reproducible report-figure contracts."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest
import torch

from analyze_tokens import analyze_per_image_csv
from metrics.complexity import compute_complexity_metrics, normalize_complexity_metrics
from visualize import _load_pair, create_report_figures, select_cases


def _image_id(path: Path) -> str:
    """Return the dataset-compatible stable identifier for one local image."""
    return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()


def _write_fixture_images(tmp_path: Path) -> tuple[Path, list[Path]]:
    """Create deterministic simple-to-complex local RGB fixture images."""
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    paths: list[Path] = []
    for index in range(8):
        path = image_dir / f"sample_{index}.png"
        if index == 0:
            image = Image.new("RGB", (32, 32), (0, 0, 0))
        else:
            generator = torch.Generator().manual_seed(index)
            values = torch.randint(
                0,
                256,
                (32, 32, 3),
                generator=generator,
                dtype=torch.uint8,
            ).numpy()
            image = Image.fromarray(values, mode="RGB")
        image.save(path)
        paths.append(path)
    return image_dir, paths


def _write_per_image_csv(path: Path, images: list[Path], *, identical_tokens: bool = False) -> None:
    """Write a compact evaluator-compatible CSV with true local image paths."""
    fields = [
        "id",
        "path",
        "split",
        "model_name",
        "gate_mode",
        "threshold",
        "mse",
        "psnr",
        "ssim",
        "selected_groups",
        "token_count",
        "token_bits",
        "mask_bits",
        "core_bits",
        "core_bpp",
        "gate_probability_mean",
        "gate_probability_std",
        "coarse_perplexity",
        "fine_perplexity",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, image_path in enumerate(images):
            tokens = 192 if identical_tokens else 64 + 4 * (index * 8)
            writer.writerow(
                {
                    "id": _image_id(image_path),
                    "path": str(image_path.resolve()),
                    "split": "test",
                    "model_name": "adaptive_cfrvq",
                    "gate_mode": "dynamic",
                    "threshold": "0.5",
                    "mse": f"{0.01 + index * 0.001:.4f}",
                    "psnr": f"{20.0 - index * 0.2:.2f}",
                    "ssim": f"{0.90 - index * 0.01:.3f}",
                    "selected_groups": str((tokens - 64) // 4),
                    "token_count": str(tokens),
                    "token_bits": str(tokens * 9),
                    "mask_bits": "64",
                    "core_bits": str(tokens * 9 + 64),
                    "core_bpp": "0.1",
                    "gate_probability_mean": f"{0.1 + index * 0.1:.2f}",
                    "gate_probability_std": "0.2",
                    "coarse_perplexity": "10.0",
                    "fine_perplexity": "9.0",
                }
            )


def _write_manifest(path: Path, images: list[Path]) -> None:
    """Write manifest rows matching the fixture image IDs and test split."""
    with path.open("w", encoding="utf-8") as handle:
        for index, image_path in enumerate(images):
            handle.write(
                json.dumps(
                    {
                        "path": str(image_path.resolve()),
                        "class_name": "fixture",
                        "class_index": 0,
                        "split": "test",
                    }
                )
                + "\n"
            )


def test_blank_image_is_less_complex_than_noise() -> None:
    """Sobel/blur complexity remains finite and separates flat from noisy RGB."""
    blank = torch.zeros(3, 32, 32)
    generator = torch.Generator().manual_seed(7)
    noise = torch.rand(3, 32, 32, generator=generator)

    raw = compute_complexity_metrics(torch.stack([blank, noise]))
    normalized = normalize_complexity_metrics(raw)

    assert torch.isfinite(normalized.complexity).all()
    assert normalized.complexity[0] < normalized.complexity[1]


def test_analysis_writes_derivative_artifacts_and_collapse_diagnostics(tmp_path: Path) -> None:
    """Analysis preserves source data and writes all requested report artifacts."""
    _root, images = _write_fixture_images(tmp_path)
    source_csv = tmp_path / "per_image.csv"
    manifest = tmp_path / "test.jsonl"
    _write_per_image_csv(source_csv, images, identical_tokens=True)
    _write_manifest(manifest, images)

    result = analyze_per_image_csv(
        source_csv,
        manifest_path=manifest,
        output_dir=tmp_path / "analysis",
    )

    assert source_csv.read_text(encoding="utf-8").startswith("id,path")
    assert result.summary_path.is_file()
    assert result.per_image_path.is_file()
    assert result.collapse_path.is_file()
    assert all(path.is_file() for path in result.plot_paths.values())
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    collapse = json.loads(result.collapse_path.read_text(encoding="utf-8"))
    assert summary["token_count"]["mean"] == pytest.approx(192.0)
    assert set(summary["complexity_normalization"]) == {
        "edge_energy_p5",
        "edge_energy_p95",
        "high_frequency_energy_p5",
        "high_frequency_energy_p95",
    }
    assert collapse["possible_collapse"] is True
    assert collapse["std_tokens"] == pytest.approx(0.0)


def test_analysis_rejects_missing_required_columns(tmp_path: Path) -> None:
    """Malformed evaluator output names each required absent analysis column."""
    source_csv = tmp_path / "missing.csv"
    source_csv.write_text("id,path,mse\na,b,0.1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="token_count"):
        analyze_per_image_csv(source_csv, image_root=tmp_path, output_dir=tmp_path / "analysis")


def test_case_selection_is_stable_and_keeps_extra_ids(tmp_path: Path) -> None:
    """Automatic simple/complex cases have stable tie breaks and retain extras."""
    _root, images = _write_fixture_images(tmp_path)
    rows = [
        {
            "id": _image_id(path),
            "complexity": str(index / 10.0),
            "token_count": str(64 + index * 16),
            "psnr": str(20 - index),
            "ssim": str(0.9 - index * 0.01),
        }
        for index, path in enumerate(images)
    ]
    extra_id = rows[3]["id"]

    first = select_cases(rows, extra_ids=[extra_id])
    second = select_cases(list(reversed(rows)), extra_ids=[extra_id])

    assert first == second
    assert first["default_cases"]
    assert first["extra_ids"] == [extra_id]


def test_visualization_writes_selected_cases_and_report_debug_grids(tmp_path: Path) -> None:
    """Visualization consumes persisted analysis and writes reproducible figures."""
    _root, images = _write_fixture_images(tmp_path)
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    source_csv = results_dir / "per_image.csv"
    manifest = tmp_path / "test.jsonl"
    _write_per_image_csv(source_csv, images)
    _write_manifest(manifest, images)
    analysis = analyze_per_image_csv(source_csv, manifest_path=manifest, output_dir=results_dir / "analysis")

    figure_result = create_report_figures(
        results_dir,
        tmp_path / "figures",
        analysis_csv=analysis.per_image_path,
        extra_ids=[_image_id(images[0])],
    )

    assert figure_result.selected_cases_path.is_file()
    assert all(path.is_file() for path in figure_result.figure_paths.values())
    selected = json.loads(figure_result.selected_cases_path.read_text(encoding="utf-8"))
    assert selected["default_cases"]
    assert selected["extra_ids"] == [_image_id(images[0])]


def test_visualization_prefers_saved_original_without_numpy_truth_coercion(
    tmp_path: Path,
) -> None:
    """A saved PNG original is a valid array, not a boolean fallback condition."""
    _root, images = _write_fixture_images(tmp_path)
    run_dir = tmp_path / "results"
    reconstruction_dir = run_dir / "reconstructions"
    reconstruction_dir.mkdir(parents=True)
    Image.new("RGB", (32, 32), (9, 8, 7)).save(
        reconstruction_dir / "original_0000.png"
    )
    row = {"id": _image_id(images[0]), "path": str(images[0].resolve())}

    original, reconstruction = _load_pair(run_dir, row, {row["id"]: row})

    assert reconstruction is None
    assert original is not None
    assert tuple(original[0, 0]) == (9, 8, 7)
