# Token Analysis and Reporting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add reproducible offline complexity analysis and report visualizations without altering model or training behavior.

**Architecture:** A small pure `metrics.complexity` module computes luminance-domain image statistics. `analyze_tokens.py` joins those metrics to existing evaluation rows and writes aggregate artifacts. `visualize.py` consumes only persisted results/analysis to create report-ready and debug figures.

**Tech Stack:** Python 3.10+, PyTorch, Pillow, NumPy, matplotlib Agg, standard-library CSV/JSON, pytest.

---

### Task 1: Define the offline complexity contract

**Files:**
- Create: `metrics/complexity.py`
- Modify: `metrics/__init__.py`
- Test: `tests/test_analysis.py`

- [ ] **Step 1: Write failing tests for luminance complexity and P5/P95 normalization**

```python
def test_blank_image_is_less_complex_than_noise() -> None:
    blank = torch.zeros(3, 32, 32)
    noise = torch.rand(3, 32, 32)
    values = compute_complexity_metrics(torch.stack([blank, noise]))
    normalized = normalize_complexity_metrics(values)
    assert torch.isfinite(normalized.complexity).all()
    assert normalized.complexity[0] < normalized.complexity[1]
```

- [ ] **Step 2: Run the focused test to verify it fails because the module is absent**

Run: `python -m pytest tests/test_analysis.py -q`
Expected: import failure for `metrics.complexity`.

- [ ] **Step 3: Implement luminance, Sobel, blur residual, and robust normalization**

```python
def compute_complexity_metrics(images: torch.Tensor) -> ComplexityMetrics:
    luminance = rgb_to_luminance(images)
    edge = sobel_edge_energy(luminance)
    high = high_frequency_energy(luminance)
    return ComplexityMetrics(edge, high)

def normalize_complexity_metrics(metrics: ComplexityMetrics) -> NormalizedComplexityMetrics:
    edge = robust_normalize(metrics.edge_energy)
    high = robust_normalize(metrics.high_frequency_energy)
    return NormalizedComplexityMetrics(metrics.edge_energy, metrics.high_frequency_energy, edge, high, 0.6 * edge + 0.4 * high)
```

- [ ] **Step 4: Re-run the focused test**

Run: `python -m pytest tests/test_analysis.py -q`
Expected: complexity tests pass.

### Task 2: Add read-only CSV analysis and collapse diagnostics

**Files:**
- Create: `analyze_tokens.py`
- Test: `tests/test_analysis.py`

- [ ] **Step 1: Write failing tests for required-column validation, collapse criteria, and generated analysis artifacts**

```python
def test_analyze_results_writes_summary_plots_and_diagnoses_collapse(tmp_path: Path) -> None:
    result = analyze_per_image_csv(csv_path, manifest_path=manifest, output_dir=tmp_path / "analysis")
    assert result.summary_path.exists()
    assert json.loads(result.collapse_path.read_text())["possible_collapse"] is True
    assert all(path.exists() for path in result.plot_paths.values())
```

- [ ] **Step 2: Run tests and verify the missing API failure**

Run: `python -m pytest tests/test_analysis.py -q`
Expected: import failure for `analyze_tokens`.

- [ ] **Step 3: Implement CSV/manifest loading, image resolution, Spearman ranking, quartile aggregates, diagnostics, and five 150-DPI plots**

```python
def analyze_per_image_csv(per_image_csv: Path, *, manifest_path: Path | None, image_root: Path | None, output_dir: Path) -> AnalysisResult:
    rows = load_required_rows(per_image_csv)
    rows = append_complexity(rows, manifest_path=manifest_path, image_root=image_root)
    summary, collapse = summarize_rows(rows)
    write_rows_and_json(rows, summary, collapse, output_dir)
    return AnalysisResult(
        output_dir=output_dir,
        summary_path=output_dir / "analysis_summary.json",
        per_image_path=output_dir / "per_image_with_complexity.csv",
        collapse_path=output_dir / "collapse_diagnostics.json",
        plot_paths=plot_paths,
    )
```

- [ ] **Step 4: Re-run focused analysis tests**

Run: `python -m pytest tests/test_analysis.py -q`
Expected: artifact and collapse tests pass.

### Task 3: Add reproducible report visualizations

**Files:**
- Create: `visualize.py`
- Test: `tests/test_analysis.py`

- [ ] **Step 1: Write failing tests for deterministic automatic case selection and report/debug figure creation**

```python
def test_select_cases_is_reproducible_and_keeps_defaults_with_extra_ids() -> None:
    first = select_cases(rows, extra_ids=["manual"])
    second = select_cases(rows, extra_ids=["manual"])
    assert first == second
    assert "manual" in first["extra_ids"]
    assert first["default_cases"]
```

- [ ] **Step 2: Run tests and verify the missing visualization API failure**

Run: `python -m pytest tests/test_analysis.py -q`
Expected: import failure for `visualize`.

- [ ] **Step 3: Implement result loading, shared-scale absolute-error maps, group-mask overlays, automatic selection JSON, curves, frequency maps, and simple/complex grids**

```python
def select_cases(rows: Sequence[Mapping[str, str]], extra_ids: Sequence[str] = ()) -> dict[str, object]:
    default_cases = select_quartile_token_cases(rows)
    return {"selection_version": 1, "default_cases": default_cases, "extra_ids": sorted(set(extra_ids))}

def create_report_figures(results_dir: Path, output_dir: Path, *, extra_ids: Sequence[str] = ()) -> VisualizationResult:
    rows = load_augmented_rows(results_dir)
    selected = select_cases(rows, extra_ids)
    write_json(output_dir / "selected_cases.json", selected)
    figures = draw_report_and_debug_figures(rows, selected, output_dir)
    return VisualizationResult(output_dir=output_dir, selected_cases_path=output_dir / "selected_cases.json", figure_paths=figures)
```

- [ ] **Step 4: Re-run focused tests**

Run: `python -m pytest tests/test_analysis.py -q`
Expected: deterministic selection and reporting artifact tests pass.

### Task 4: Document and verify the feature

**Files:**
- Modify: `README.md`
- Test: `tests/test_analysis.py` and full `tests/`

- [ ] **Step 1: Add CLI examples, complexity formula, artifact list, and read-only restrictions to the README**

```markdown
python analyze_tokens.py --per-image-csv ... --manifest ... --output-dir ...
python visualize.py --results-dir ... --output-dir ...
```

- [ ] **Step 2: Run the new tests and then full regression suite**

Run: `python -m pytest tests/test_analysis.py -q && python -m pytest -q`
Expected: all tests pass.
