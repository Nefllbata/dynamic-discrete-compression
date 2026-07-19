# Unified Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate fixed, static, dynamic, and saved-token CA-CFRVQ results with calibrated thresholds and fair bit-aware comparison tables.

**Architecture:** `metrics.token_metrics` owns deterministic static masks and pure calibration math; `compression.bitrate` owns logical payload/side-bit accounting.  `evaluate.py` owns read-only checkpoint/data execution, artifacts, and comparison CSV validation.  Neither the frozen adaptive forward interface nor training code changes.

**Tech Stack:** Python 3.10+, PyTorch, PyYAML, NumPy, CSV/JSON standard library, pytest.

---

### Task 1: Add deterministic static masks and generic token cost tests

**Files:**
- Create: `tests/test_static_masks.py`
- Modify: `metrics/token_metrics.py`
- Modify: `compression/bitrate.py`

- [ ] **Step 1: Write failing mask/cost tests**

```python
def test_static_masks_select_the_required_counts() -> None:
    assert deterministic_static_mask(0.25).sum().item() == 16
    assert deterministic_static_mask(0.50).sum().item() == 32
    assert deterministic_static_mask(0.75).sum().item() == 48

def test_dynamic_and_static_side_bits_are_accounted_separately() -> None:
    dynamic = adaptive_token_bitrate(192, 512, 512, mask_bits=64)
    static = adaptive_token_bitrate(192, 512, 512, mask_bits=0)
    assert dynamic.core_bits == static.core_bits + 64
```

- [ ] **Step 2: Verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_static_masks.py -q`

Expected: import failure for `deterministic_static_mask` and `adaptive_token_bitrate`.

- [ ] **Step 3: Implement the pure helpers**

```python
def deterministic_static_mask(rate: float, height: int = 8, width: int = 8) -> torch.Tensor:
    # round(rate * H * W) entries from a fixed four-parity rank order;
    # first 16 are even/even and first 32 are checkerboard cells.

def adaptive_token_bitrate(token_count: int, kc: int, kf: int, *, mask_bits: int) -> BitrateReport:
    # coarse 64 IDs + token_count - 64 fine IDs, with explicit side bits.
```

- [ ] **Step 4: Verify GREEN**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_static_masks.py -q`

Expected: all cardinality and core-bit tests pass.

### Task 2: Add pure validation-only threshold calibration

**Files:**
- Create: `tests/test_evaluation.py`
- Modify: `metrics/token_metrics.py`

- [ ] **Step 1: Write failing calibration tests**

```python
def test_calibration_selects_threshold_near_target_on_artificial_probabilities() -> None:
    result = calibrate_gate_probabilities(
        torch.tensor([0.1, 0.2, 0.8, 0.9]),
        target_rate=0.5,
        candidate_thresholds=[0.25, 0.5, 0.75],
    )
    assert result.threshold == 0.25
    assert result.hard_rate == pytest.approx(0.5)
```

- [ ] **Step 2: Verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_evaluation.py -q`

Expected: import failure for the calibration helper.

- [ ] **Step 3: Implement validated threshold-grid selection**

```python
@dataclass(frozen=True)
class ThresholdCalibration:
    threshold: float
    hard_rate: float
    average_tokens: float

def calibrate_gate_probabilities(probabilities: torch.Tensor, *, target_rate: float, candidate_thresholds: Sequence[float]) -> ThresholdCalibration:
    # Require finite probabilities in [0,1], select minimum absolute error,
    # use lower threshold for deterministic ties.
```

- [ ] **Step 4: Verify GREEN**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_evaluation.py -q`

Expected: artificial calibration and invalid input tests pass.

### Task 3: Replace fixed-only evaluation with unified read-only artifacts

**Files:**
- Modify: `evaluate.py`
- Modify: `tests/test_evaluation.py`
- Modify: `tests/test_training_smoke.py`

- [ ] **Step 1: Write failing evaluator tests**

```python
def test_dynamic_test_requires_explicit_or_validation_threshold(...) -> None:
    with pytest.raises(ValueError, match="calibrated threshold"):
        evaluate_checkpoint(config, checkpoint, split="test", output_dir=destination)

def test_static_evaluation_has_identical_tokens_and_zero_side_bits(...) -> None:
    result = evaluate_checkpoint(static_config, checkpoint, split="val", output_dir=destination)
    rows = list(csv.DictReader(result.per_image_path.open()))
    assert {row["token_count"] for row in rows} == {"192"}
    assert {row["mask_bits"] for row in rows} == {"0"}
```

- [ ] **Step 2: Verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_evaluation.py -q`

Expected: old evaluator cannot emit the new schema or threshold error.

- [ ] **Step 3: Implement unified evaluation**

```python
def calibrate_gate_threshold(model: AdaptiveCFRVQ, val_loader: DataLoader[Any], target_rate: float, candidate_thresholds: Sequence[float]) -> ThresholdCalibration:
    # eval/no_grad, collect only `gate_probs`, retain and validate EMA buffers.

def evaluate_checkpoint(..., gate_mode: str | None = None, threshold: float | None = None, threshold_file: str | Path | None = None, calibrate_threshold: bool = False, tokens_path: str | Path | None = None) -> EvaluationResult:
    # Build compatible model/loader; reject test calibration; read calibration
    # only from val; write extended per-image CSV, metrics JSON, and optional
    # token decode rows without calling adaptive forward in decode mode.
```

Store `manifest_hash` from raw selected JSONL bytes, fixed/adaptive checkpoint
hash from model decoding state (adaptive) or canonical model state (fixed), and
an explicit LPIPS unavailability reason without downloading any dependency.

- [ ] **Step 4: Verify GREEN**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_evaluation.py tests/test_training_smoke.py -q`

Expected: fixed compatibility and new dynamic/static artifact checks pass.

### Task 4: Add comparison table and static configuration variants

**Files:**
- Create: `configs/static_cfrvq_192.yaml`
- Create: `configs/static_cfrvq_200.yaml`
- Modify: `evaluate.py`
- Modify: `README.md`
- Modify: `tests/test_evaluation.py`

- [ ] **Step 1: Write failing comparison tests**

```python
def test_comparison_rejects_nonmatching_id_sets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sample id"):
        compare_evaluation_runs([first, second], output_dir=tmp_path / "comparison")
```

- [ ] **Step 2: Verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_evaluation.py -q`

Expected: comparison API is absent.

- [ ] **Step 3: Implement CSV comparison and configs**

```python
def compare_evaluation_runs(run_dirs: Sequence[str | Path], *, output_dir: str | Path) -> Path:
    # Require nonempty per_image.csv / metrics.json and equal ID sets.
    # Emit payload_tokens, side_bits, core_bits, core_bpp, MSE/PSNR/SSIM,
    # architecture identity, and a comparison_kind label.
```

Set static-192 `static_rate: 0.5` and static-200 `static_rate: 0.53125`.
Document `--compare`, validation-only calibration, static side information, and
the optional LPIPS installation command with no automatic download.

- [ ] **Step 4: Verify GREEN**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_evaluation.py tests/test_static_masks.py -q`

Expected: comparison and static configurations pass.

### Task 5: Full verification

**Files:**
- Modify: no additional production files

- [ ] **Step 1: Run focused suites**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_evaluation.py tests/test_static_masks.py -q`

Expected: PASS.

- [ ] **Step 2: Run a CPU validation calibration smoke**

Run: `python evaluate.py --config configs/dynamic_cfrvq_r050.yaml --checkpoint CKPT --split val --calibrate-threshold --output-dir OUT`

Expected: `threshold_calibration.json`, extended `per_image.csv`, and
`metrics.json`; EMA codebooks remain byte-identical.

- [ ] **Step 3: Run full regression**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest -q`

Expected: all old and new tests pass.
