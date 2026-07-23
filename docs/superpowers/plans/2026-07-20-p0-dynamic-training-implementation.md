# P0 Dynamic Training Corrections Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove gradient cancellation, saturated gate starts, and invalid dynamic checkpoint selection.

**Architecture:** Keep CA-CFRVQ's frozen public outputs intact.  Put epoch candidate ordering and resume state in a dedicated checkpoint-selection module; trainer only adapts reports and persists selected checkpoints.  Gate reset remains a `GroupGate` responsibility and initialization policy is configuration-driven.

**Tech Stack:** Python 3.10+, PyTorch, PyYAML, pytest, Bash.

---

### Task 1: Prove and repair the full-mode gradient route

**Files:**
- Modify: `models/adaptive_cfrvq.py`
- Test: `tests/test_adaptive_gradients.py`

- [ ] Write a failing reconstruction-only full-mode gradient test that calls `loss = model(x, gate_mode="full").reconstruction.mean()`, backpropagates, and requires finite nonzero gradients in `coarse_upsampler`, `coarse_head`, encoder, and decoder.  Add a dynamic-mode gate-gradient assertion and unchanged token-count assertions.
- [ ] Run `python -m pytest tests/test_adaptive_gradients.py -q` and observe the coarse-upsampler assertion fail.
- [ ] Change both residual computations to `z_f - base.detach()` while retaining `z_q = base + expanded_ste * fine.quantized`.
- [ ] Re-run the gradient test and existing adaptive shape/gate tests.

### Task 2: Make gate initialization branch-safe

**Files:**
- Modify: `models/gating.py`, `training/trainer.py`
- Modify: `configs/shared_adaptive_pretrain.yaml`, `configs/dynamic_cfrvq_r025.yaml`, `configs/dynamic_cfrvq_r050.yaml`, `configs/dynamic_cfrvq_r075.yaml`, `configs/ablations/lambda_budget_2.yaml`, `configs/ablations/lambda_budget_10.yaml`, `configs/ablations/lambda_budget_50.yaml`, `configs/static_cfrvq_192.yaml`, `configs/static_cfrvq_200.yaml`
- Test: `tests/test_gate_initialization.py`

- [ ] Write failing tests for open-interval rates, r050 probabilities around 0.5, dynamic weights-only initialization resetting only gate parameters, and resume preserving them.
- [ ] Run the gate test and observe the missing reset method/configuration failures.
- [ ] Add `GroupGate.reset_parameters`, validate `(0,1)`, call it from construction, and wire `train.reinitialize_gate_on_init` through trainer initialization metadata.
- [ ] Change every adaptive YAML gate rate to 0.5 and set the dynamic/ablation flag true and shared/static false.
- [ ] Re-run gate and training smoke tests.

### Task 3: Select post-ramp dynamic checkpoints independently

**Files:**
- Create: `training/checkpoint_selection.py`
- Modify: `training/trainer.py`, `scripts/evaluate_all.sh`
- Test: `tests/test_checkpoint_selection.py`, `tests/test_experiment_dry_run.py`

- [ ] Write failing selector tests for pre-ramp exclusion, feasible reconstruction ordering, fallback ordering, state restore, and dynamic dry-run use of `best_budget.pt`.
- [ ] Run the selector tests and observe the module/import failures.
- [ ] Implement a JSON-serializable selector that consumes phase/validation reports, persists its state in checkpoints, writes selection JSON, and makes dynamic `best.pt` a copy of `best_budget.pt`.
- [ ] Require dynamic evaluation metadata to be feasible unless `ALLOW_BUDGET_FALLBACK=1`, and use best-budget checkpoint paths.
- [ ] Re-run selector/dry-run tests plus fixed/static smoke coverage.

### Task 4: Add non-forward diagnostics and integrate verification

**Files:**
- Modify: `training/trainer.py`
- Test: `tests/test_training_smoke.py`

- [ ] Extend the adaptive accumulator with min/max/p01/p50/p99 and stable clamped-logit moments; capture named parameter gradient norms after unscale and before clipping.
- [ ] Require the new fields in adaptive epoch/step diagnostics without modifying `AdaptiveOutput`.
- [ ] Run focused tests, then `python -m pytest -q`, CPU smoke, and the evaluation dry-run.
