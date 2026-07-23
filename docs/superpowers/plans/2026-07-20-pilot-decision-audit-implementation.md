# Pilot Decision Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a read-only, reproducible pilot decision audit that selects exactly one next experimental branch.

**Architecture:** Keep allocation, score-stability, and codebook-lifecycle calculations as pure/testable modules.  A thin top-level orchestrator discovers immutable artifacts, invokes these modules under inference-only guards, writes fresh audit artifacts, and applies the documented decision precedence.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, CSV/JSON, existing `evaluate.py`, checkpoint and manifest utilities.

---

### Task 1: Pure allocation controls and paired statistics

**Files:**
- Create: `evaluate_allocation.py`
- Test: `tests/test_allocation_controls.py`

- [ ] **Step 1: Write failing tests** for cardinality-preserving top/bottom/random/shift/swap masks, receiver-local code selection, latent gain, and deterministic paired bootstrap.
- [ ] **Step 2: Run the test file** and verify import/function failures.
- [ ] **Step 3: Implement** typed mask builders, receiver-local latent composition, 2,000-draw bootstrap, and allocation result records without model-state mutation.
- [ ] **Step 4: Run the test file** and verify all pass.

### Task 2: Gate stability calculations

**Files:**
- Create: `audit_gate_stability.py`
- Test: `tests/test_gate_stability.py`

- [ ] **Step 1: Write failing tests** for fixed-order batches, FP32 mask agreement summaries, exact bootstrap calibration, score margin reporting, and score-compression/operational-collapse separation.
- [ ] **Step 2: Run the test file** and verify failures are due to missing behavior.
- [ ] **Step 3: Implement** read-only score collection, threshold bootstrap, FP32/AMP diagnostics, and JSON-ready reports.
- [ ] **Step 4: Run the test file** and verify all pass.

### Task 3: Dataset-level codebook lifecycle analysis

**Files:**
- Create: `audit_codebook_lifecycle.py`
- Test: `tests/test_codebook_lifecycle.py`

- [ ] **Step 1: Write failing tests** for aggregate perplexity, zero-count versus EMA dead fractions, concentration metrics, Gini, and raw-evidence lifecycle classification.
- [ ] **Step 2: Run the test file** and verify failures are expected.
- [ ] **Step 3: Implement** integer assignment accumulation and read-only full/dynamic/static collection helpers.
- [ ] **Step 4: Run the test file** and verify all pass.

### Task 4: Orchestration, artifact provenance, and decision

**Files:**
- Create: `audit_pilot.py`
- Create: `scripts/run_pilot_decision_audit.sh`
- Create: `docs/pilot_decision_audit.md`
- Modify: `README.md`

- [ ] **Step 1: Add failing decision-rule and no-overwrite/state-immutability tests** to the three audit test files.
- [ ] **Step 2: Implement** checkpoint discovery, frozen metadata, current-code evaluator calls, strict pair checks, codec assertions, decision precedence, shell validation, and documentation.
- [ ] **Step 3: Run the three audit test files** and verify all pass.
- [ ] **Step 4: Run the shell audit on the actual pilot roots** and inspect `decision.json` rather than modifying any weights.

### Task 5: Final verification

**Files:**
- Verify: all created audit files and existing codec tests

- [ ] **Step 1: Run** `python -m pytest tests/test_allocation_controls.py tests/test_gate_stability.py tests/test_codebook_lifecycle.py -q`.
- [ ] **Step 2: Run** the documented shell audit with GPU and record command/exit code.
- [ ] **Step 3: Verify** checkpoint SHA256 and EMA snapshots are unchanged, artifacts are new, and the decision contains exactly one recommended next prompt.
