# Canonical Inference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Provide deterministic canonical adaptive inference, provenance-checked threshold calibration, official packet-based evaluation, and a reproducible pilot re-audit.

**Architecture:** A small `inference` package owns numeric profiles and complete one-image encoding. `compression.provenance` owns semantic packet/record hashes. Existing CLI code delegates to these boundaries, while audit tooling compares the four numerical modes without touching checkpoints.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, PyYAML, existing CA-CFRVQ codec/evaluator.

---

### Task 1: Profile contracts and backend restoration

**Files:** Create `inference/__init__.py`, `inference/profile.py`; test `tests/test_inference_profile.py`; modify `utils/config.py` and dynamic YAMLs.

- [ ] Write failing tests for canonical fields, invalid canonical microbatch, AMP/TF32 disabling, CUDA workspace enforcement, and exception-safe state restoration.
- [ ] Implement immutable profiles, config validation, CUDA precision compatibility selection, and the restoring inference context.
- [ ] Run the profile tests on CPU and targeted CUDA tests.

### Task 2: Canonical packets and semantic provenance

**Files:** Create `inference/canonical.py`, `compression/provenance.py`; test `tests/test_canonical_inference.py`, `tests/test_packet_semantic_hash.py`.

- [ ] Write failing tests for external-batch invariance, order, EMA immutability, checkpoint immutability, and semantic-hash field sensitivity.
- [ ] Implement B=1 complete encoding and canonical gate records; implement packet and token-set semantic hashes.
- [ ] Run CPU tests and GPU batch-size tests.

### Task 3: Schema-v2 threshold calibration and CLIs

**Files:** Modify `metrics/token_metrics.py`, `evaluate.py`, `encode.py`; test `tests/test_threshold_provenance.py` and extend evaluation tests.

- [ ] Write failing schema-v2/legacy/official-mode tests.
- [ ] Add canonical score aggregation, provenance checks, encode manifests, packet-first official metrics, and CLI arguments.
- [ ] Run targeted tests plus codec/evaluation regressions.

### Task 4: Determinism ablation and fresh-process re-audit

**Files:** Create `audit_inference_determinism.py`, `scripts/run_canonical_reaudit.sh`; modify existing audit scripts and docs.

- [ ] Implement inference-state stage capture and B=1/8/32 comparisons for all requested modes.
- [ ] Implement two-process calibration/encode comparison and canonical packet-based pilot outputs without overwriting prior audits.
- [ ] Run the real GPU re-audit and inspect exact hashes, quality, budget, allocation, and immutable checkpoint evidence.

### Task 5: Documentation and integration verification

**Files:** Modify `README.md`, create `docs/canonical_inference.md`; all new/affected tests.

- [ ] Document canonical/fast boundaries and throughput cost.
- [ ] Run specified CPU regressions, targeted CUDA tests, `git diff --check`, and source-only staging inspection.
- [ ] Commit canonical inference implementation without pushing.
