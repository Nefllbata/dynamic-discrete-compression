# Experiment Pipeline v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Freeze the selected K-means-only fine-codebook path as the reproducible default for future experiments without changing model algorithms or training weights.

**Architecture:** Keep YAML files self-contained and use existing plain-dict config loading.  Add a checkpoint metadata adapter and validation CLI around the present checkpoint format, then make registry, docs, and tests consume the same explicit contract.

**Tech Stack:** Python 3.10+, PyYAML, PyTorch, pytest, Bash.

---

### Task 1: Freeze default configuration surfaces

**Files:**
- Create: `configs/common/model_cfrvq.yaml`
- Create: `configs/common/training.yaml`
- Create: `configs/common/inference_canonical.yaml`
- Create: `configs/pilot_tinyimagenet/shared.yaml`
- Create: `configs/pilot_target/README.md`
- Create: `configs/submission/README.md`
- Modify: `configs/shared_adaptive_pretrain.yaml`, `configs/dynamic_cfrvq_r025.yaml`, `configs/dynamic_cfrvq_r050.yaml`, `configs/dynamic_cfrvq_r075.yaml`, `configs/static_cfrvq_192.yaml`, `configs/static_cfrvq_200.yaml`
- Test: `tests/test_configs.py`

- [ ] Write tests asserting every production adaptive configuration has K=512, D=128, fine K-means initialization and disabled recycling.
- [ ] Run the focused test and confirm it fails before production configuration changes.
- [ ] Add self-contained default quantizer settings and common reference documents; do not introduce YAML inheritance.
- [ ] Run focused configuration tests and confirm they pass.

### Task 2: Add the checkpoint contract

**Files:**
- Create: `utils/checkpoint_contract.py`
- Modify: `utils/checkpoint.py`, `training/trainer.py`
- Create: `docs/checkpoint_contract.md`
- Test: `tests/test_checkpoint_contract.py`

- [ ] Write failing tests for required new-schema metadata, legacy compatibility, and checkpoint/config SHA validation.
- [ ] Run the new test module and confirm its expected failure.
- [ ] Implement deterministic metadata construction/validation and attach it to newly saved checkpoints while retaining legacy reads.
- [ ] Run checkpoint-contract tests and confirm they pass.

### Task 3: Add run-contract validation and registry

**Files:**
- Create: `scripts/validate_run_contract.py`
- Create: `experiments/registry.yaml`
- Test: `tests/test_run_contract.py`

- [ ] Write failing tests for train/calibrate/official-eval/encode/decode errors and registry statuses.
- [ ] Run the focused tests and confirm expected failures.
- [ ] Implement a read-only CLI which validates configuration, canonical requirements, and checkpoint provenance where applicable.
- [ ] Run focused tests and a real train-mode dry validation.

### Task 4: Documentation, ignores, and integration verification

**Files:**
- Modify: `README.md`, `SUBMISSION_CHECKLIST.md`, `.gitignore`
- Create: `docs/experiment_pipeline.md`
- Test: `tests/test_configs.py`, `tests/test_checkpoint_contract.py`, `tests/test_run_contract.py`

- [ ] Document K-means-only default, retained disabled recycling, pilot boundaries, canonical official metrics, checkpoint handling, and following-stage commands.
- [ ] Ensure generated plans/caches/outputs/checkpoints remain ignored.
- [ ] Run required focused and regression tests, `validate_run_contract.py`, and `git diff --check`.
- [ ] Create one release integration commit and tag `experiment-pipeline-v1` without pushing.
