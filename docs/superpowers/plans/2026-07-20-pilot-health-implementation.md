# Pilot Health Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add reproducible real-image pilot orchestration and a read-only health inspector.

**Architecture:** Pilot YAML files are explicit copies of their production counterparts with bounded data and epoch settings.  A shell runner composes the existing manifest, training, evaluation, codec, and analysis CLIs.  A separate Python inspector derives a deterministic status only from artifacts.

**Tech Stack:** Python 3.10+, PyYAML, NumPy, matplotlib, PyTorch CSV/JSON artifacts, bash.

---

### Task 1: Pilot configs and runner safety

**Files:**
- Create: `configs/pilot/fixed_vq.yaml`
- Create: `configs/pilot/shared_adaptive_pretrain.yaml`
- Create: `configs/pilot/dynamic_cfrvq_r050.yaml`
- Create: `configs/pilot/static_cfrvq_192.yaml`
- Create: `scripts/run_pilot.sh`

- [ ] Write a dry-run/unit test that requires all four pilot configs and rejects an unset `DATA_ROOT`.
- [ ] Set data caps to 20 classes and 100/20/20 images per class, seed 42, image size 128, and exact fixed/adaptive model geometry.
- [ ] Make the runner validate all environment variables and input paths before creating manifests or commands.
- [ ] Run the config test and `DRY_RUN=1` runner check.

### Task 2: Artifact inspector

**Files:**
- Create: `scripts/inspect_pilot.py`
- Create: `tests/test_pilot_inspector.py`

- [ ] Write tests with an artifact fixture that asserts full endpoint failure and budget-selection validation.
- [ ] Implement strict JSON/CSV/manifest/packet readers plus finite-number checks.
- [ ] Implement fixed thresholds, health JSON/CSV/text, and four Agg matplotlib plots.
- [ ] Run the focused inspector tests.

### Task 3: Integration verification

**Files:**
- Modify: `README.md`

- [ ] Document the required environment variables and explicit no-data failure behavior.
- [ ] Run pilot config tests, inspector tests, shell syntax checks, full pytest, and CPU preflight.
- [ ] When the user supplies valid local paths, run the actual pilot once; otherwise report the data-path blocker without starting training.
