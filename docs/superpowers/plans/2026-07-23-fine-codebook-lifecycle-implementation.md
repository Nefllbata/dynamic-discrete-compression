# Fine Codebook Lifecycle Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Seed the fine residual codebook from deterministic coarse-path residuals and recycle only a bounded number of genuinely dead codes during full training.

**Architecture:** Keep `EMAVectorQuantizer` as the sole owner of frozen lookup and EMA buffers.  Put sampling/k-means in a separate module, phase orchestration in the trainer, and pilot comparison in a standalone audit so canonical inference and TokenPacket remain unchanged.

**Tech Stack:** Python 3.10+, PyTorch, PyYAML, pytest, matplotlib.

---

### Task 1: Quantizer lifecycle state and k-means primitives

**Files:**
- Create: `quantizers/codebook_initialization.py`
- Modify: `quantizers/ema_vq.py`, `quantizers/__init__.py`
- Test: `tests/test_codebook_initialization.py`

- [ ] Write failing tests for chunked/reproducible k-means, finite empty reseeding, and EMA centre-state consistency.
- [ ] Run the targeted tests and observe import/attribute failures.
- [ ] Implement chunked squared-distance k-means++ and the explicit EMA initialization method.
- [ ] Re-run targeted tests, then commit only source/tests.

### Task 2: Deterministic train-only initialization loader

**Files:**
- Create: `datasets/codebook_init_loader.py`
- Modify: `datasets/__init__.py`
- Test: `tests/test_codebook_init_loader.py`

- [ ] Write failing manifest fixture tests for train-only deterministic order and evaluation transforms.
- [ ] Implement deterministic record ordering and a zero-worker manifest dataset loader.
- [ ] Run targeted tests and commit source/tests.

### Task 3: Phase-bound initialization and recycling

**Files:**
- Modify: `training/trainer.py`, `utils/checkpoint.py`, `utils/config.py`
- Test: `tests/test_codebook_recycling.py`, `tests/test_codebook_resume.py`

- [ ] Write failing tests for one-shot coarse-to-full initialization, old checkpoint migration, full-only capped recycling, and no recycling in eval.
- [ ] Implement lifecycle metadata, coarse/full transition checkpoints and trainer-only recycling calls after optimizer steps.
- [ ] Run tests and commit source/tests.

### Task 4: Controlled configurations and pilot audit

**Files:**
- Create: `configs/pilot_codebook/coarse_shared.yaml`, `configs/pilot_codebook/full_random.yaml`, `configs/pilot_codebook/full_kmeans.yaml`, `configs/pilot_codebook/full_kmeans_recycle.yaml`, `scripts/run_codebook_pilot.sh`, `audit_codebook_variants.py`
- Test: targeted configuration validation via pytest.

- [ ] Add explicit, minimal-difference full variants and scripts that refuse overwrite, train no gate, use validation selection only, and write auditable JSON/CSV.
- [ ] Implement aggregate code usage comparison and the prescribed selection rules.
- [ ] Run unit/regression tests, then optionally run the real pilot only after source tests pass.
