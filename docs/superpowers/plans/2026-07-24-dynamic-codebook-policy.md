# Dynamic Codebook Policy Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add three controlled dynamic fine-codebook update policies, select one on Tiny-ImageNet validation data, then audit only the selected dynamic/static branch on test data.

**Architecture:** Keep the frozen `AdaptiveOutput` and TokenPacket contracts intact.  Split fine VQ's existing mask semantics into an additive EMA-update mask and an explicit update switch, while preserving `forward(z, mask=None)` behavior.  The pilot runner uses one verified K-means shared-full parent checkpoint; the audit performs all selection decisions from validation artifacts before it permits static training or test evaluation.

**Tech Stack:** Python 3.10, PyTorch, PyYAML, JSON/CSV, existing canonical inference and allocation-audit utilities.

---

### Task 1: Define and test the update-policy boundary

**Files:**

- Create: `tests/test_dynamic_codebook_policy.py`
- Modify: `quantizers/ema_vq.py`
- Modify: `models/adaptive_cfrvq.py`
- Modify: `train.py`

- [ ] **Step 1: Write failing policy tests**

```python
def test_all_candidate_ema_updates_all_positions_but_commitment_is_selected_only() -> None:
    quantizer = EMAVectorQuantizer(codebook_size=4, embedding_dim=2, decay=0.0)
    quantizer.train()
    selected = torch.tensor([[[[1, 0], [0, 0]]]], dtype=torch.bool)
    result = quantizer(z, mask=selected, ema_mask=None)
    assert int(quantizer.ema_cluster_size.sum()) == 4
    assert result.commitment_loss == selected_commitment

def test_frozen_fine_does_not_mutate_ema_or_embedding() -> None:
    model = AdaptiveCFRVQ(fine_dynamic_update_policy="frozen_fine")
    before = clone_fine_state(model)
    model.train()(images, gate_mode="dynamic")
    assert_same_fine_state(before, model)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_dynamic_codebook_policy.py -q`

Expected: FAIL because `ema_mask`, `update_ema`, and the policy constructor do not exist.

- [ ] **Step 3: Add minimal mask/update separation**

```python
def forward(self, z, mask=None, *, ema_mask=None, update_ema=True):
    statistics_mask = _normalise_mask(mask, shape, z.device)
    update_mask = _normalise_mask(ema_mask, shape, z.device) if ema_mask is not None else statistics_mask
    # commitment/usage use statistics_mask; EMA uses update_mask only if update_ema.
```

`AdaptiveCFRVQ` validates `selected_ema|all_candidate_ema|frozen_fine`; dynamic/static training passes selected/all/frozen update instructions, while all legacy callers preserve selected-mask behavior.

- [ ] **Step 4: Run policy tests and focused regressions**

Run: `python -m pytest tests/test_dynamic_codebook_policy.py tests/test_quantizer.py tests/test_adaptive_shapes.py -q`

Expected: PASS.

### Task 2: Add reproducible pilot configurations and guarded runner

**Files:**

- Create: `configs/pilot_dynamic_codebook/selected_ema.yaml`
- Create: `configs/pilot_dynamic_codebook/all_candidate_ema.yaml`
- Create: `configs/pilot_dynamic_codebook/frozen_fine.yaml`
- Create: `configs/pilot_dynamic_codebook/static_192.yaml`
- Create: `configs/pilot_dynamic_codebook/static_200.yaml`
- Create: `scripts/run_dynamic_codebook_pilot.sh`
- Modify: `training/trainer.py`

- [ ] **Step 1: Write configuration/runner assertions**

```python
def test_dynamic_policy_configs_only_differ_by_policy() -> None:
    policies = [load_config(path) for path in policy_paths]
    assert {cfg["quantizer"]["fine"]["dynamic_update_policy"] for cfg in policies} == expected
    assert all(cfg["quantizer"]["fine"]["recycling"]["enabled"] is False for cfg in policies)
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_dynamic_codebook_policy.py -q`

Expected: FAIL because pilot configs and runner do not exist.

- [ ] **Step 3: Implement fixed pilot controls**

Each dynamic config specifies 8 dynamic epochs, a two-epoch ramp, target 0.5, `lambda_hard: 0.01`, reinitializes the gate, and has recycling disabled.  The runner verifies the parent selection JSON, checkpoint SHA, and initial-centre semantic hash before it branches training.  It writes fresh output only.

- [ ] **Step 4: Run dry-run/config test**

Run: `DRY_RUN=1 DATA_ROOT=/tmp MANIFEST_DIR=/tmp SHARED_CHECKPOINT=/tmp/shared.pt OUTPUT_ROOT=/tmp/pilot_dynamic_codebook DEVICE=cpu bash scripts/run_dynamic_codebook_pilot.sh`

Expected: the script prints commands and returns a clear missing-input error only before dry-run shortcut if required configuration checks cannot be performed.

### Task 3: Implement validation-only audit and policy selection

**Files:**

- Create: `audit_dynamic_codebook_pilot.py`
- Modify: `scripts/run_dynamic_codebook_pilot.sh`
- Test: `tests/test_dynamic_codebook_policy.py`

- [ ] **Step 1: Write selection tests**

```python
def test_policy_selection_prefers_lowest_mse_after_all_constraints() -> None:
    selection = select_dynamic_policy(rows, shared_full=shared)
    assert selection["selected_policy"] == "frozen_fine"

def test_policy_selection_rejects_retention_failure() -> None:
    assert select_dynamic_policy(rows, shared_full=shared)["selected_policy"] is None
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest tests/test_dynamic_codebook_policy.py -q`

Expected: FAIL because the selection function does not exist.

- [ ] **Step 3: Implement audit**

Use canonical validation calibration and packet decode metrics, existing equal-count allocation controls, and whole-dataset assignment aggregation.  Persist `dynamic_policy_selection.json`; only a `pass` selection lets the shell runner train the matching static policies.  Selection inputs never read test artifacts.

- [ ] **Step 4: Run unit tests**

Run: `python -m pytest tests/test_dynamic_codebook_policy.py -q`

Expected: PASS.

### Task 4: Run controlled Tiny-ImageNet pilot and audit

**Files:**

- Modify: `scripts/run_dynamic_codebook_pilot.sh`
- Modify: `audit_dynamic_codebook_pilot.py`

- [ ] **Step 1: Run source and regression verification**

Run: `python -m pytest tests/test_dynamic_codebook_policy.py tests/test_codebook_initialization.py tests/test_codebook_resume.py tests/test_quantizer.py tests/test_canonical_inference.py tests/test_codec_roundtrip.py tests/test_allocation_controls.py -q`

Expected: PASS.

- [ ] **Step 2: Run the real pilot**

```bash
DATA_ROOT=<Tiny-ImageNet> MANIFEST_DIR=<pilot manifests> \
SHARED_CHECKPOINT=<selected kmeans-only shared full> \
OUTPUT_ROOT=/data5/lll_sh/outputs/pilot_dynamic_codebook \
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
bash scripts/run_dynamic_codebook_pilot.sh
```

Expected: three controlled dynamic runs, validation selection, selected-policy static runs, and one final test audit without any training on test data.

- [ ] **Step 3: Verify frozen contracts and repository hygiene**

Run: `git diff --check && git status --short && git ls-files 'outputs/**' '*.pt' '*.pth'`

Expected: no artifact tracked; only source/config/documentation changes staged for review.

