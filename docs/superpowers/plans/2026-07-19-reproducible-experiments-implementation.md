# Reproducible Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add explicit experiment YAMLs, safe reusable shell orchestration, and model-compatible shared-pretrain branching without running long experiments.

**Architecture:** Configurations remain complete plain YAML files. The trainer gains only fresh model initialization and static-stage support needed by the experiment strategy. Shell scripts load/print resolved configs, pass path overrides, and use a shared dry-run-safe helper.

**Tech Stack:** Python 3.10+, PyYAML, existing PyTorch trainer, Bash, pytest.

---

### Task 1: Write configuration and dry-run failures

**Files:**
- Create: `tests/test_configs.py`
- Create: `tests/test_experiment_dry_run.py`
- Modify: `tests/test_config.py`

- [ ] **Step 1: Add tests that load every experiment YAML and assert explicit experiment, phase, budget, and side-bit fields**

```python
def test_experiment_configs_have_unique_names_and_explicit_token_costs() -> None:
    configs = [load_config(str(path)) for path in CONFIG_PATHS]
    assert len({config["experiment"]["name"] for config in configs}) == len(configs)
    assert all(config["project"]["output_dir"] == f"outputs/{config['experiment']['name']}" for config in configs)
    assert load_config("configs/dynamic_cfrvq_r050.yaml")["tokenization"]["side_bits"] == 64
    assert load_config("configs/static_cfrvq_192.yaml")["tokenization"]["side_bits"] == 0
```

- [ ] **Step 2: Add subprocess tests that give every script a temporary manifest directory and assert `DRY_RUN=1` returns zero without creating output roots**

```python
completed = subprocess.run(["bash", str(script)], cwd=ROOT, env=env, text=True, capture_output=True)
assert completed.returncode == 0, completed.stderr
assert "DRY_RUN" in completed.stdout
assert not output_root.exists()
```

- [ ] **Step 3: Run new tests and verify they fail because scripts/config fields are absent**

Run: `python -m pytest tests/test_configs.py tests/test_experiment_dry_run.py -q`
Expected: collection or assertion failures naming absent experiment artifacts.

### Task 2: Add full explicit configurations and experiment matrix

**Files:**
- Modify: `configs/base.yaml`
- Modify: `configs/fixed_vq.yaml`
- Modify: `configs/dynamic_cfrvq_r025.yaml`
- Modify: `configs/dynamic_cfrvq_r050.yaml`
- Modify: `configs/dynamic_cfrvq_r075.yaml`
- Modify: `configs/static_cfrvq_192.yaml`
- Modify: `configs/static_cfrvq_200.yaml`
- Create: `configs/ablations/lambda_budget_2.yaml`
- Create: `configs/ablations/lambda_budget_10.yaml`
- Create: `configs/ablations/lambda_budget_50.yaml`
- Create: `experiments/manifest.yaml`

- [ ] **Step 1: Add `experiment.name`, matching default output paths, visible phase/budget controls, and `tokenization.side_bits` to all runnable configurations**

```yaml
experiment:
  name: dynamic_cfrvq_r050
  description: "CA-CFRVQ dynamic branch targeting rho=0.50."
  comparison_group: dynamic_rates
tokenization:
  side_bits: 64
```

- [ ] **Step 2: Add static `fixed_refinement_groups` and create three r050-compatible lambda sweep YAMLs that differ only in identity, output path, and lambda**

```yaml
tokenization:
  fixed_refinement_groups: 32
  side_bits: 0
```

- [ ] **Step 3: Create a no-metrics experiment manifest for fixed, shared pretrain, dynamic branches, static branches, endpoints, and ablations**

```yaml
experiments:
  - id: dynamic_r050
    initialization: "weights_only: outputs/shared_adaptive_pretrain/checkpoints/shared_pretrain.pt"
    expected_gate_mode: dynamic
    status: not_run
```

- [ ] **Step 4: Re-run config tests**

Run: `python -m pytest tests/test_configs.py -q`
Expected: config matrix tests pass.

### Task 3: Support shared initialization, static stage, and resolved config snapshots

**Files:**
- Modify: `train.py`
- Modify: `training/trainer.py`
- Modify: `training/phase_schedule.py`
- Modify: `utils/config.py`
- Test: `tests/test_experiment_dry_run.py`

- [ ] **Step 1: Add failing unit coverage for zero dynamic pretrain schedules, static adaptive stages, and `--init-checkpoint` loading weights without restoring optimizer/epoch state**

```python
schedule = PhaseSchedule.from_config(
    {"epochs": 20, "phases": {"coarse_epochs": 8, "full_epochs": 12, "dynamic_epochs": 0, "dynamic_ramp_epochs": 0}},
    TARGET_BUDGET,
)
assert schedule.state_for_epoch(19).gate_mode == "full"
```

- [ ] **Step 2: Allow zero dynamic epochs only with zero ramp, derive static masks from deterministic static rate, and create static phase states with no budget loss**

```python
if static_mode:
    return PhaseState("static", epoch, "static", None, 0.0)
```

- [ ] **Step 3: Add `--init-checkpoint`, validate frozen model compatibility, load only model state, and write `resolved_config.yaml` after safe output-directory preparation**

```python
if init_checkpoint_path is not None:
    validate_checkpoint_compatibility(checkpoint["config"], self.config)
    self.model.load_state_dict(checkpoint["model"], strict=True)
```

- [ ] **Step 4: Run focused training/config tests**

Run: `python -m pytest tests/test_phase_schedule.py tests/test_training_smoke.py tests/test_experiment_dry_run.py -q`
Expected: initialization/static/snapshot coverage passes.

### Task 4: Add portable shell entry points

**Files:**
- Create: `scripts/common.sh`
- Create: `scripts/print_config.py`
- Create: `scripts/smoke_fixture.py`
- Create: `scripts/smoke_test.sh`
- Create: `scripts/train_fixed.sh`
- Create: `scripts/train_dynamic.sh`
- Create: `scripts/run_budget_sweep.sh`
- Create: `scripts/evaluate_all.sh`
- Create: `scripts/render_all_figures.sh`
- Test: `tests/test_experiment_dry_run.py`

- [ ] **Step 1: Implement a shared Bash helper with `set -euo pipefail`, path/config/manifest checks, quoted `run_command`, and no-execution `DRY_RUN=1` behavior**

```bash
run_command() {
  printf '+ '; printf '%q ' "$@"; printf '\n'
  if [[ "${DRY_RUN:-0}" != "1" ]]; then "$@"; fi
}
```

- [ ] **Step 2: Implement fixed, dynamic shared-pretrain/branch, and lambda-sweep scripts using only config overrides for portable paths and no output deletion**

```bash
run_training "$config" "$output_dir" --init-checkpoint "$shared"
```

- [ ] **Step 3: Implement evaluation/render scripts with validation calibration before dynamic test, static/fixed/endpoints, analysis, and visualization calls**

```bash
run_command "$PYTHON" evaluate.py --config "$config" --checkpoint "$checkpoint" --split val --calibrate-threshold --output-dir "$val_dir" "${overrides[@]}"
```

- [ ] **Step 4: Implement a temporary three-class smoke fixture and run all project stages with two batches per stage**

```bash
run_command "$PYTHON" train.py --config configs/fixed_vq.yaml --smoke-test train.epochs=1 data.num_workers=0
```

- [ ] **Step 5: Re-run dry-run tests**

Run: `python -m pytest tests/test_experiment_dry_run.py -q`
Expected: each required shell script exits zero in dry-run mode.

### Task 5: Document and verify

**Files:**
- Modify: `README.md`
- Test: all tests

- [ ] **Step 1: Document environment variables, branch matrix, dry-run commands, output layout, and explicit non-results status**

```bash
DRY_RUN=1 DATA_ROOT=/data/images MANIFEST_DIR=/data/manifests OUTPUT_ROOT=outputs scripts/train_dynamic.sh
```

- [ ] **Step 2: Run scripts in dry-run mode and run the full suite**

Run: `DRY_RUN=1 MANIFEST_DIR=/tmp/manifests scripts/train_dynamic.sh && python -m pytest -q`
Expected: dry-run emits commands without training; all tests pass.
