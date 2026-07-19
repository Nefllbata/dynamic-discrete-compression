# CA-CFRVQ Budget and Phase Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train CA-CFRVQ through coarse, full, and budget-constrained dynamic phases while retaining fixed-VQ behavior.

**Architecture:** A pure `PhaseSchedule` maps global epochs to immutable phase state.  `losses/budget.py` computes differentiable gate losses and `metrics/token_metrics.py` computes observed hard-token diagnostics.  The existing trainer orchestrates these components and adds phase snapshots to additive checkpoint fields.

**Tech Stack:** Python 3.10+, PyTorch, PyYAML, pytest.

---

### Task 1: Define budget loss behavior with tests

**Files:**
- Create: `tests/test_budget.py`
- Create: `losses/budget.py`
- Modify: `losses/__init__.py`

- [ ] **Step 1: Write failing budget tests**

```python
def test_target_budget_is_zero_at_the_requested_rate() -> None:
    probabilities = torch.full((2, 1, 8, 8), 0.25, requires_grad=True)
    output = budget_terms(probabilities, target_rate=0.25, mode="target")
    assert output.budget_loss.item() == pytest.approx(0.0)

def test_budget_gradient_is_finite() -> None:
    probabilities = torch.full((1, 1, 8, 8), 0.7, requires_grad=True)
    budget_terms(probabilities, target_rate=0.25, mode="target").budget_loss.backward()
    assert torch.isfinite(probabilities.grad).all()
```

- [ ] **Step 2: Verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_budget.py -q`

Expected: import failure because `losses.budget` does not exist.

- [ ] **Step 3: Implement pure budget terms**

```python
@dataclass(frozen=True)
class BudgetLossOutput:
    budget_loss: torch.Tensor
    hardening_loss: torch.Tensor
    tv_loss: torch.Tensor
    soft_rate: torch.Tensor
    hard_rate: torch.Tensor

def budget_terms(
    gate_probs: torch.Tensor,
    *, target_rate: float | None,
    mode: str,
    lambda_rate: float | None = None,
) -> BudgetLossOutput:
    # Validate finite NCHW probabilities in [0, 1], compute mean p,
    # target squared error or lambda_rate * mean p, p*(1-p), and 2-D TV.
```

- [ ] **Step 4: Verify GREEN**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_budget.py -q`

Expected: all budget tests pass.

### Task 2: Define deterministic phase schedule with tests

**Files:**
- Create: `tests/test_phase_schedule.py`
- Create: `training/phase_schedule.py`
- Modify: `training/__init__.py`

- [ ] **Step 1: Write failing schedule tests**

```python
def test_schedule_selects_coarse_full_and_dynamic_modes() -> None:
    schedule = PhaseSchedule.from_config(_phase_train_config(), _target_budget_config())
    assert schedule.state_for_epoch(0).gate_mode == "coarse"
    assert schedule.state_for_epoch(8).gate_mode == "full"
    assert schedule.state_for_epoch(20).gate_mode == "dynamic"

def test_dynamic_ramp_has_exact_endpoints() -> None:
    assert schedule.state_for_epoch(20).target_rate_current == 1.0
    assert schedule.state_for_epoch(24).target_rate_current == pytest.approx(0.25)
```

- [ ] **Step 2: Verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_phase_schedule.py -q`

Expected: import failure because `training.phase_schedule` does not exist.

- [ ] **Step 3: Implement immutable state and validation**

```python
@dataclass(frozen=True)
class PhaseState:
    phase_name: str
    epoch_in_phase: int
    gate_mode: str
    target_rate_current: float | None
    lambda_budget_current: float

class PhaseSchedule:
    def state_for_epoch(self, epoch: int) -> PhaseState:
        # coarse -> full -> dynamic; validate nonnegative global epochs.
        # Dynamic index 0 is target=1/lambda=0 and index ramp-1 is final.
```

- [ ] **Step 4: Verify GREEN**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_phase_schedule.py -q`

Expected: phase, ramp, invalid-length, and config-conflict tests pass.

### Task 3: Add observed Token diagnostics

**Files:**
- Create: `metrics/token_metrics.py`
- Modify: `metrics/__init__.py`
- Modify: `tests/test_budget.py`

- [ ] **Step 1: Add failing observed-token test**

```python
def test_token_metrics_reports_hard_distribution_without_forcing_variance() -> None:
    metrics = token_metrics(
        torch.tensor([64, 192, 320]),
        torch.tensor([[[[0., 1.], [0., 1.]]]]),
        torch.full((1, 1, 2, 2), 0.5),
    )
    assert metrics["avg_tokens"] == pytest.approx(192.0)
    assert metrics["gate_probability_entropy"] == pytest.approx(math.log(2.0))
```

- [ ] **Step 2: Verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_budget.py -q`

Expected: import failure for `metrics.token_metrics`.

- [ ] **Step 3: Implement finite token and gate statistics**

```python
def token_metrics(token_count: torch.Tensor, group_mask: torch.Tensor, gate_probs: torch.Tensor) -> dict[str, torch.Tensor]:
    # Return soft/hard rates, mean/min/max/std/quantiles, all-zero/all-one
    # fractions, probability mean/std, and Bernoulli entropy.  Use hard masks
    # only for token statistics.
```

- [ ] **Step 4: Verify GREEN**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_budget.py -q`

Expected: all loss and token-diagnostic tests pass.

### Task 4: Integrate phases, losses, logs, and checkpoint state

**Files:**
- Modify: `training/trainer.py`
- Modify: `utils/checkpoint.py`
- Modify: `train.py`
- Modify: `tests/test_training_smoke.py`

- [ ] **Step 1: Add failing adaptive resume/log test**

```python
def test_adaptive_resume_continues_to_the_next_phase(tmp_path: Path) -> None:
    # Build a 1/1/1 phase config, interrupt after full, resume, and assert the
    # first resumed epoch is dynamic and its checkpoint retains phase fields.
```

- [ ] **Step 2: Verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py -k adaptive -q`

Expected: the new phase/log assertions fail because checkpoints lack phase data.

- [ ] **Step 3: Implement integration**

```python
phase_state = self.phase_schedule.state_for_epoch(epoch)
self._configure_phase_trainability(phase_state)
output = self._forward_model(images, phase_state)
terms = budget_terms(output.gate_probs, target_rate=phase_state.target_rate_current, ...)
total = reconstruction.total + output.commitment_loss + weighted_budget + weighted_hard + weighted_tv
```

Pass the five named phase values as additive fields to both last/best/debug
checkpoints.  For adaptive outputs, collect codebook dead fractions from each
quantizer's normalized EMA counts; fixed metrics and checkpoint behavior stay
unchanged.  Explicitly test finite `gate_probs` before losses and save a debug
checkpoint before raising on NaN.

- [ ] **Step 4: Verify GREEN**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py -k adaptive -q`

Expected: adaptive smoke, phase checkpoint, resume, and log-field tests pass.

### Task 5: Add target-rate configuration variants and complete verification

**Files:**
- Create: `configs/dynamic_cfrvq_r025.yaml`
- Modify: `configs/dynamic_cfrvq_r050.yaml`
- Create: `configs/dynamic_cfrvq_r075.yaml`
- Modify: `README.md`

- [ ] **Step 1: Configure all target variants**

```yaml
train:
  epochs: 40
  learning_rate: 0.0001
  phases:
    coarse_epochs: 8
    full_epochs: 12
    dynamic_epochs: 20
    dynamic_ramp_epochs: 5
budget:
  mode: target
  target_rate_final: 0.50
  lambda_budget_final: 10.0
  lambda_hard: 0.01
  lambda_tv: 0.0
```

Set only `target_rate_final` and output path differently for r025/r050/r075.

- [ ] **Step 2: Run targeted verification**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_budget.py tests/test_phase_schedule.py -q`

Expected: PASS.

- [ ] **Step 3: Run CPU dynamic smoke and inspect JSONL**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python train.py --config configs/dynamic_cfrvq_r050.yaml --smoke-test`

Expected: checkpoints and JSONL records contain phase, all requested losses,
rates, Token distribution, collapse fractions, gate statistics, and both
codebook metrics.

- [ ] **Step 4: Run complete regression**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest -q`

Expected: PASS with fixed-VQ and all adaptive tests green.
