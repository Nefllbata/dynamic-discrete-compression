# CA-CFRVQ Dynamic Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a CPU-testable, convolutional CA-CFRVQ model with four gate modes while preserving every fixed-VQ public interface.

**Architecture:** Reuse the 16-by-16 encoder and decoder, add a stride-two coarse head plus a learned nearest-neighbor coarse upsampler, and quantize coarse/base and fine/residual latents with independent EMA codebooks. A 8-by-8 convolutional gate controls four dense fine positions per group through a hard-forward sigmoid STE.

**Tech Stack:** Python 3.10+, PyTorch, existing EMA quantizer, pytest, PyYAML.

---

### Task 1: Gate and masked fine-quantizer contracts

**Files:**
- Create: `models/gating.py`
- Create: `quantizers/masked_ema_vq.py`
- Modify: `quantizers/__init__.py`
- Test: `tests/test_gate_modes.py`

- [ ] **Step 1: Write failing gate/mask tests**

```python
def test_dynamic_gate_has_binary_forward_values_and_gate_gradients() -> None:
    model = AdaptiveCFRVQ().train()
    output = model(torch.rand(2, 3, 128, 128), gate_mode="dynamic")
    assert set(output.group_mask.detach().unique().tolist()).issubset({0.0, 1.0})
    (output.reconstruction.mean() + output.commitment_loss).backward()
    assert torch.isfinite(model.gate.output.weight.grad).all()

def test_static_mask_requires_exact_binary_8_by_8_shape() -> None:
    model = AdaptiveCFRVQ()
    with pytest.raises(ValueError, match="static_mask"):
        model(torch.rand(1, 3, 128, 128), gate_mode="static")
```

- [ ] **Step 2: Run tests to verify red state**

Run: `python -m pytest tests/test_gate_modes.py -q`

Expected: import failure because `AdaptiveCFRVQ` and `models.gating` do not exist.

- [ ] **Step 3: Implement minimal gate and semantic fine quantizer**

```python
class GroupGate(nn.Module):
    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.output(self.activation(self.norm(self.conv(features))))
        probs = torch.sigmoid(logits / self.temperature)
        return logits, probs

class MaskedEMAVectorQuantizer(EMAVectorQuantizer):
    """Named fine-codebook variant retaining the inherited mask-aware API."""
```

Initialize the final bias with `logit(clamp(initial_rate, 1e-4, 1-1e-4))`,
validate positive temperature, and export the new quantizer without changing
`QuantizerOutput`.

- [ ] **Step 4: Run gate tests to verify green state**

Run: `python -m pytest tests/test_gate_modes.py -q`

Expected: gate/static validation tests pass; model-shape tests added in Task 2
may still be red.

### Task 2: Adaptive model, exact mask/token semantics, and output schema

**Files:**
- Create: `models/adaptive_cfrvq.py`
- Modify: `models/__init__.py`
- Test: `tests/test_adaptive_shapes.py`
- Test: `tests/test_gate_modes.py`

- [ ] **Step 1: Write failing output and mode tests**

```python
def test_adaptive_output_has_exact_coarse_and_dense_fine_shapes() -> None:
    output = AdaptiveCFRVQ()(torch.rand(2, 3, 128, 128), gate_mode="full")
    assert output.coarse_indices.shape == (2, 8, 8)
    assert output.fine_indices_dense.shape == (2, 16, 16)
    assert torch.equal(output.token_count, torch.full((2,), 320, dtype=torch.long))

@pytest.mark.parametrize(("mode", "expected"), [("coarse", 64), ("full", 320)])
def test_fixed_gate_modes_have_exact_token_counts(mode: str, expected: int) -> None:
    output = AdaptiveCFRVQ()(torch.rand(2, 3, 128, 128), gate_mode=mode)
    assert torch.equal(output.token_count, torch.full((2,), expected, dtype=torch.long))
```

- [ ] **Step 2: Run tests to verify red state**

Run: `python -m pytest tests/test_adaptive_shapes.py tests/test_gate_modes.py -q`

Expected: failure because the adaptive module is absent.

- [ ] **Step 3: Implement the exact tensor flow**

```python
z_f = self.encoder(x)                                      # [B,128,16,16]
z_c = self.coarse_head(z_f)                                # [B,128,8,8]
coarse = self.coarse_quantizer(z_c)
base = self.coarse_upsampler(coarse.quantized)              # [B,128,16,16]
residual = z_f - base
hard_groups, ste_groups, probs = self._resolve_groups(...)
fine = self.fine_quantizer(residual, mask=hard_groups.repeat_interleave(2, -2).repeat_interleave(2, -1))
z_q = base + expanded_ste_groups * fine.quantized
```

Use a `Conv3x3(stride=2)` coarse head and nearest-neighbor x2 plus `Conv3x3`
upsampler. Validate input, mode, threshold, and static masks. Build dense fine
indices with `masked_fill(~expanded_hard.bool(), -1)` only after quantization.
Return exactly the nine fields of `AdaptiveOutput`.

- [ ] **Step 4: Run model tests to verify green state**

Run: `python -m pytest tests/test_adaptive_shapes.py tests/test_gate_modes.py -q`

Expected: all four mode, shape, checkerboard, backward, and EMA tests pass.

### Task 3: Registry, trainer, and checkpoint compatibility

**Files:**
- Modify: `train.py`
- Modify: `training/trainer.py`
- Modify: `utils/checkpoint.py`
- Create: `configs/dynamic_cfrvq_r050.yaml`
- Test: `tests/test_adaptive_shapes.py`
- Test: `tests/test_training_smoke.py`

- [ ] **Step 1: Write failing integration tests**

```python
def test_build_model_constructs_dynamic_cfrvq_from_config() -> None:
    config = load_config("configs/dynamic_cfrvq_r050.yaml")
    assert isinstance(build_model(config), AdaptiveCFRVQ)

def test_adaptive_cpu_smoke_training_writes_last_checkpoint(tmp_path: Path) -> None:
    config = tiny_manifest_config(tmp_path, model_name="adaptive_cfrvq")
    result = run_training(config, smoke_test=True, device="cpu")
    assert result.last_checkpoint.is_file()
```

- [ ] **Step 2: Run tests to verify red state**

Run: `python -m pytest tests/test_adaptive_shapes.py tests/test_training_smoke.py -q`

Expected: failure because the fixed-only model registry/trainer rejects the new
model or output schema.

- [ ] **Step 3: Implement narrow polymorphic adapters**

`build_model` selects `fixed_vq` or `adaptive_cfrvq` and fully validates both
model sections. The trainer accepts either concrete model, forwards adaptive
gate mode/threshold/static mask configuration, and adapts adaptive
perplexity to `(coarse + fine) / 2`. Keep unavailable code-usage metrics null
rather than inventing them. Extend checkpoint model compatibility by selecting
the correct required field list from `model.name`; retain every existing
top-level checkpoint field unchanged.

- [ ] **Step 4: Add dynamic YAML and run smoke tests**

Run: `python train.py --config configs/dynamic_cfrvq_r050.yaml --smoke-test`

Expected: with local manifests configured, smoke training finishes and writes
the standard `last.pt`, `best.pt`, JSONL logs, and reconstruction grid.

### Task 4: Regression and packaging verification

**Files:**
- Verify: `tests/test_shapes.py`
- Verify: `tests/test_quantizer.py`
- Verify: `tests/test_training_smoke.py`
- Verify: `pyproject.toml`

- [ ] **Step 1: Run focused dynamic tests**

Run: `python -m pytest tests/test_adaptive_shapes.py tests/test_gate_modes.py -q`

Expected: all focused dynamic tests pass on CPU.

- [ ] **Step 2: Run the full suite**

Run: `python -m pytest -q`

Expected: fixed VQ, quantizer, dataset, training, and adaptive tests all pass.

- [ ] **Step 3: Build an isolated wheel and import packages**

Run: `python -m pip wheel --no-deps --no-build-isolation .`

Expected: the wheel contains `models` and `quantizers` exports for both fixed
and adaptive models, while all existing modules remain importable.

## Self-review

- Scope coverage: Tasks 1–2 implement every required dynamic algorithm and
  gate mode; Task 3 covers registry/trainer/checkpoint integration; Task 4
  validates fixed-model regression and packaging.
- No placeholders: all task steps name the exact production files, test files,
  test commands, output contracts, and failure conditions.
- Type consistency: `AdaptiveOutput`, `AdaptiveCFRVQ`, and
  `MaskedEMAVectorQuantizer` are named consistently across implementation and
  tests; the fixed interfaces are only consumed, not renamed or altered.
