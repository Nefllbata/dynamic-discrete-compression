# Fixed VQ Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train, validate, resume, and evaluate the existing fixed VQ-VAE with reproducible JSONL logs and checkpoints.

**Architecture:** Keep `train.py` as the CLI/model-registry boundary and put the training loop in `training/trainer.py`.  Put reconstruction loss, batch/image metrics, checkpoint serialization, and logging in separate focused modules; `evaluate.py` reuses the same registry, metric, and checkpoint contracts in evaluation mode.

**Tech Stack:** Python 3.10+, PyTorch, torchvision, PyYAML, Pillow, pytest, and `pytorch-msssim`.

---

### Task 1: Configure the fixed training surface and model registry

**Files:**
- Create: `train.py`
- Modify: `configs/fixed_vq.yaml`
- Modify: `requirements.txt`
- Modify: `pyproject.toml`
- Create: `tests/test_training_smoke.py`

- [ ] **Step 1: Write the failing registry/config test**

```python
def test_build_model_supports_only_fixed_vq() -> None:
    from train import build_model

    config = _tiny_config(tmp_path)
    assert isinstance(build_model(config), FixedVQVAE)
    config["model"]["name"] = "adaptive_cfrvq"
    with pytest.raises(ValueError, match="model.name"):
        build_model(config)
```

- [ ] **Step 2: Run the test and verify the expected RED state**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py::test_build_model_supports_only_fixed_vq -q`

Expected: FAIL because `train.build_model` does not yet exist.

- [ ] **Step 3: Add the minimal fixed-model registry and complete config**

```python
def build_model(config: Mapping[str, Any]) -> FixedVQVAE:
    model_config = _mapping(config, "model")
    name = model_config.get("name")
    if name != "fixed_vq":
        raise ValueError(f"Unsupported model.name {name!r}; supported: fixed_vq")
    return FixedVQVAE(
        embedding_dim=_positive_int(model_config, "embedding_dim"),
        codebook_size=_positive_int(model_config, "codebook_size"),
        ema_decay=_finite_float(model_config, "ema_decay"),
        commitment_beta=_positive_float(model_config, "commitment_beta"),
        dead_code_threshold=_nonnegative_float(model_config, "dead_code_threshold"),
    )
```

Add the declared `pytorch-msssim` dependency.  Add fixed training defaults for
epochs, AdamW, warmup/cosine, AMP, accumulation, clipping, logging, loss, metric,
and reconstruction limits; set `project.output_dir` to `outputs/fixed_vq`.

- [ ] **Step 4: Run the registry test and configuration test**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py::test_build_model_supports_only_fixed_vq tests/test_shapes.py -q`

Expected: PASS while existing VQ output contracts remain unchanged.

### Task 2: Add reconstruction loss and image metrics

**Files:**
- Create: `losses/__init__.py`
- Create: `losses/reconstruction.py`
- Create: `metrics/__init__.py`
- Create: `metrics/image_metrics.py`
- Modify: `tests/test_training_smoke.py`

- [ ] **Step 1: Write failing loss and metric tests**

```python
def test_reconstruction_loss_zero_ssim_weight_never_imports_ssim(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "pytorch_msssim", None)
    result = reconstruction_loss(torch.zeros(1, 3, 8, 8), torch.ones(1, 3, 8, 8), 0.0)
    assert result.l1.item() == pytest.approx(1.0)
    assert result.total.item() == pytest.approx(1.0)

def test_image_metrics_report_psnr_ssim_and_fixed_token_count() -> None:
    metrics = image_metrics(torch.zeros(2, 3, 128, 128), torch.ones(2, 3, 128, 128))
    assert metrics.mse.shape == (2,)
    assert metrics.psnr.shape == (2,)
    assert metrics.ssim.shape == (2,)
    assert torch.equal(metrics.token_count, torch.full((2,), 256))
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py -k 'reconstruction_loss or image_metrics' -q`

Expected: FAIL because the loss and metric modules do not exist.

- [ ] **Step 3: Implement lazy SSIM loss and reusable metrics**

Implement a typed `ReconstructionLossOutput` containing `total`, `l1`, `mse`, and
`ssim`; validate matching floating NCHW tensors in `[0, 1]`.  Import
`pytorch_msssim.ssim` inside the nonzero-SSIM path only.  Implement per-image
MSE/PSNR/SSIM, batch aggregation helpers, normalized-usage dead-code fraction,
and the constant 256 token count.

- [ ] **Step 4: Run the focused tests**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py -k 'reconstruction_loss or image_metrics' -q`

Expected: PASS.

### Task 3: Add checkpoint and JSONL/reconstruction utilities

**Files:**
- Create: `utils/checkpoint.py`
- Create: `utils/logging.py`
- Modify: `tests/test_training_smoke.py`

- [ ] **Step 1: Write failing persistence and logger tests**

```python
def test_checkpoint_round_trip_contains_required_state(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "last.pt"
    save_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler,
                    epoch=0, global_step=1, config=config, best_metric=2.0)
    state = load_checkpoint(checkpoint_path, map_location="cpu")
    assert {"model", "optimizer", "scheduler", "scaler", "epoch", "global_step",
            "config", "best_metric", "rng_state"} <= state.keys()

def test_jsonl_logger_appends_one_object_per_line(tmp_path: Path) -> None:
    logger = JsonlLogger(tmp_path / "logs" / "train.jsonl")
    logger.write({"global_step": 1, "total": 0.5})
    assert json.loads((tmp_path / "logs" / "train.jsonl").read_text()) == {
        "global_step": 1, "total": 0.5
    }
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py -k 'checkpoint_round_trip or jsonl_logger' -q`

Expected: FAIL because checkpoint and logging helpers do not exist.

- [ ] **Step 3: Implement atomic checkpoint save/load and logging helpers**

Capture Python, CPU Torch, and available CUDA RNG state; validate the checkpoint
mapping and structural fixed-model configuration before restoration.  Store every
required field.  Implement a flushed JSONL writer, named console logger, and a
bounded torchvision reconstruction-grid writer.  Never delete an existing output
directory.

- [ ] **Step 4: Run focused persistence tests**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py -k 'checkpoint_round_trip or jsonl_logger' -q`

Expected: PASS.

### Task 4: Implement the reusable fixed-VQ trainer and CLI

**Files:**
- Create: `training/__init__.py`
- Create: `training/trainer.py`
- Modify: `train.py`
- Modify: `tests/test_training_smoke.py`

- [ ] **Step 1: Write the failing CPU smoke-training test**

```python
def test_cpu_smoke_training_updates_parameter_and_writes_artifacts(tmp_path: Path) -> None:
    config = _tiny_config_with_manifests(tmp_path)
    seed_everything(config["train"]["seed"])
    before = build_model(config).encoder.stem.weight.detach().clone()
    result = run_training(config, smoke_test=True, device=torch.device("cpu"))
    checkpoint = torch.load(result.last_checkpoint, map_location="cpu", weights_only=False)
    assert not torch.equal(checkpoint["model"]["encoder.stem.weight"], before)
    assert result.global_step >= 1
    assert result.last_checkpoint.exists()
    assert (Path(config["project"]["output_dir"]) / "logs" / "train.jsonl").exists()
```

- [ ] **Step 2: Run the smoke test and verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py::test_cpu_smoke_training_updates_parameter_and_writes_artifacts -q`

Expected: FAIL because `run_training` does not yet exist.

- [ ] **Step 3: Implement training state, validation, and resume**

Create a `Trainer` with typed settings parsed from config.  Build data loaders,
reject empty train/validation splits, set the configured seed, use trainable
parameters in AdamW, and step a serializable warmup/cosine scheduler after each
optimizer update.  Restrict smoke mode to two train and validation batches.
Perform CUDA-only autocast/scaling, accumulation, unscale-and-clip, finite-loss
debug checkpointing, validation, per-step JSONL, epoch JSONL, reconstruction
grids, `last.pt`, `best.pt`, and complete resume restoration.

- [ ] **Step 4: Run training and resume tests**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py -k 'smoke_training or resume' -q`

Expected: PASS on CPU.

### Task 5: Implement checkpoint evaluation and end-to-end artifacts

**Files:**
- Create: `evaluate.py`
- Modify: `tests/test_training_smoke.py`

- [ ] **Step 1: Write the failing evaluation test**

```python
def test_evaluation_writes_aggregate_and_per_image_outputs(tmp_path: Path) -> None:
    config, checkpoint = _trained_smoke_checkpoint(tmp_path)
    result = evaluate_checkpoint(config, checkpoint, split="val", output_dir=tmp_path / "eval")
    assert result.metrics_path.exists()
    assert result.per_image_path.exists()
    row = next(csv.DictReader(result.per_image_path.open()))
    assert {"id", "path", "mse", "psnr", "ssim", "token_count"} <= row.keys()
    assert int(row["token_count"]) == 256
```

- [ ] **Step 2: Run the evaluation test and verify RED**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py::test_evaluation_writes_aggregate_and_per_image_outputs -q`

Expected: FAIL because `evaluate_checkpoint` does not yet exist.

- [ ] **Step 3: Implement evaluation CLI and artifact writer**

Parse `--config`, `--checkpoint`, `--split`, and `--output-dir`; reject invalid
split, missing checkpoint, empty dataset, incompatible configuration, and a
non-empty destination.  Restore only model weights, set `eval()`, retain EMA
buffers unchanged under `torch.no_grad()`, calculate aggregate and per-image
metrics, emit JSON/CSV, and save at most the configured number of original and
reconstruction PNGs.

- [ ] **Step 4: Run the complete smoke test and full suite**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest tests/test_training_smoke.py -q`

Expected: PASS.

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m pytest -q`

Expected: PASS without modifying the frozen data/model/quantizer interfaces.

### Task 6: Integration review and command-level verification

**Files:**
- Modify: `README.md` only if command/config documentation becomes inaccurate.

- [ ] **Step 1: Inspect scope and public interfaces**

Run: `rg -n -i 'GAN|Transformer|dynamic[ _-]?gate|adaptive_cfrvq|LPIPS|bitrate|bpp' train.py evaluate.py training losses metrics utils`

Expected: no implementation of prohibited dynamic or fabricated metrics.

- [ ] **Step 2: Verify source quality and packaging**

Run: `/data5/lll_sh/anaconda3/envs/codi/bin/python -m compileall -q train.py evaluate.py training losses metrics utils tests`

Expected: exit status 0.

Run: `/data5/lll_sh/anaconda3/bin/ruff check .`

Expected: `All checks passed!`.

- [ ] **Step 3: Independently review each requirement and run the requested smoke commands**

Run only with a locally generated manifest dataset; do not invoke download code.
Verify training writes `last.pt`, `best.pt`, JSONL, and reconstructions, then run
the matching evaluation command and inspect `metrics.json`, `per_image.csv`, and
PNG outputs.
