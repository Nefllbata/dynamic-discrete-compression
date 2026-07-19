# Dynamic Discrete Compression Data Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a model-free PyTorch project that validates configuration, creates fixed local-image manifests, and loads reproducible 128×128 reconstruction batches.

**Architecture:** Plain dictionaries and PyYAML form the configuration boundary. A deterministic scanner materializes disjoint absolute-path JSONL manifests, and a manifest-backed PyTorch dataset applies split-specific torchvision transforms. Tests use only generated temporary images.

**Tech Stack:** Python 3.10+, PyYAML, Pillow, PyTorch, torchvision, pytest, setuptools.

---

The workspace is not a Git repository, so this plan intentionally omits commit steps
rather than initializing version control without user authorization.

### Task 1: Configuration and package skeleton

**Files:**
- Create: `requirements.txt`
- Create: `pyproject.toml`
- Create: `configs/base.yaml`
- Create: `datasets/__init__.py`
- Create: `utils/__init__.py`
- Create: `utils/config.py`
- Create: `utils/seed.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write failing configuration tests**

Create tests that call the wished-for API before implementation:

```python
config = load_config(str(config_path), ["data.batch_size=8", "train.amp=false"])
assert config["data"]["batch_size"] == 8
assert config["train"]["amp"] is False

with pytest.raises(TypeError, match=r"data\.batch_size"):
    load_config(str(invalid_path))
```

- [ ] **Step 2: Verify RED**

Run `python -m pytest tests/test_config.py -q`; expect collection to fail because
`utils.config` does not exist.

- [ ] **Step 3: Implement the minimal configuration contract**

Define `load_config(path: str, overrides: Sequence[str] | None = None) -> dict[str,
Any]`, an internal dotted-path schema, YAML-safe override parsing, full-path errors,
and `seed_everything(seed: int) -> None` / `seed_worker(worker_id: int) -> None`.
Write the exact required base values and minimal packaging metadata/dependencies.

- [ ] **Step 4: Verify GREEN**

Run `python -m pytest tests/test_config.py -q`; expect all configuration tests to pass.

### Task 2: Transforms and deterministic manifest generation

**Files:**
- Create: `datasets/transforms.py`
- Create: `datasets/split_manifest.py`
- Test: `tests/test_dataset.py`

- [ ] **Step 1: Write failing manifest tests**

Generate three temporary class directories with Pillow and assert:

```python
first = create_manifests(config)
first_text = {name: path.read_text() for name, path in first.items()}
second = create_manifests(config)
assert first_text == {name: path.read_text() for name, path in second.items()}

sets = [
    {json.loads(line)["path"] for line in first[name].read_text().splitlines()}
    for name in ("train", "val", "test")
]
assert sets[0].isdisjoint(sets[1])
assert sets[0].isdisjoint(sets[2])
assert sets[1].isdisjoint(sets[2])
```

Also assert non-image files are absent, invalid roots fail clearly, and shortages are
logged.

- [ ] **Step 2: Verify RED**

Run the manifest tests; expect import failure because `datasets.split_manifest` and
`datasets.transforms` do not exist.

- [ ] **Step 3: Implement transforms and manifests**

Implement the exact train/eval torchvision pipelines. Implement sorted class
discovery, case-insensitive recursive extension filtering, stable per-class seeded shuffling,
capped slicing, a frozen manifest-record dataclass, global overlap checks, JSONL and
class-list writing, summary logging, and an argparse CLI accepting `--config` plus
zero or more `key=value` overrides.

- [ ] **Step 4: Verify GREEN**

Run the focused manifest tests; expect repeatable contents, disjoint sets, and correct
record fields.

### Task 3: Manifest dataset and reproducible data loaders

**Files:**
- Create: `datasets/image_folder.py`
- Modify: `datasets/__init__.py`
- Modify: `tests/test_dataset.py`

- [ ] **Step 1: Write failing dataset tests**

Use generated manifests to assert:

```python
loaders = build_dataloaders(config)
batch = next(iter(loaders["train"]))
assert batch["image"].shape[1:] == (3, 128, 128)
assert 0.0 <= float(batch["image"].min())
assert float(batch["image"].max()) <= 1.0
```

Add tests for RGB conversion, deterministic string IDs, corrupt-image errors containing
the exact path, missing-manifest guidance, train versus evaluation sampler types, and
rejection of paths repeated across split manifests.

- [ ] **Step 2: Verify RED**

Run the dataset-focused tests; expect import or assertion failures because the dataset
and loader builder are absent.

- [ ] **Step 3: Implement minimal dataset and loader behavior**

Parse and validate records, default to `ToTensor`, decode under a context manager,
convert to RGB, derive a stable path ID, and wrap decode errors. Before loader creation,
resolve all record paths and reject any cross-split intersections. Use a seeded
generator, `seed_worker`, requested batch/worker values, split-appropriate shuffle,
and CUDA-dependent pinned memory.

- [ ] **Step 4: Verify GREEN**

Run `python -m pytest tests/test_config.py tests/test_dataset.py -q`; expect the full
suite to pass.

### Task 4: Documentation and acceptance verification

**Files:**
- Create: `README.md`
- Review: every required project file

- [ ] **Step 1: Document the frozen interface**

Document the directory tree, Python 3.10+ environment setup, local ImageFolder layout,
base-config editing and CLI overrides, manifest command, test command, returned batch
schema, no-normalization decision, and explicit model/download exclusions.

- [ ] **Step 2: Run syntax and acceptance checks**

Run:

```bash
python -m compileall -q datasets utils tests
python -m pytest tests/test_config.py tests/test_dataset.py -q
```

Expect both commands to exit 0 with no test failures.

- [ ] **Step 3: Review requirements line by line**

Confirm every required file exists, every public function has a docstring and type
annotations, logs use `logging`, paths use `pathlib`, no model/download/Hydra code is
present, and final reporting distinguishes implemented from deferred work.
