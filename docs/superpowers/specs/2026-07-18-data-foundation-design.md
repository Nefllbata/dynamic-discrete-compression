# Dynamic Discrete Compression: Data Foundation Design

## Scope

This phase creates only the Python project skeleton, validated YAML configuration,
reproducible ImageFolder-style dataset splits, image transforms, manifest-backed
datasets, data loaders, tests, and usage documentation. It does not download data,
define a model, train, evaluate, or fabricate results.

## Project structure

`datasets/` owns image discovery, manifest creation, transforms, datasets, and data
loaders. `utils/` owns configuration and seeding. `configs/base.yaml` is the frozen
default contract. `tests/` builds temporary RGB images and exercises only local data.
The project uses top-level packages because those names are part of the requested
public interface.

## Configuration contract

`load_config` uses `yaml.safe_load` and returns a plain dictionary. It checks that the
file exists, the YAML root is a mapping, every required dotted path exists, and each
required value has its expected type. Booleans are rejected where integers are
required even though `bool` subclasses `int` in Python. Errors include the complete
dotted path.

The function accepts an optional sequence of `key=value` overrides while preserving
the required one-argument call. The split-manifest CLI collects positional overrides
and passes them to `load_config`. Override values are parsed with `yaml.safe_load`, so
numbers and booleans retain their types; unknown paths and malformed expressions are
handled explicitly. New leaf keys are allowed for future model phases, while malformed
dotted paths or attempts to traverse a non-mapping value are rejected clearly.
Required-field validation runs after overrides.

## Manifest creation

`data.root` must be an existing local directory. Its immediate child directories are
classes, ordered lexicographically for stable indices. Supported image extensions are
matched case-insensitively, and scanning is recursive within each class; unrelated
files are ignored. A root with no class directories containing supported images is a
clear `ValueError`.

For each class, paths are resolved, sorted, and shuffled by a function-local RNG whose
seed is deterministically derived from `data.seed` and the class name. The shuffled
list is sliced without replacement in
train, validation, then test order according to the three configured maxima. If the
available count is less than the sum of the maxima, a warning names the class and
counts. A mismatch between discovered classes and `data.num_classes` is logged as a
warning rather than rejecting small local subsets.

Records are held in memory until all three sets have been checked for absolute-path
overlap. The writer then creates `train.jsonl`, `val.jsonl`, `test.jsonl`, and
`classes.txt` in `data.manifest_dir`. Every JSON line contains exactly `path`,
`class_name`, `class_index`, and `split`. Formal progress and summary information uses
`logging`.

## Dataset and loader contract

`ManifestImageDataset` validates and reads JSONL records. Missing manifests raise a
`FileNotFoundError` that instructs the user to run `python -m datasets.split_manifest
--config configs/base.yaml`. Each sample opens its image with Pillow, converts it to
RGB, applies its transform, and returns `image`, `label`, `path`, and a deterministic
string `id`. Decode failures are wrapped in `RuntimeError` with the path before the
transform runs, so transform programming
errors retain their original exception type.

`build_dataloaders` loads the three fixed manifest names and rejects sample-path
overlap before creating loaders. Train uses shuffling; validation and test do not.
Split-local seeded `torch.Generator` instances control sampling, and each worker seeds
Python and PyTorch from `torch.initial_seed()`. `pin_memory` follows CUDA availability.

## Transforms

Training uses `RandomResizedCrop(128, scale=(0.8, 1.0))`,
`RandomHorizontalFlip`, and `ToTensor`. Evaluation uses `Resize(144)`,
`CenterCrop(128)`, and `ToTensor`. No normalization is applied, so tensors stay in
`[0, 1]`.

## Verification

Pytest creates three temporary class folders with small RGB images. Tests cover
configuration loading and overrides, readable validation failures, repeatable
manifests, split disjointness, filtering, loader shape/range, shuffle flags through
sampler types, missing and overlapping manifests, and corrupt-image error paths. The
acceptance command is:

```bash
python -m pytest tests/test_config.py tests/test_dataset.py -q
```

## Design trade-offs

Absolute manifest paths make overlap checks and error reports unambiguous, but moving
the dataset requires regenerating manifests. Class-count mismatch is a warning because
the required tests and ImageNet subsets may deliberately contain fewer than 100
classes. Sequential capped slicing can leave later splits empty for very small classes;
it preserves the configured per-split maxima without duplication and reports the
shortage explicitly.
