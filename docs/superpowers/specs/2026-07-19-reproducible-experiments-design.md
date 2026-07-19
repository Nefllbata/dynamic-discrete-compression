# Reproducible Experiment Orchestration Design

## Goal

Create explicit, portable experiment configurations and shell entry points for
the fixed VQ baseline, one shared adaptive pretrain, dynamic rate branches,
static branches, and a budget-weight sweep.  The work orchestrates existing
training/evaluation/analysis interfaces only; it neither starts long runs nor
records metrics.

## Configuration contract

Every YAML has an `experiment` mapping with a unique `name`, human-readable
description, intended comparison group, and an output directory matching the
`outputs/<experiment.name>` convention.  Model, data, optimizer, budget, and
phase values remain fully visible in each runnable YAML; there is no YAML
inheritance or hidden base overlay.

Dynamic presets set `tokenization.side_bits: 64`, an explicit final target
rate, lambda, and phase schedule.  Static presets set
`tokenization.side_bits: 0` and `tokenization.fixed_refinement_groups` (32 or
34).  Their deterministic `static_rate` is the exact group count divided by
64.  Ablations are copies of the r050 architecture/schedule and differ only in
experiment identity, output directory, and final budget lambda.

The `experiments/manifest.yaml` is a declarative matrix: each entry records
its id, purpose, config, initialization checkpoint rule, expected gate mode,
comparison group, required artifact names, and `not_run` status.  It contains
no quality or rate observations.

## Pretraining and initialization

The shared adaptive pretrain uses 8 coarse plus 12 full epochs and zero dynamic
epochs.  A zero-length dynamic phase is permitted only when its ramp is also
zero.  Its `shared_pretrain.pt` is a normal last checkpoint copied by the
orchestrator to a stable name.

Branch runs use a new `--init-checkpoint` training option.  It validates frozen
model compatibility and loads only model/EMA state; optimizer, scheduler,
scaler, global step, and phase schedule begin fresh.  This differs from
`--resume`, which restores all training state and remains available through
`RESUME=1`.  Static branches use the same initialization option and a
deterministic static mask derived from their configured rate; gates stay frozen
and no budget loss is applied.

## Shell behavior

All entry points use `set -euo pipefail`, resolve the repository root relative
to the script, and accept `PYTHON`, `DATA_ROOT`, `MANIFEST_DIR`, `OUTPUT_ROOT`,
`DEVICE`, `DRY_RUN`, and `RESUME` environment variables as applicable.  Paths
are passed as regular config overrides.  Scripts reject missing config or
manifest files and nonempty fresh experiment output directories; they never
delete a directory.

Before each operation, a small Python helper loads the exact config plus
overrides and prints its experiment, model, paths, gates, token side bits,
budget, and phases.  The trainer writes the same fully resolved configuration
to `resolved_config.yaml` in its output directory.  In `DRY_RUN=1`, commands
are quoted and printed but not executed, including no training/evaluation.

## Smoke and reporting flow

`smoke_test.sh` creates a local temporary three-class ImageFolder and manifest,
then executes existing pytest coverage, two-batch fixed training, sequential
two-batch coarse/full/dynamic adaptive runs, encode/decode, evaluation,
analysis, and visualization.  It never touches ImageNet.  `evaluate_all.sh`
uses validation-only calibration before every dynamic test evaluation and uses
the saved threshold file for test.  `render_all_figures.sh` calls existing
offline analysis/visualization only after artifacts exist.

## Validation

Tests load every config and manifest entry, assert unique experiment names and
minimal documented config differences, verify dynamic/static side-bit fields,
and run every shell entry point with `DRY_RUN=1` against a temporary manifest
tree.  Tests also verify `--init-checkpoint` behavior without performing
long-running training.  No test invents an experiment metric.
