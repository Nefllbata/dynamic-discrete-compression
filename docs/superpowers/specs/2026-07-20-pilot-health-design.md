# Pilot Health Design

## Goal

Run a bounded real-image pilot without changing the fixed VQ or adaptive CA-CFRVQ algorithms, then produce a machine-readable go/no-go decision from its actual artifacts.

## Scope and data boundary

`scripts/run_pilot.sh` requires `DATA_ROOT`, `MANIFEST_DIR`, `OUTPUT_ROOT`, and `DEVICE`.  It refuses to run when `DATA_ROOT` is absent or not a directory, creates the deterministic 20-class manifests from local images, and never substitutes generated images.  Outputs are isolated below `$OUTPUT_ROOT/pilot` and existing non-empty pilot outputs are never deleted or overwritten.

## Execution graph

The runner creates/refreshes pilot manifests, trains fixed VQ for eight epochs, trains the shared adaptive coarse/full schedule for three/five epochs, then branches dynamic r050 for eight epochs and static-192 for five epochs from the last full shared checkpoint.  It evaluates fixed, coarse, full, dynamic validation calibration plus test, static test, encodes every dynamic test source image, independently decodes every packet, and evaluates saved-token reconstructions.  The dynamic branch always uses `best_budget.pt`; the static branch uses `best.pt`.

## Read-only inspector

`scripts/inspect_pilot.py --root OUTPUT_ROOT/pilot` consumes JSONL logs, checkpoint selection JSON, metrics JSON, CSV summaries, packet files, manifests, and decoded evaluation output.  It writes health JSON/CSV/text plus four plots.  It does not instantiate training optimizers, mutate checkpoints, calibrate a threshold, or change any pass/fail threshold.

The inspector treats NaN/Inf, a full endpoint not improving over coarse, a pre-ramp budget checkpoint, budget miss, zero token variance, saved-token mismatch, fine perplexity at most one, and endpoint-only 64/320 dynamic tokens as failures.  Other conditions are preserved as warnings.  Complexity/token and residual-energy/gate relationships are measured and reported but never made hard success criteria.

## Tests

Focused tests construct small on-disk artifact fixtures (not pilot training data) to cover successful parsing, a full-vs-coarse failure, budget-selector validation, and deterministic token/complexity summaries.  The runner is additionally exercised through a dry run and must reject an unset data root before any command is launched.
