# Pilot Decision Audit Design

## Goal

Build a reproducible, inference-only decision audit for the existing Tiny-ImageNet pilot checkpoints.  The audit must distinguish score compression from operational gate failure, compare content-aware allocation against equal-budget controls, trace fine-codebook usage across lifecycle stages, and emit one machine-readable recommendation without changing any model state.

## Inputs and immutability

The runner accepts `PILOT_ROOT`, `BASELINE_ROOT`, and `DEVICE`.  It discovers compatible checkpoint/config/calibration artifacts below those roots, hashes every input, and creates only `<pilot_root>/decision_audit/`.  Every model is placed in `eval()` under `torch.no_grad()`; EMA buffers and checkpoint file hashes are snapshotted before and after every audit stage.

## Components

`audit_pilot.py` owns artifact discovery, metadata, current-code evaluation, strict ID pairing, codec verification, decision rules, and JSON/CSV writing.  `evaluate_allocation.py` reconstructs masks from a single receiver image's dense candidate codes and exposes deterministic equal-cardinality controls.  `audit_gate_stability.py` collects FP32 scores in fixed order at batch sizes 1/8/32, compares masks, performs an AMP-only diagnostic, and runs validation bootstrap calibration.  `audit_codebook_lifecycle.py` accumulates integer code counts over whole splits and derives all usage/concentration metrics from those counts.

## Current-code evaluation

The audit uses the current evaluator and the already calibrated validation threshold.  It evaluates fixed, shared coarse/full, static checkpoints when found, and the dynamic checkpoint in coarse/dynamic/full/saved-token modes.  It rejects different ID sets.  Dynamic direct versus saved-token metrics, tokens, bits, and tensors must agree within the required tolerance; independent decoder checks monkeypatch encoder/gate to fail if called.

## Allocation controls

For each receiver, all controls preserve the dynamic selected-group count `M_i` and use that receiver's dense fine code at the selected location.  The controls are dynamic-top, gate-bottom, ten seeded random masks, five circular shifts, donor-mask swaps with different donors, residual-energy top, and latent-gain top.  Paired bootstrap uses exactly 2,000 NumPy generator draws seeded from a recorded fixed seed.  The strong/weak/failed classification is computed mechanically from reported MSE differences and CI.

## Stability and codebook analysis

FP32 is the formal path; autocast is diagnostic-only.  The audit reports batch-shape agreement, score/logit summary, threshold margins, bootstrap threshold uncertainty, score compression, and independently derived operational collapse.  Codebook metrics use aggregate assignments rather than a mean of batch fractions.  Lifecycle classification retains raw evidence and never replaces it with a fixed active-code threshold.

## Error handling

Missing optional static checkpoints are reported as absent.  Missing dynamic calibration, incompatible configs, altered checkpoint hashes, ID mismatch, decoded codec mismatch, or any state mutation abort the audit with a named error.  Existing `decision_audit/` is never overwritten.

