# Canonical Inference Design

## Goal

Make official dynamic CA-CFRVQ calibration, packet encoding, packet decoding,
and quality evaluation independent of the caller's external batch size on one
fixed software/hardware/checkpoint stack.  The change is inference-only: model
weights, EMA state, token format v1, losses, and training remain unchanged.

## Design

`inference.profile` defines two explicit profiles.  `canonical` is FP32,
disables autocast/TF32, selects deterministic CUDA backends, and requires an
internal microbatch of one.  Its context manager snapshots and restores every
backend/model state even on error.  `fast` preserves batch-oriented exploratory
inference but is non-official.

`inference.canonical` executes the complete adaptive encoder/coarse/fine/gate
path for one image at a time.  It produces normal `TokenPacket` values and
separate diagnostic gate records without changing `AdaptiveOutput`.  The input
hash is computed from the transformed float32 contiguous tensor, allowing an
audit to distinguish preprocessing from model numerical differences.

`compression.provenance` hashes the semantic packet fields in a fixed order,
not the ZIP container.  Encoding records per-packet and aggregate token-set
hashes plus checkpoint/config/environment provenance.  Threshold calibration
uses canonical gate records ordered by stable sample ID and emits schema-v2
metadata that proves the score domain, comparison operator, profile, model,
checkpoint, and validation manifest.

Official evaluation consumes the saved packets and derives quality metrics from
the independent decoder.  It rejects fast profiles, legacy threshold files,
missing packets, or dirty Git by default.  Direct forward values remain a
diagnostic and must be bitwise equal to decoded packet reconstructions.

The determinism audit compares fast FP32, no-TF32, deterministic-backend, and
canonical microbatch-one paths over external batch sizes 1/8/32.  The re-audit
script runs two fresh processes, compares their threshold and semantic token
manifests, and writes only to a new `canonical_reaudit` directory.

## Constraints and non-goals

Canonical inference guarantees determinism only on the same software, hardware,
checkpoint, transforms, and profile.  It intentionally does not promise CPU/GPU
or cross-version bitwise identity.  The expected throughput cost is documented
and measured; no score quantisation or fixed top-k gate rule is introduced.
