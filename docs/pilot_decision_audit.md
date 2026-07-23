# Pilot decision audit

`audit_pilot.py` is an inference-only audit for a completed pilot. It does not
call an optimizer, alter model weights, update EMA buffers, recalibrate on the
test split, or overwrite pre-existing pilot outputs.

Run it against the existing roots with the project environment:

```bash
PILOT_ROOT=/data5/lll_sh/outputs/pilot_gatefix \
BASELINE_ROOT=/data5/lll_sh/outputs/pilot \
DEVICE=cuda \
PYTHON=/data5/lll_sh/anaconda3/envs/codi/bin/python \
bash scripts/run_pilot_decision_audit.sh
```

The runner refuses an existing `<pilot_root>/decision_audit/`. The new directory
contains immutable input provenance, current-code re-evaluations, strict
ID-aligned `per_image_merged.csv`, allocation controls, gate stability, codebook
lifecycle statistics, and `decision.json`.

## Allocation evidence

For each receiver image, every allocation control retains its dynamic selected
group count `M_i`, 64 mask side bits, payload-token count, core bits, decoder,
and codebooks. It changes only the selected 8-by-8 groups and always reads the
receiver's dense fine code at that same spatial location. Controls are
`dynamic_top`, `gate_bottom`, ten fixed-seed random selections, five cyclic
shifts, equal-count donor mask swaps, residual-energy top, and latent-gain top.

The reported paired difference is `MSE_control - MSE_dynamic`; positive values
therefore favour dynamic selection. A control is marked `strong` only when both
random and bottom paired-bootstrap 95% CIs are strictly positive and selected
latent gain exceeds unselected gain. Singleton `M_i` buckets cannot have a
different same-count donor for the swap control, so they are explicitly omitted
from that one control rather than made up.

## Score and codebook interpretation

FP32 batch sizes 1, 8, and 32 must generate identical hard masks and per-image
token counts. AMP is recorded only as a diagnostic. `score_compression` means
P99 minus P01 is below 0.02; it is not an operational-collapse verdict.
Operational collapse instead uses hard-token endpoints/variance plus allocation
evidence.

Fine-code usage is accumulated over complete validation and test splits. The
audit reports observed zero-count dead fraction separately from the EMA
cluster-size fraction, plus aggregate perplexity, concentration mass, Gini,
norms, and quantization error. The lifecycle classification retains those raw
values and identifies shared-full concentration, dynamic update degradation,
selected-subdistribution concentration, or mixed evidence.

## Decision precedence

The only recommended next branch is selected in this order:

1. codec failure → `investigate_quantizer`;
2. non-deterministic FP32 inference → `repair_inference_determinism`;
3. failed equal-budget allocation → `repair_gate_ranking`;
4. successful allocation with shared/full or dynamic-update codebook collapse →
   `repair_codebook`;
5. successful codec/budget/FP32/allocation with only selected-distribution
   concentration → `proceed_target_dataset_pilot`.

Mixed or insufficient lifecycle evidence is conservatively routed to
`investigate_quantizer` and preserved as a warning rather than converted into a
claim about gate failure.
