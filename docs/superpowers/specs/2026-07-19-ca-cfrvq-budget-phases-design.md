# CA-CFRVQ Budget and Phase Training Design

## Scope

Add three-stage coarse-to-full-to-dynamic training to the existing adaptive
model without changing `AdaptiveOutput` or `AdaptiveCFRVQ.forward`.  Fixed VQ
training remains on its existing loss and logging path.

## Architecture

`training/phase_schedule.py` owns validated phase lengths and maps each global
epoch to an immutable state: phase name, epoch within that phase, gate mode,
dynamic target rate, and current budget multiplier.  Coarse and full states
have zero budget-related weights.  Dynamic state linearly interpolates over
`dynamic_ramp_epochs`, with epoch zero at target 1.0 and multiplier zero, and
the final ramp epoch at the configured target and multiplier.

`losses/budget.py` owns validation and tensor-only budget, hardening, and TV
terms.  Target mode uses `(mean(p) - target_rate)^2`; Lagrangian mode uses
`lambda_rate * mean(p)`.  The trainer applies phase weights and records both
the weighted losses used by optimization and the resulting soft/hard rates.

`metrics/token_metrics.py` aggregates only observed hard token counts and
gate probabilities.  It reports distribution percentiles, all-zero/all-one
fractions, probability entropy, and codebook dead fractions derived from the
respective EMA counts.  It never rewards per-image token variance.

## Training Behavior

For an adaptive model, coarse epochs invoke `gate_mode="coarse"`; the fine
quantizer receives an empty mask and therefore neither updates EMA nor incurs
fine commitment.  Full epochs invoke `gate_mode="full"`, update both
codebooks, and have exactly 320 tokens per image.  The gate parameters are
disabled for coarse/full and re-enabled for dynamic epochs.  Dynamic epochs
invoke the frozen model API with `gate_mode="dynamic"` and use the hard STE
mask provided by the model.

The scheduler validates that `coarse_epochs + full_epochs + dynamic_epochs`
equals `train.epochs` for adaptive configurations.  Fixed configurations do
not require phase configuration.  Dynamic configuration defaults to a
learning rate of `1e-4`.

## Checkpoint and Resume

The existing required checkpoint fields are unchanged.  Adaptive checkpoints
add top-level `phase_name`, `epoch_in_phase`, `target_rate_current`,
`lambda_budget_current`, and `gate_threshold`.  They describe the completed
epoch.  On resume the trainer validates that snapshot against the configured
schedule and derives the next global epoch, so it cannot restart at coarse.
Debug checkpoints carry the same snapshot.

## Logging and Failure Handling

Adaptive epoch records expose phase and schedule values at the root and carry
train/validation scalar summaries.  Each adaptive epoch summary includes the
budget terms, rates, hard token statistics, mask-collapse fractions,
probability statistics, per-codebook perplexities, and EMA-based dead-code
fractions.  A non-finite gate probability saves a debug checkpoint before
raising `FloatingPointError`.

## Tests

Unit tests cover target budget loss, finite gradients, Lagrangian validation,
TV behavior, phase transitions, ramp endpoints, invalid configuration, a
simple-logit convergence check, and checkpoint phase continuity.  Existing
adaptive, fixed, and training smoke tests remain part of the full regression
suite.
