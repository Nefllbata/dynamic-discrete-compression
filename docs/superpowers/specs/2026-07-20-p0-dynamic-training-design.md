# P0 Dynamic Training Corrections

## Goal

Correct the three production behaviours that can degrade CA-CFRVQ dynamic training without changing frozen model outputs, TokenPacket fields, or decoding.

## Gradient path

`AdaptiveCFRVQ.forward` and `encode_to_tokens` will compute the residual as
`z_f - base.detach()`.  This has exactly the same forward value as the prior
expression.  For active fine tokens, `fine.quantized` retains its straight-
through gradient to `z_f` but no longer sends a cancelling negative gradient to
`base`; `z_q = base + expanded_ste * fine.quantized` remains unchanged.  The
coarse upsampler, coarse head, encoder, and decoder can therefore receive a
reconstruction-only gradient in full mode.

## Gate initialization and branching

`GroupGate.reset_parameters` will validate an open-interval initial rate,
Kaiming-initialize its input convolution, use normal GroupNorm affine values,
initialize the output kernel with a small normal distribution, and set its bias
to `logit(initial_rate)`.  Every adaptive production YAML will use 0.5.

Dynamic and budget-ablation branches set
`train.reinitialize_gate_on_init: true`.  Weights-only initialization first
strictly loads the compatible checkpoint, then resets exactly `model.gate`; it
does not restore optimizer state and stores an additive checkpoint metadata
flag.  Resume does not invoke this reset.  Shared and static configurations set
the option to false.

## Checkpoint selection

`training.checkpoint_selection` owns a serializable selector.  A dynamic epoch
is eligible only after the configured ramp and only when its phase fields equal
the final target-rate and budget weight.  Eligible constraint-satisfying epochs
are ordered by validation reconstruction loss.  If none satisfies the maximum
soft-rate error, the selector falls back to lexicographic `(rate_error,
reconstruction_loss)` among post-ramp candidates.  It writes its state to
`checkpoint_selection.json`; its selected state writes `best_budget.pt` and
copies it to compatibility `best.pt`.

Fixed/static selection remains validation-total based.  Shared pretraining
continues to branch only from its last full-phase epoch.

## Diagnostics and verification

The adaptive metric accumulator will add probability extrema/quantiles and
logit moments.  Step logging will add gradient norms captured after unscale and
before clipping/optimizer step.  Dedicated tests will prove the reconstruction
gradient path, gate reset semantics, selection ordering/resume behaviour, and
the evaluation shell checkpoint policy.  No test trains on real data.
