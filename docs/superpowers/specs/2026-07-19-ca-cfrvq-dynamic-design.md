# CA-CFRVQ Dynamic Model Design

## Scope

Add the smallest runnable convolutional coarse-to-fine residual VQ model for
128px RGB reconstruction.  It reuses the existing fixed encoder and decoder,
keeps all fixed-VQ data and checkpoint contracts intact, and deliberately does
not add a rate budget loss, scheduling, token-packet serialization, or a new
evaluation workflow.

## Tensor flow

For an input `x [B,3,128,128]`, the shared encoder emits
`z_f [B,128,16,16]`.  A learnable `Conv3x3(stride=2)` coarse head produces
`z_c [B,128,8,8]`, which is coarse-quantized with `Kc=512`.  Nearest-neighbor
upsampling followed by a `Conv3x3` makes `base [B,128,16,16]`.

The residual is `z_f - base`.  The fine codebook (`Kf=512`) quantizes that
residual at 16 by 16, but receives a hard expanded two-by-two group mask for
EMA and commitment statistics.  The decoder receives
`z_q = base + expanded_ste_mask * fine_quantized`.

The gating input is the 256-channel concatenation of `avg_pool(z_f,2)` and
`avg_pool(abs(residual),2)`.  Its convolutional gate has the required
`256 -> 64 -> 1` structure with GroupNorm(8) and SiLU.  A static-safe bias is
initialized from `logit(clamp(initial_rate, 1e-4, 1 - 1e-4))`: the configured
default `initial_rate=1.0` otherwise has an infinite logit and no usable
gradient.

## Gate contract

`coarse` returns all-zero group masks, 64 tokens, and all `-1` dense fine
indices. `full` returns all-one masks and 320 tokens. `dynamic` returns
`hard + probs - probs.detach()` where `hard = probs >= threshold`; its forward
values are binary and its backward path uses the sigmoid probabilities.
`static` validates and broadcasts an exact binary `[1,1,8,8]` or
`[B,1,8,8]` mask.

Fine dense indices always have shape `[B,16,16]`; inactive entries are `-1`.
Those sentinels are formed after fine quantization and are never passed to an
embedding lookup.  Per-image token count is exactly
`64 + 4 * sum(hard_group_mask)`.

## Integration

`build_model` gains the `adaptive_cfrvq` branch without changing the fixed
branch.  The existing trainer remains public but accepts fixed or adaptive
outputs through a small internal adapter.  For adaptive outputs it forwards
the manually configured gate mode and threshold, logs a mean coarse/fine
perplexity, and marks code-usage-only metrics unavailable because the frozen
AdaptiveOutput schema has no usage field.  Existing checkpoint top-level keys
remain unchanged; compatibility checks compare the model name and its matching
structural fields.

## Tests

New CPU tests cover all output shapes, every gate mode and token count,
checkerboard/static validation, binary dynamic forward masks, gate gradients,
masked-empty fine statistics, and eval-mode EMA immutability.  Existing fixed
shape, quantizer, training, and complete-suite tests remain mandatory.
