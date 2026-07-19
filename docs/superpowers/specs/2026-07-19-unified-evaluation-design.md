# Unified CA-CFRVQ Evaluation Design

## Scope

Replace the fixed-only checkpoint evaluator with a read-only evaluation path
for fixed VQ, adaptive coarse/full/dynamic/static modes, and reconstruction
from previously saved token packets.  Frozen model outputs and `forward`
signatures remain unchanged.  The evaluator must never update model parameters
or EMA buffers, and only validation data may calibrate dynamic thresholds.

## Modes and accounting

The evaluator chooses the mode explicitly from the CLI or `model.gate.mode`.
Fixed VQ has 256 payload IDs and no side bits.  Adaptive coarse/full/static
have fixed, implicit masks and no per-image mask cost.  Dynamic mode uses the
model's hard group mask and always counts 64 mask bits, even for all-zero or
all-one images.  A reusable bitrate helper calculates coarse and fine index
bits plus caller-supplied side bits, so per-image CSV records and aggregate
JSON use the same accounting.

`deterministic_static_mask` creates a shared mask for all images.  On an 8-by-8
grid it selects the sixteen even/even cells at 0.25, the checkerboard (even/even
plus odd/odd) at 0.50, and those thirty-two cells plus the even/odd cells at
0.75.  Other rates use the same deterministic rank order, enabling 34 selected
groups (200 payload tokens) at rate `34/64`.

## Threshold calibration

`calibrate_gate_threshold` collects only validation `gate_probs` in eval/no-grad
mode.  It evaluates a validated threshold grid against the concatenated values
and selects the threshold whose hard rate is closest to the target, resolving
ties by the lower threshold.  It returns threshold, observed hard rate, and
`64 + 4 * selected_groups` average tokens.  The CLI writes this to
`threshold_calibration.json`, including the validation manifest hash.  Test
evaluation rejects dynamic mode unless an explicit threshold or a compatible
validation calibration file is supplied.

## Unified artifacts

`per_image.csv` contains identifiers, source path, split, model/mode/threshold,
image quality, optional LPIPS (blank when unavailable), exact token accounting,
gate statistics, and codebook perplexities.  `metrics.json` aggregates means,
standard deviations, quantiles, mask collapse rates, bit costs, manifest SHA-256
and checkpoint model hash.  Saved-token evaluation maps packet filenames to
manifest image IDs and invokes only `decode_tokens`; it rejects missing or
extra token IDs before any paired metric is reported.

LPIPS is opt-in.  If its dependency or locally provisioned weights are absent,
evaluation records a reason and leaves LPIPS cells blank; it never downloads
weights.

## Fair comparisons

The `--compare` evaluator operation reads multiple result directories and
requires nonempty CSVs with exactly equal image-ID sets before calculating
paired image-quality differences.  Its output distinguishes payload IDs, side
bits, total logical bits, bpp, and architecture identity.  It labels the three
intended views as fixed-vs-dynamic, payload-token-matched, and total-bit-matched
instead of implying that a static mask has a dynamic side cost.

## Tests

Tests verify mask cardinalities, static uniformity, static/dynamic side bits,
artificial-probability calibration, total-bit arithmetic, test-calibration
rejection, and evaluator artifacts.  The existing fixed evaluator regression is
updated to require the extended CSV schema while preserving its core behavior.
