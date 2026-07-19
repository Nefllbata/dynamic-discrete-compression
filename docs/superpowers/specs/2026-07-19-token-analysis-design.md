# Token Analysis and Reporting Design

## Goal

Provide reproducible, strictly read-only post-hoc analysis and report figures
for evaluated VQ runs.  The feature consumes image paths/manifests and
evaluation CSV/JSONL artifacts; it never changes a model, an EMA buffer, a
training loss, or a source result CSV.

## Inputs and boundaries

`metrics/complexity.py` accepts RGB tensors in `[C,H,W]` or `[B,C,H,W]` and
local image paths.  It derives luminance using fixed Rec. 709 weights, Sobel
edge energy, and Gaussian-residual high-frequency energy.  Dataset P5/P95
normalization is performed after raw values are collected, with clamping to
`[0,1]` and a finite constant fallback for zero-width percentile intervals.

`analyze_tokens.py` reads a nonempty `per_image.csv` plus either a manifest or
an image root.  Manifest records are keyed by stable sample id when available;
image-root resolution falls back to the CSV `path` and rejects absent or
ambiguous images.  It writes only new output files: an augmented CSV, a JSON
summary, a collapse JSON, and five aggregate plots.

`visualize.py` is another read-only consumer.  It reads evaluation directories
and analysis artifacts, creates paired reconstructions/error/mask figures,
three-rate reconstructions when the corresponding result directories exist,
training curves from JSONL, spatial refinement-frequency maps, and reproducibly
selected simple/complex case grids.  Missing optional input files issue a
warning and skip only the dependent plot; a requested core result file remains
an error.

## Complexity definition

For luminance image `Y`, raw measurements are:

`edge = mean(sqrt(Sobel_x(Y)^2 + Sobel_y(Y)^2))`

`high_frequency = mean((Y - GaussianBlur(Y))^2)`.

Each raw vector uses dataset P5/P95 robust normalization
`clip((v-P5)/(P95-P5), 0, 1)`.  The final score is
`0.6 * normalized_edge + 0.4 * normalized_high_frequency`.  This module is
isolated under `metrics` and is never imported by training or model code.

## Analysis and collapse diagnosis

The augmented CSV preserves all original rows and appends raw and normalized
complexity columns.  The summary reports token distribution, Spearman
correlations with complexity, per-complexity-quartile quality/token means,
all-zero/all-one fractions, unique token totals, and mode share.  Collapse is
machine readable: `possible_collapse` is true when token standard deviation is
below 4 or token mode share exceeds 0.8.  Weak or negative complexity-token
correlation is a diagnostic note, not a success/failure objective.

Static runs have no per-image gate probabilities: gate-probability histograms
are skipped with a warning rather than fabricated.  Quality/token plots only
draw metrics genuinely present in the source CSV.

## Visual case selection

Default cases are automatic and recorded in `selected_cases.json`: from both
the lowest and highest complexity quartiles choose rows nearest the lowest,
highest, and median token count.  If compatible static and dynamic rows are
available, add the rows with largest and smallest dynamic-minus-static quality
delta.  Stable id ordering resolves ties.  `--ids` appends explicitly requested
samples but never removes the default selections.  Both no-axis report images
and labeled debug variants use the same global error-map normalizer for all
images in one invocation.

## Errors and testing

Missing required CSV columns, empty CSVs, duplicate IDs, nonnumeric metrics,
and unresolved images raise clear `ValueError` messages.  Plotting uses
matplotlib's Agg backend at 150 DPI or above, with axes, titles, labels, and
legends where relevant.  Tests use generated local RGB images and compact CSV
fixtures to cover finite metrics, blank-vs-noise ordering, output artifacts,
collapse rules, deterministic case choice, and readable missing-column errors.
