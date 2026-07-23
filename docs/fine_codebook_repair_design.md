# Fine Codebook Lifecycle Repair Design

## Existing EMA state and collapse mechanism

`EMAVectorQuantizer` owns a frozen `nn.Embedding` plus float32 buffers
`ema_cluster_size[K]` and `ema_embed[K,D]`.  It begins with random embedding
weights, a cluster-size vector of ones, and `ema_embed` copied from that random
table.  On a training forward with valid positions it computes nearest IDs,
then applies

`count <- decay * count + (1 - decay) * batch_count`

`sum <- decay * sum + (1 - decay) * batch_sum`

and replaces every lookup vector by Laplace-smoothed `sum / count`.  The
embedding is intentionally not an optimizer parameter.  The fine quantizer is
the `MaskedEMAVectorQuantizer` constructed in `AdaptiveCFRVQ.__init__`; it is
called with no valid positions in coarse phase and with all 16x16 residual
positions in full phase.

Consequently the old shared run starts full phase from a random fine table.
The early nearest-neighbour winners receive all EMA updates, whereas the other
centres have no assignment-driven route toward the residual distribution.  The
legacy `reset_dead_codes` option is insufficient for this repair: it samples
random valid features inside every training forward and is neither phase-gated
nor event-auditable.

## Initialization boundary

The trainer will make the coarse-to-full transition explicit.  It saves
`coarse_end.pt`; if, and only if, the configured fine initialization mode is
`kmeans` and the fine quantizer state says it has not been initialized, it
uses a deterministic train-manifest loader with Resize, CenterCrop and
ToTensor.  Under eval/inference mode, FP32 and no AMP/TF32 it collects
`z_f - coarse_upsampler(q_c).detach()` residuals with bounded deterministic
reservoir sampling, runs chunked k-means++, writes the resulting centres into
the fine EMA state, and saves `full_start_initialized.pt`.  The first full
optimizer step can occur only afterwards.

The initialization writes embedding rows to the centres, `ema_cluster_size`
to finite effective counts (with a small pseudo-count for empty clusters), and
`ema_embed = centres * effective_count`.  Thus lookup and EMA sufficient
statistics agree from the first full step.  The sample provenance JSON stores
only hashes and summary statistics, never the residual feature bank.

## Resume and compatibility

The fine quantizer persists `initialization_completed`, `initialization_mode`,
`initialization_step`, and `initialization_hash` as buffers.  A full checkpoint
with completed initialization never runs collection or k-means again.  A
coarse-end checkpoint transitions once.  Old checkpoints lack these buffers;
the quantizer loader accepts that exact missing set, preserves the legacy
embedding/EMA buffers strictly, marks it as an uninitialized legacy state, and
the trainer refuses to auto-initialize an old full checkpoint.

`--init-checkpoint` is a fresh branch that copies compatible model/EMA state
only; `--resume` restores model, optimizer, scheduler, scaler, RNG, loader and
phase state.  The new structured quantizer state, rather than file existence,
is the idempotence guard.

## Conservative recycling

Fine-code recycling is an explicit trainer call after an actual optimizer step
only during train/full.  It is disabled for coarse, dynamic, static,
validation, codec and canonical inference.  At a configured interval it finds
codes whose EMA counts are below a configured threshold, caps revival at a
small fraction of K, and selects distinct high-error current-batch residuals
using a seeded generator.  For each revived row it atomically replaces the
embedding, EMA sum, and cluster size so the lookup table remains consistent.
Every event is written as JSONL with code IDs and errors.  No uniform-usage
loss, gate change, or token-format change is introduced.

## Pilot decision boundary

One common coarse checkpoint will branch into random, k-means, and
k-means-plus-recycling full-only pilots.  Validation aggregate assignment
counts—not mean batch perplexity—select the strategy subject to the supplied
quality eligibility and material-usage rules.  Test is run only once for the
selected strategy.  Dynamic/static training is explicitly out of scope.
