# Checkpoint Contract

New experiment checkpoints store the historic training payload plus
`metadata.checkpoint_contract` with schema version `1`.  Legacy checkpoints
remain readable for inspection, decoding, and non-official compatibility work,
but formal calibration, official evaluation, and official encoding require this
new provenance record.

Every new checkpoint records: model and experiment identity; phase, epoch, and
global step; Git revision/dirty state; SHA256 hashes for resolved config, train
and validation manifests, and model state; applicable coarse checkpoint and
fine-centre hashes; fine initialization/recycling mode; canonical profile
version; and the training seed.  A formal reader recomputes the config and
model-state hashes and rejects a mismatch.

## Frozen checkpoint names

| Name | Producer and meaning |
| --- | --- |
| `coarse_end.pt` | Last coarse epoch; sole branch source for a full-only K-means initialization. |
| `full_start_initialized.pt` | Full transition after K-means/EMA installation and before its first optimizer step. |
| `shared_full_best.pt` | Frozen shared full checkpoint for downstream branch initialization. |
| `dynamic_best_budget.pt` | Post-ramp, budget-aware selected dynamic checkpoint. |
| `static_best.pt` | Best static-mask checkpoint by validation objective. |
| `fixed_best.pt` | Best independent fixed-VQ checkpoint by validation objective. |

The trainer retains legacy `best.pt` and `best_budget.pt` compatibility names;
the release names above are the external experiment-interface names.  Copying
or renaming a checkpoint does not change its embedded provenance.

K-means initialization is permitted only on the coarse-to-full transition and
only from train-manifest residuals.  `full_start_initialized.pt` carries the
quantizer lifecycle buffers, so a resume never collects residuals or runs
K-means a second time.  Recycling is retained for explicit experiments but is
disabled in all release configurations.
