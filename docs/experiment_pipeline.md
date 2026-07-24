# Experiment Pipeline v1

`kmeans_only` is the selected fine-codebook strategy.  All release adaptive
configs explicitly use deterministic train-residual K-means (`32768` samples,
`512` source images, `10` iterations, chunk `4096`, seed `42`) and set
fine-code recycling to `false`.  Random initialization remains available only
through an explicit ablation config; recycling remains implemented and tested,
but is not part of the release pipeline.

Configurations are deliberately self-contained YAML files.  The files in
`configs/common/` are human-readable reference fragments, not an inheritance
mechanism.  `train.py` writes the exact full `resolved_config.yaml` for every
run.

Before a run, validate its frozen interface without training:

```bash
python scripts/validate_run_contract.py \
  --config configs/pilot_tinyimagenet/shared.yaml --mode train
```

Use `--mode calibrate`, `official-eval`, `encode`, or `decode` with a new
schema checkpoint to enforce canonical FP32 inference and provenance matching.
Calibration uses validation only. Official dynamic quality is computed from
TokenPacket decode, never a direct forward reconstruction. Tiny-ImageNet is an
engineering pilot; formal results require mini-ImageNet or an ImageNet subset.

The registry at `experiments/registry.yaml` records only intent.  An entry is
`not_run` until a verifier observes every required external output; no pilot or
smoke metrics belong in the registry.
