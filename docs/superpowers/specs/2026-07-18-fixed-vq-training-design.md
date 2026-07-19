# Fixed VQ Training, Evaluation, and Checkpoint Design

## Scope

This phase trains and evaluates only the existing fixed 128px VQ-VAE.  It adds no
dynamic model, gating logic, token-file format, GAN, pretrained network, or
perceptual loss.  Existing dataset, model, quantizer, and dataclass output
interfaces remain unchanged.

## Architecture

`train.py` owns the command-line boundary and exposes `build_model(config)`.  Its
small registry maps only `model.name: fixed_vq` to `FixedVQVAE`, leaving a clear
extension point for a later model without pre-implementing one.  Stateful training
lives in `training/trainer.py`; reconstruction loss, image metrics, checkpoint
serialization, and JSONL logging are separate modules.

The trainer obtains the already-frozen manifest data loaders, moves the `image`
batch tensor to an automatically selected CUDA-or-CPU device, calls the fixed
model, and combines reconstruction loss with `FixedVQOutput.commitment_loss`.
Validation and evaluation set the model to `eval()` and use `torch.no_grad()`, so
the EMA quantizer cannot update.

## Losses and Metrics

The reconstruction objective is `L1 + ssim_weight * (1 - SSIM)` with a default
weight of 0.2; total loss adds the quantizer commitment loss.  `pytorch-msssim`
is imported only from a lazy helper when SSIM is requested.  Thus a zero
`loss.ssim_weight` takes a pure-L1 path without importing or invoking SSIM.

Metrics are computed on tensors in the fixed `[0, 1]` range: MSE, PSNR
`10 * log10(1 / MSE)`, SSIM, mean perplexity, and dead-code fraction.  The latter
is the fraction of codebook usage entries below a separate normalized usage
threshold, avoiding a unit mismatch with the quantizer's EMA-count threshold.
Each image reports a fixed token count of 256.

## Training State and Persistence

The trainer uses AdamW, a per-optimizer-step linear-warmup/cosine schedule,
optional CUDA AMP, GradScaler, gradient clipping, and gradient accumulation.
`last.pt` is written every epoch; `best.pt` is selected by validation total loss.
Every checkpoint contains model, optimizer, scheduler, scaler, epoch,
global_step, config, best_metric, and Python/Torch/CUDA RNG state.  Resume checks
the fixed-model structural fields before loading and restores all state.

If a non-finite loss occurs, training writes a debug checkpoint then raises an
error.  Output folders are never deleted: a new run refuses a non-empty output
directory, while resume explicitly permits its existing checkpoint directory.

## Outputs

The trainer writes console logs plus `logs/train.jsonl` at a configurable interval
and `logs/epochs.jsonl` every epoch.  Epoch rows include train/validation losses,
MSE, PSNR, SSIM, perplexity, dead-code fraction, and learning rate.  A bounded
validation reconstruction grid is stored under `reconstructions/`.

`evaluate.py` loads a compatible checkpoint, evaluates a requested non-empty
split, writes aggregate `metrics.json`, one row per sample in `per_image.csv`, and
saves bounded original/reconstruction image pairs.  It never updates EMA state.

## Test Plan

`tests/test_training_smoke.py` creates RGB images and manifests under `tmp_path`,
trains on CPU with the two-batch smoke limit, verifies a parameter update,
checkpoint and JSONL creation, resume state restoration, and evaluation artifacts.
It also verifies the zero-SSIM loss path does not import the optional SSIM module.

## Chosen Configuration Defaults

The fixed-VQ config gains output directory `outputs/fixed_vq`, 50 epochs,
learning rate `2e-4`, AdamW betas `(0.9, 0.99)`, weight decay `1e-4`, one warmup
epoch, clip norm `1.0`, accumulation one, SSIM weight `0.2`, and a normalized
dead-usage threshold of `1e-5`.  Smoke tests override these values with a tiny
temporary dataset; no real ImageNet data is downloaded or used.
