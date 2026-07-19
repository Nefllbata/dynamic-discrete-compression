# Fixed 256-Token VQ-VAE Design

## Scope

This phase adds a fixed convolutional VQ-VAE baseline for 128 by 128 RGB image
reconstruction. It produces a 16 by 16 grid of integer code indices, so every
accepted input has exactly 256 tokens. The phase adds no training loop, dynamic
gating, token-file format, GAN, Transformer, perceptual network, or change to the
existing configuration/data-loader public interfaces.

`load_config(path)`, `build_dataloaders(config)`, and the batch keys `image`,
`label`, `path`, and `id` remain unchanged. `configs/fixed_vq.yaml` is an extra
configuration file; the existing configuration loader preserves its model fields
without requiring new fields in `configs/base.yaml`.

## Module boundaries and public API

`models.blocks` owns reusable residual and convolution helpers. `models.encoder`
owns the image-to-latent mapping, and `models.decoder` owns the latent-to-image
mapping. `quantizers.ema_vq` owns all codebook, EMA, mask, and straight-through
logic. `models.vqvae` composes those modules and exposes only the fixed-model
interface. Package `__init__` files re-export their public classes.

```python
@dataclass
class QuantizerOutput:
    quantized: torch.Tensor
    indices: torch.LongTensor
    commitment_loss: torch.Tensor
    perplexity: torch.Tensor
    usage: torch.Tensor


class EMAVectorQuantizer(nn.Module):
    def forward(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> QuantizerOutput: ...


@dataclass
class FixedVQOutput:
    reconstruction: torch.Tensor
    indices: torch.LongTensor
    commitment_loss: torch.Tensor
    perplexity: torch.Tensor
    usage: torch.Tensor


class FixedVQVAE(nn.Module):
    def forward(self, x: torch.Tensor) -> FixedVQOutput: ...
    def decode_indices(self, indices: torch.LongTensor) -> torch.Tensor: ...
```

The dataclasses retain exactly these output field names. `decode_indices` validates
indices, uses only the quantizer codebook lookup plus the decoder, and never calls
the encoder.

## Fixed architecture and shapes

`FixedVQVAE` accepts only rank-four RGB tensors with spatial size 128 by 128. A
non-divisible height or width reports the required divisibility-by-eight error; a
different but divisible size is then rejected because it would violate the fixed
256-token contract.

| Stage | Operation | Output shape |
| --- | --- | --- |
| Input | RGB image | `[B, 3, 128, 128]` |
| Stem | 3x3 Conv 3 to 64, GroupNorm, SiLU, ResBlock | `[B, 64, 128, 128]` |
| Down 1 | 4x4 stride-2 Conv 64 to 96, GroupNorm, SiLU, ResBlock | `[B, 96, 64, 64]` |
| Down 2 | 4x4 stride-2 Conv 96 to 128, GroupNorm, SiLU, ResBlock | `[B, 128, 32, 32]` |
| Down 3 | 4x4 stride-2 Conv 128 to 192, GroupNorm, SiLU, two ResBlocks | `[B, 192, 16, 16]` |
| Projection | 1x1 Conv 192 to 128 | `[B, 128, 16, 16]` |
| VQ | 512 vectors of width 128 | indices `[B, 16, 16]`, latents `[B, 128, 16, 16]` |
| Decoder body | two ResBlocks | `[B, 128, 16, 16]` |
| Up 1 | nearest x2, 3x3 Conv 128 to 128, GroupNorm, SiLU | `[B, 128, 32, 32]` |
| Up 2 | nearest x2, 3x3 Conv 128 to 96, GroupNorm, SiLU | `[B, 96, 64, 64]` |
| Up 3 | nearest x2, 3x3 Conv 96 to 64, GroupNorm, SiLU | `[B, 64, 128, 128]` |
| Output | 3x3 Conv 64 to 3, Sigmoid | `[B, 3, 128, 128]` |

Every residual block has two 3x3 convolutions, 32-group GroupNorm, SiLU
activations, and an identity residual connection. All listed channel counts are
divisible by 32, so no implicit group-count heuristic is needed. BatchNorm is not
used.

## EMA vector quantization

The quantizer stores `nn.Embedding(512, 128)` with gradients disabled, plus
registered `ema_cluster_size` (`[K]`) and `ema_embed` (`[K, D]`) buffers. The
embedding initializes normally, `ema_embed` initializes from it, and
`ema_cluster_size` initializes to one for stable unused-code behavior.

For NCHW `z`, the implementation flattens spatial positions to `[N, D]` and chooses
the nearest code by squared Euclidean distance:

```text
||z||^2 + ||e||^2 - 2 z e^T
```

It returns raw nearest-neighbor indices as `torch.long` with `[B, H, W]` shape. The
returned quantized tensor uses the straight-through estimator
`z + (quantized_code - z).detach()`, so reconstruction gradients reach the encoder
but codebook vectors are changed only by EMA. The scalar commitment loss is
`commitment_beta * mean((z - stop_gradient(code))^2)` over valid positions and
embedding dimensions.

`usage` is the length-`K` normalized empirical distribution of current valid hard
assignments. `perplexity` is `exp(-sum(usage * log(usage)))`, ignoring zero-probability
terms. The public `dead_code_count` property reports codes whose EMA count is below
`dead_code_threshold`; this keeps the required output dataclass unchanged while
providing persistent dead-code statistics.

In training mode only, valid hard assignments update counts and feature sums with
decay 0.99, then apply epsilon 1e-5 Laplace smoothing before copying normalized EMA
means into the codebook. Evaluation never mutates the codebook or EMA buffers.

## Masks and dead-code reset

`mask=None` means every `[B, H, W]` position is valid. A supplied mask is converted
to boolean validity and must broadcast to `[B, H, W]`; natural `[B, 1, H, W]` masks
are accepted after removing their singleton channel. Invalid mask shapes raise a
clear `ValueError`.

All positions still receive nearest-code indices and straight-through quantized
values. Only valid positions contribute to EMA counts/sums, commitment normalization,
usage, and perplexity. An all-zero mask returns finite zero commitment loss,
zero usage, and zero perplexity, and leaves EMA state unchanged.

`dead_code_threshold` defaults to 1.0. `reset_dead_codes` defaults to `False`, as
approved: the normal baseline reports dead-code state but does not replace vectors.
When explicitly enabled in training mode and there are valid features, codes below
the threshold are reset from current valid encoder features and their EMA state is
made consistent with those replacements. No reset occurs in evaluation or for an
empty valid set.

## Configuration

`configs/fixed_vq.yaml` copies the required base configuration fields and defines:

```yaml
model:
  name: fixed_vq
  embedding_dim: 128
  codebook_size: 512
  ema_decay: 0.99
  commitment_beta: 0.25
  dead_code_threshold: 1.0
```

The model constructor uses matching defaults and accepts an explicit
`reset_dead_codes=False` option. No YAML-driven model factory is added in this phase.

## Errors and verification

The fixed model raises `ValueError` for non-4D inputs, non-RGB channels, dimensions
not divisible by eight, and divisible dimensions other than 128 by 128. The
quantizer raises `ValueError` for non-NCHW inputs, wrong embedding channels, and
non-broadcastable masks. `decode_indices` rejects non-rank-three, non-long,
non-16-by-16, or out-of-range indices before lookup.

CPU tests will cover forward shapes, range and index bounds, backward through
reconstruction plus commitment loss, exact decoder-only index decoding, evaluation
EMA immutability, training EMA updates, all-zero masks, invalid masks, dead-code
reset enablement, and the existing complete test suite. No tests will require real
ImageNet data, CUDA, or a training loop.
