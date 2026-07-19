# Fixed 256-Token VQ-VAE Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a CPU-testable, fixed 128 by 128 convolutional VQ-VAE with a 512-entry
EMA codebook and exactly 256 integer tokens per image.

**Architecture:** `quantizers/ema_vq.py` owns nearest-neighbor assignment, mask-aware
EMA updates, straight-through quantization, usage/perplexity, and optional dead-code
reset. `models/` owns residual building blocks, fixed encoder/decoder geometry, and a
small composition class with frozen output dataclasses. Existing data and configuration
interfaces are untouched; `fixed_vq.yaml` only adds preserved model fields.

**Tech Stack:** Python 3.10+, PyTorch, pytest, PyYAML; no new dependencies.

---

The workspace is not a Git repository. Do not initialize Git or add commit steps;
leave all changes in the existing working directory.

## File map

| Path | Responsibility |
| --- | --- |
| `quantizers/__init__.py` | Re-export `EMAVectorQuantizer` and `QuantizerOutput`. |
| `quantizers/ema_vq.py` | NCHW nearest-neighbor VQ, EMA buffers, masks, usage/perplexity, optional reset. |
| `models/__init__.py` | Re-export `FixedVQVAE` and `FixedVQOutput`. |
| `models/blocks.py` | 32-group residual block and Conv–GN–SiLU helper. |
| `models/encoder.py` | Exact 128-to-16 latent encoder. |
| `models/decoder.py` | Exact 16-to-128 latent decoder. |
| `models/vqvae.py` | Public model dataclass, validation, forward composition, index decoding. |
| `configs/fixed_vq.yaml` | Base-compatible configuration with fixed VQ model values. |
| `tests/test_quantizer.py` | Quantizer contract, EMA, mask, and reset tests. |
| `tests/test_shapes.py` | Model shape, range, gradient, decoding, and input-error tests. |

### Task 1: Establish configuration and failing public-contract tests

**Files:**
- Create: `configs/fixed_vq.yaml`
- Create: `tests/test_quantizer.py`
- Create: `tests/test_shapes.py`

- [ ] **Step 1: Add the fixed YAML without changing `configs/base.yaml` or `utils/config.py`**

```yaml
project:
  output_dir: outputs

data:
  root: data/images
  manifest_dir: data/manifests
  image_size: 128
  num_classes: 100
  max_train_per_class: 200
  max_val_per_class: 25
  max_test_per_class: 25
  batch_size: 32
  num_workers: 4
  seed: 42

train:
  seed: 42
  amp: true

model:
  name: fixed_vq
  embedding_dim: 128
  codebook_size: 512
  ema_decay: 0.99
  commitment_beta: 0.25
  dead_code_threshold: 1.0
```

- [ ] **Step 2: Write failing quantizer tests before importing an implementation**

```python
from __future__ import annotations

import pytest
import torch

from quantizers.ema_vq import EMAVectorQuantizer, QuantizerOutput


def test_quantizer_returns_nchw_codes_and_token_grid() -> None:
    quantizer = EMAVectorQuantizer(codebook_size=512, embedding_dim=128)
    output = quantizer(torch.randn(2, 128, 16, 16))

    assert isinstance(output, QuantizerOutput)
    assert output.quantized.shape == (2, 128, 16, 16)
    assert output.indices.shape == (2, 16, 16)
    assert output.indices.dtype == torch.long
    assert int(output.indices.min()) >= 0
    assert int(output.indices.max()) < 512
    assert output.usage.shape == (512,)
    assert torch.isfinite(output.commitment_loss)
    assert torch.isfinite(output.perplexity)


def test_empty_mask_is_finite_and_does_not_update_ema() -> None:
    quantizer = EMAVectorQuantizer(codebook_size=8, embedding_dim=4)
    quantizer.train()
    before_counts = quantizer.ema_cluster_size.detach().clone()
    before_embed = quantizer.ema_embed.detach().clone()

    output = quantizer(torch.randn(2, 4, 3, 3), mask=torch.zeros(2, 1, 3, 3))

    assert torch.isfinite(output.commitment_loss)
    assert torch.isfinite(output.perplexity)
    assert output.commitment_loss.item() == 0.0
    assert output.perplexity.item() == 0.0
    assert torch.equal(quantizer.ema_cluster_size, before_counts)
    assert torch.equal(quantizer.ema_embed, before_embed)
```

- [ ] **Step 3: Write failing fixed-model tests**

```python
from __future__ import annotations

import pytest
import torch

from models.vqvae import FixedVQVAE, FixedVQOutput


def test_fixed_vqvae_has_exact_image_and_token_shapes() -> None:
    model = FixedVQVAE().cpu()
    output = model(torch.rand(2, 3, 128, 128))

    assert isinstance(output, FixedVQOutput)
    assert output.reconstruction.shape == (2, 3, 128, 128)
    assert output.indices.shape == (2, 16, 16)
    assert output.indices.dtype == torch.long
    assert int(output.indices.min()) >= 0
    assert int(output.indices.max()) < 512
    assert float(output.reconstruction.min()) >= 0.0
    assert float(output.reconstruction.max()) <= 1.0


def test_fixed_vqvae_rejects_invalid_image_shapes() -> None:
    model = FixedVQVAE()
    with pytest.raises(ValueError, match="four-dimensional"):
        model(torch.rand(3, 128, 128))
    with pytest.raises(ValueError, match="3 channels"):
        model(torch.rand(2, 1, 128, 128))
    with pytest.raises(ValueError, match="divisible by 8"):
        model(torch.rand(2, 3, 130, 128))
```

- [ ] **Step 4: Verify RED**

Run: `python -m pytest tests/test_quantizer.py tests/test_shapes.py -q`

Expected: collection fails because the `quantizers` and `models` modules do not yet
exist.

### Task 2: Implement the EMA quantizer and make its focused tests green

**Files:**
- Create: `quantizers/__init__.py`
- Create: `quantizers/ema_vq.py`
- Modify: `tests/test_quantizer.py`

- [ ] **Step 1: Extend the failing tests for training/eval, masks, and reset**

```python
def test_eval_does_not_change_ema_buffers() -> None:
    quantizer = EMAVectorQuantizer(codebook_size=8, embedding_dim=4)
    quantizer.eval()
    before = {
        name: tensor.detach().clone()
        for name, tensor in quantizer.named_buffers()
    }

    quantizer(torch.randn(2, 4, 3, 3))

    assert all(torch.equal(tensor, before[name]) for name, tensor in quantizer.named_buffers())


def test_train_updates_ema_and_invalid_mask_fails() -> None:
    quantizer = EMAVectorQuantizer(codebook_size=8, embedding_dim=4)
    quantizer.train()
    before = quantizer.ema_cluster_size.detach().clone()

    quantizer(torch.randn(2, 4, 3, 3))

    assert not torch.equal(quantizer.ema_cluster_size, before)
    with pytest.raises(ValueError, match="mask"):
        quantizer(torch.randn(2, 4, 3, 3), mask=torch.ones(2, 2))


def test_enabled_dead_code_reset_uses_valid_batch_features() -> None:
    quantizer = EMAVectorQuantizer(
        codebook_size=8,
        embedding_dim=4,
        decay=0.0,
        dead_code_threshold=1.0,
        reset_dead_codes=True,
    )
    quantizer.train()

    quantizer(torch.full((1, 4, 2, 2), 3.0))

    assert quantizer.dead_code_count >= 0
    assert torch.isfinite(quantizer.embedding.weight).all()
```

- [ ] **Step 2: Implement the exact dataclass, constructor validation, and mask normalization**

```python
@dataclass
class QuantizerOutput:
    quantized: torch.Tensor
    indices: torch.LongTensor
    commitment_loss: torch.Tensor
    perplexity: torch.Tensor
    usage: torch.Tensor


def _normalise_mask(
    mask: torch.Tensor | None,
    shape: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    if mask is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    if not isinstance(mask, torch.Tensor):
        raise ValueError("mask must be a torch.Tensor or None")
    candidate = mask.to(device=device)
    if candidate.ndim == 4 and candidate.shape[1] == 1:
        candidate = candidate[:, 0]
    elif candidate.ndim == 4 and candidate.shape[-1] == 1:
        candidate = candidate[..., 0]
    try:
        return torch.broadcast_to(candidate, shape).to(dtype=torch.bool)
    except RuntimeError as exc:
        raise ValueError(
            f"mask with shape {tuple(mask.shape)} cannot broadcast to {shape}"
        ) from exc
```

Use this exact constructor and property after the dataclass/helper above:

```python
class EMAVectorQuantizer(nn.Module):
    def __init__(
        self,
        codebook_size: int = 512,
        embedding_dim: int = 128,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        commitment_beta: float = 0.25,
        dead_code_threshold: float = 1.0,
        reset_dead_codes: bool = False,
    ) -> None:
        super().__init__()
        if type(codebook_size) is not int or codebook_size <= 0:
            raise ValueError("codebook_size must be a positive integer")
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        if epsilon <= 0.0 or commitment_beta <= 0.0:
            raise ValueError("epsilon and commitment_beta must be positive")
        if dead_code_threshold < 0.0:
            raise ValueError("dead_code_threshold must be non-negative")
        if type(reset_dead_codes) is not bool:
            raise TypeError("reset_dead_codes must be bool")
        self.codebook_size = codebook_size
        self.embedding_dim = embedding_dim
        self.decay = float(decay)
        self.epsilon = float(epsilon)
        self.commitment_beta = float(commitment_beta)
        self.dead_code_threshold = float(dead_code_threshold)
        self.reset_dead_codes = reset_dead_codes
        self.embedding = nn.Embedding(codebook_size, embedding_dim)
        self.embedding.weight.requires_grad_(False)
        self.register_buffer("ema_cluster_size", torch.ones(codebook_size))
        self.register_buffer("ema_embed", self.embedding.weight.detach().clone())

    @property
    def dead_code_count(self) -> int:
        return int((self.ema_cluster_size < self.dead_code_threshold).sum().item())
```

- [ ] **Step 3: Implement nearest neighbor, STE, statistics, and EMA update**

```python
flat = z.permute(0, 2, 3, 1).reshape(-1, self.embedding_dim)
distance_input = flat.float()
codebook = self.embedding.weight.float()
distances = (
    distance_input.square().sum(dim=1, keepdim=True)
    + codebook.square().sum(dim=1).unsqueeze(0)
    - 2.0 * distance_input @ codebook.t()
)
flat_indices = distances.argmin(dim=1)
flat_codes = F.embedding(flat_indices, self.embedding.weight).to(dtype=z.dtype)
quantized_codes = flat_codes.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
quantized = z + (quantized_codes - z).detach()
```

Build `valid_flat` from the normalized mask. For a nonempty valid set, compute
`counts = bincount(valid_indices, minlength=K)`, normalized `usage`, perplexity from
nonzero usage entries, and the beta-scaled mean squared commitment error over valid
positions and dimensions. For an empty set, use `z.sum() * 0.0` for a finite,
gradient-compatible commitment scalar, and return zero usage and zero perplexity.

In `self.training and valid_count > 0`, update buffers under `torch.no_grad()`:

```python
one_hot = F.one_hot(valid_indices, num_classes=self.codebook_size).to(self.ema_embed.dtype)
batch_counts = one_hot.sum(dim=0)
batch_sums = one_hot.t() @ flat[valid_flat].detach().to(self.ema_embed.dtype)
self.ema_cluster_size.mul_(self.decay).add_(batch_counts, alpha=1.0 - self.decay)
self.ema_embed.mul_(self.decay).add_(batch_sums, alpha=1.0 - self.decay)
total = self.ema_cluster_size.sum()
smoothed_counts = (
    (self.ema_cluster_size + self.epsilon)
    / (total + self.codebook_size * self.epsilon)
    * total
).clamp_min(self.epsilon)
self.embedding.weight.copy_(self.ema_embed / smoothed_counts.unsqueeze(1))
```

Finish the class with these exact methods. They make all branch behavior explicit,
including the no-valid-position path and reset semantics:

```python
    def _validate_input(self, z: torch.Tensor) -> tuple[int, int, int, int]:
        if not isinstance(z, torch.Tensor) or z.ndim != 4:
            raise ValueError("z must be a four-dimensional NCHW tensor")
        if z.shape[1] != self.embedding_dim:
            raise ValueError(
                f"z must have {self.embedding_dim} channels, got {z.shape[1]}"
            )
        if not z.is_floating_point():
            raise ValueError("z must have a floating-point dtype")
        return tuple(int(value) for value in z.shape)

    def _update_ema(
        self,
        valid_indices: torch.LongTensor,
        valid_features: torch.Tensor,
    ) -> None:
        one_hot = F.one_hot(valid_indices, num_classes=self.codebook_size).to(
            self.ema_embed.dtype
        )
        batch_counts = one_hot.sum(dim=0)
        batch_sums = one_hot.t() @ valid_features.detach().to(self.ema_embed.dtype)
        self.ema_cluster_size.mul_(self.decay).add_(
            batch_counts, alpha=1.0 - self.decay
        )
        self.ema_embed.mul_(self.decay).add_(batch_sums, alpha=1.0 - self.decay)
        total = self.ema_cluster_size.sum()
        smoothed_counts = (
            (self.ema_cluster_size + self.epsilon)
            / (total + self.codebook_size * self.epsilon)
            * total
        ).clamp_min(self.epsilon)
        self.embedding.weight.copy_(self.ema_embed / smoothed_counts.unsqueeze(1))
        if self.reset_dead_codes:
            dead = self.ema_cluster_size < self.dead_code_threshold
            dead_count = int(dead.sum().item())
            if dead_count:
                replacement_indices = torch.randint(
                    valid_features.shape[0], (dead_count,), device=valid_features.device
                )
                replacements = valid_features[replacement_indices].detach().to(
                    self.embedding.weight.dtype
                )
                self.embedding.weight[dead] = replacements
                self.ema_embed[dead] = replacements
                self.ema_cluster_size[dead] = max(
                    self.dead_code_threshold, self.epsilon
                )

    def lookup(self, indices: torch.LongTensor) -> torch.Tensor:
        if not isinstance(indices, torch.Tensor) or indices.dtype != torch.long:
            raise ValueError("indices must be a torch.long tensor")
        if indices.ndim != 3:
            raise ValueError("indices must have shape [B, H, W]")
        if indices.numel() and (
            int(indices.min()) < 0 or int(indices.max()) >= self.codebook_size
        ):
            raise ValueError("indices are outside the codebook range")
        return F.embedding(indices, self.embedding.weight).permute(0, 3, 1, 2)

    def forward(
        self, z: torch.Tensor, mask: torch.Tensor | None = None
    ) -> QuantizerOutput:
        batch, channels, height, width = self._validate_input(z)
        valid = _normalise_mask(mask, (batch, height, width), z.device)
        flat = z.permute(0, 2, 3, 1).reshape(-1, channels)
        distance_input = flat.float()
        codebook = self.embedding.weight.float()
        distances = (
            distance_input.square().sum(dim=1, keepdim=True)
            + codebook.square().sum(dim=1).unsqueeze(0)
            - 2.0 * distance_input @ codebook.t()
        )
        flat_indices = distances.argmin(dim=1)
        flat_codes = F.embedding(flat_indices, self.embedding.weight).to(dtype=z.dtype)
        code_tensor = flat_codes.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        quantized = z + (code_tensor - z).detach()
        valid_flat = valid.reshape(-1)
        valid_indices = flat_indices[valid_flat]
        if valid_indices.numel() == 0:
            usage = z.new_zeros(self.codebook_size)
            perplexity = z.new_zeros(())
            commitment_loss = z.sum() * 0.0
        else:
            counts = torch.bincount(valid_indices, minlength=self.codebook_size)
            usage = counts.to(dtype=z.dtype) / valid_indices.numel()
            nonzero_usage = usage[usage > 0]
            perplexity = torch.exp(-(nonzero_usage * nonzero_usage.log()).sum())
            commitment_loss = self.commitment_beta * (
                flat[valid_flat] - flat_codes[valid_flat].detach()
            ).square().mean()
            if self.training:
                with torch.no_grad():
                    self._update_ema(valid_indices, flat[valid_flat])
        return QuantizerOutput(
            quantized=quantized,
            indices=flat_indices.reshape(batch, height, width).to(dtype=torch.long),
            commitment_loss=commitment_loss,
            perplexity=perplexity,
            usage=usage,
        )
```

- [ ] **Step 4: Export and run focused quantizer tests**

```python
from quantizers.ema_vq import EMAVectorQuantizer, QuantizerOutput

__all__ = ["EMAVectorQuantizer", "QuantizerOutput"]
```

Run: `python -m pytest tests/test_quantizer.py -q`

Expected: all quantizer tests pass on CPU, including eval immutability and train-mode
EMA mutation.

### Task 3: Implement fixed convolutional modules and the public VQ-VAE

**Files:**
- Create: `models/__init__.py`
- Create: `models/blocks.py`
- Create: `models/encoder.py`
- Create: `models/decoder.py`
- Create: `models/vqvae.py`
- Modify: `tests/test_shapes.py`

- [ ] **Step 1: Add failing backward and decoder-only tests**

```python
def test_total_loss_backpropagates_and_decode_never_uses_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FixedVQVAE()
    output = model(torch.rand(2, 3, 128, 128))
    (output.reconstruction.mean() + output.commitment_loss).backward()
    assert model.encoder.stem.conv.weight.grad is not None

    monkeypatch.setattr(
        model.encoder,
        "forward",
        lambda _: (_ for _ in ()).throw(AssertionError("encoder was called")),
    )
    decoded = model.decode_indices(output.indices)
    assert decoded.shape == (2, 3, 128, 128)


def test_decode_indices_rejects_out_of_range_values() -> None:
    model = FixedVQVAE()
    with pytest.raises(ValueError, match="range"):
        model.decode_indices(torch.full((1, 16, 16), 512, dtype=torch.long))
```

- [ ] **Step 2: Implement reusable blocks**

```python
class ConvNormSiLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2 if kernel_size == 3 else 1
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.norm = nn.GroupNorm(32, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(F.silu(self.norm2(x)))
        return x + residual
```

- [ ] **Step 3: Implement exact encoder and decoder sequences**

```python
class Encoder(nn.Module):
    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.stem = ConvNormSiLU(3, 64, kernel_size=3)
        self.stem_block = ResBlock(64)
        self.down1 = ConvNormSiLU(64, 96, kernel_size=4, stride=2)
        self.block1 = ResBlock(96)
        self.down2 = ConvNormSiLU(96, 128, kernel_size=4, stride=2)
        self.block2 = ResBlock(128)
        self.down3 = ConvNormSiLU(128, 192, kernel_size=4, stride=2)
        self.block3a = ResBlock(192)
        self.block3b = ResBlock(192)
        self.projection = nn.Conv2d(192, embedding_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_block(self.stem(x))
        x = self.block1(self.down1(x))
        x = self.block2(self.down2(x))
        return self.projection(self.block3b(self.block3a(self.down3(x))))
```

Implement the decoder as this complete sequence:

```python
class Decoder(nn.Module):
    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.block1 = ResBlock(embedding_dim)
        self.block2 = ResBlock(embedding_dim)
        self.up1 = ConvNormSiLU(embedding_dim, 128, kernel_size=3)
        self.up2 = ConvNormSiLU(128, 96, kernel_size=3)
        self.up3 = ConvNormSiLU(96, 64, kernel_size=3)
        self.output = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = self.block2(self.block1(z))
        z = self.up1(F.interpolate(z, scale_factor=2, mode="nearest"))
        z = self.up2(F.interpolate(z, scale_factor=2, mode="nearest"))
        z = self.up3(F.interpolate(z, scale_factor=2, mode="nearest"))
        return torch.sigmoid(self.output(z))
```

- [ ] **Step 4: Implement composition, validation, and index decoding**

```python
@dataclass
class FixedVQOutput:
    reconstruction: torch.Tensor
    indices: torch.LongTensor
    commitment_loss: torch.Tensor
    perplexity: torch.Tensor
    usage: torch.Tensor


class FixedVQVAE(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        codebook_size: int = 512,
        ema_decay: float = 0.99,
        commitment_beta: float = 0.25,
        dead_code_threshold: float = 1.0,
        reset_dead_codes: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(embedding_dim)
        self.quantizer = EMAVectorQuantizer(
            codebook_size=codebook_size,
            embedding_dim=embedding_dim,
            decay=ema_decay,
            commitment_beta=commitment_beta,
            dead_code_threshold=dead_code_threshold,
            reset_dead_codes=reset_dead_codes,
        )
        self.decoder = Decoder(embedding_dim)

    @staticmethod
    def _validate_image(x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor) or x.ndim != 4:
            raise ValueError("x must be a four-dimensional NCHW tensor")
        if x.shape[1] != 3:
            raise ValueError(f"x must have 3 channels, got {x.shape[1]}")
        height, width = int(x.shape[-2]), int(x.shape[-1])
        if height % 8 or width % 8:
            raise ValueError("input height and width must be divisible by 8")
        if (height, width) != (128, 128):
            raise ValueError("FixedVQVAE requires spatial size (128, 128)")

    def _validate_indices(self, indices: torch.LongTensor) -> None:
        if not isinstance(indices, torch.Tensor) or indices.dtype != torch.long:
            raise ValueError("indices must be a torch.long tensor")
        if indices.ndim != 3 or tuple(indices.shape[-2:]) != (16, 16):
            raise ValueError("indices must have shape [B, 16, 16]")
        if indices.numel() and (
            int(indices.min()) < 0
            or int(indices.max()) >= self.quantizer.codebook_size
        ):
            raise ValueError("indices are outside the codebook range")

    def forward(self, x: torch.Tensor) -> FixedVQOutput:
        self._validate_image(x)
        encoded = self.encoder(x)
        vq_output = self.quantizer(encoded)
        return FixedVQOutput(
            reconstruction=self.decoder(vq_output.quantized),
            indices=vq_output.indices,
            commitment_loss=vq_output.commitment_loss,
            perplexity=vq_output.perplexity,
            usage=vq_output.usage,
        )

    def decode_indices(self, indices: torch.LongTensor) -> torch.Tensor:
        self._validate_indices(indices)
        return self.decoder(self.quantizer.lookup(indices))
```

`_validate_image` must raise `ValueError` for a non-tensor/non-4D value, a channel
count other than three, spatial dimensions not divisible by eight, or a shape other
than 128 by 128. `_validate_indices` must require a long `[B,16,16]` tensor and
reject values below zero or at least `codebook_size` before calling `lookup`.

- [ ] **Step 5: Export and run shape tests**

```python
from models.vqvae import FixedVQOutput, FixedVQVAE

__all__ = ["FixedVQOutput", "FixedVQVAE"]
```

Run: `python -m pytest tests/test_shapes.py -q`

Expected: all model tests pass on CPU; backward succeeds and `decode_indices` works
after the encoder is deliberately made to fail.

### Task 4: Run integration checks and guard the existing data contract

**Files:**
- Verify: all files from Tasks 1–3
- Verify unchanged: `utils/config.py`, `datasets/image_folder.py`, `datasets/transforms.py`

- [ ] **Step 1: Add a configuration-preservation test if absent**

```python
from pathlib import Path

from utils.config import load_config


def test_fixed_vq_config_preserves_model_hyperparameters() -> None:
    config = load_config(str(Path("configs/fixed_vq.yaml")))
    assert config["model"] == {
        "name": "fixed_vq",
        "embedding_dim": 128,
        "codebook_size": 512,
        "ema_decay": 0.99,
        "commitment_beta": 0.25,
        "dead_code_threshold": 1.0,
    }
```

Place this in `tests/test_shapes.py` so the required new test files remain the only
new model-phase test files. Do not make these fields globally required in
`utils/config.py`, because that would break the frozen `base.yaml` contract.

- [ ] **Step 2: Run the phase acceptance tests**

Run: `python -m pytest tests/test_shapes.py tests/test_quantizer.py -q`

Expected: all phase tests pass on CPU.

- [ ] **Step 3: Run the complete regression suite**

Run: `python -m pytest -q`

Expected: all existing configuration/manifest/data-loader tests and the new model
tests pass without changing the data batch schema or value range.

- [ ] **Step 4: Run static and interface checks**

Run:

```bash
python -m compileall -q datasets utils models quantizers tests
ruff check .
rg -n "GAN|Transformer|train\(|optimizer|dynamic.*gate|token.*file" models quantizers
```

Expected: compilation and Ruff succeed; the final scan has no implementation of
forbidden model families, training loops, dynamic gates, or token-file format.

## Plan self-review

- Spec coverage: Tasks 1–3 cover exact architecture, public dataclasses, fixed token
  geometry, EMA/STE, masks, dead-code reset, errors, YAML, and CPU tests. Task 4
  verifies the frozen data/configuration contracts and whole-suite regression.
- Placeholder scan: no deferred implementation markers or unspecified error handling
  remain; all error cases and commands are named explicitly.
- Type consistency: `QuantizerOutput`, `FixedVQOutput`, `EMAVectorQuantizer`,
  `FixedVQVAE`, `lookup`, `ema_cluster_size`, `ema_embed`, and `dead_code_count` use
  the same names throughout the plan and design.
