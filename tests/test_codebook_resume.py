"""Tests for lifecycle state checkpoint compatibility and idempotence."""

from __future__ import annotations

import pytest
import torch
from PIL import Image

from datasets.image_folder import build_dataloaders
from models.adaptive_cfrvq import AdaptiveCFRVQ
from quantizers.ema_vq import EMAVectorQuantizer
from training.phase_schedule import PhaseState
from training.trainer import FixedVQTrainer


def test_initialized_quantizer_roundtrip_preserves_lifecycle_and_centres() -> None:
    """A full-start checkpoint resumes without a second initialization event."""
    source = EMAVectorQuantizer(codebook_size=3, embedding_dim=2)
    source.train()
    source.initialize_codebook_from_centers(
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]),
        torch.tensor([3, 1, 2]),
        mode="kmeans",
        step=17,
    )
    destination = EMAVectorQuantizer(codebook_size=3, embedding_dim=2)
    destination.load_state_dict(source.state_dict(), strict=True)
    assert bool(destination.initialization_completed.item())
    assert destination.initialization_mode == "kmeans"
    assert destination.initialization_step.item() == 17
    assert destination.initialization_hash_hex == source.initialization_hash_hex
    torch.testing.assert_close(destination.embedding.weight, source.embedding.weight)


def test_legacy_checkpoint_loads_without_discarding_ema_state() -> None:
    """Old checkpoints retain their exact codebook while receiving safe defaults."""
    source = EMAVectorQuantizer(codebook_size=3, embedding_dim=2)
    with torch.no_grad():
        source.embedding.weight.fill_(3.0)
        source.ema_cluster_size.copy_(torch.tensor([1.0, 2.0, 3.0]))
    legacy = {
        key: value.clone()
        for key, value in source.state_dict().items()
        if not key.startswith("initialization_")
        and not key.startswith("recycling_")
        and key != "last_recycling_step"
    }
    target = EMAVectorQuantizer(codebook_size=3, embedding_dim=2)
    with pytest.warns(UserWarning, match="legacy EMA-VQ"):
        target.load_state_dict(legacy, strict=True)
    torch.testing.assert_close(target.embedding.weight, source.embedding.weight)
    torch.testing.assert_close(target.ema_cluster_size, source.ema_cluster_size)
    assert not bool(target.initialization_completed.item())
    assert target.initialization_step.item() == -1


def test_full_transition_initializes_once_and_saves_full_start(tmp_path) -> None:
    """The structured buffer, not file existence, blocks repeat k-means seeding."""
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    for split in ("train", "val", "test"):
        image_path = tmp_path / f"{split}.png"
        Image.new("RGB", (130, 130), color=(20, 30, 40)).save(image_path)
        (manifest_dir / f"{split}.jsonl").write_text(
            '{"path": "' + str(image_path) + '", "class_name": "c", "class_index": 0, "split": "' + split + '"}\n',
            encoding="utf-8",
        )
    config = {
        "project": {"output_dir": str(tmp_path / "output")},
        "data": {"root": str(tmp_path), "manifest_dir": str(manifest_dir), "image_size": 128, "batch_size": 1, "num_workers": 0, "seed": 1},
        "train": {"seed": 1, "amp": False, "epochs": 1, "learning_rate": 1e-4, "betas": [0.9, 0.99], "weight_decay": 0.0, "warmup_epochs": 0, "min_learning_rate": 0.0, "gradient_clip_norm": 1.0, "accumulate_steps": 1, "log_interval": 1, "max_reconstructions": 1, "phases": {"coarse_epochs": 0, "full_epochs": 1, "dynamic_epochs": 0, "dynamic_ramp_epochs": 0}},
        "loss": {"ssim_weight": 0.0}, "metrics": {"dead_code_usage_threshold": 1e-5},
        "model": {"name": "adaptive_cfrvq", "embedding_dim": 128, "coarse_codebook_size": 2, "fine_codebook_size": 2, "ema_decay": 0.99, "commitment_beta": 0.25, "dead_code_threshold": 1.0, "gate": {"initial_rate": 0.5, "temperature": 1.0, "threshold": 0.5, "mode": "full"}},
        "budget": {"mode": "target", "target_rate_final": 0.5, "lambda_budget_final": 1.0, "lambda_hard": 0.0, "lambda_tv": 0.0},
        "quantizer": {"fine": {"initialization": {"mode": "kmeans", "sample_count": 8, "max_images": 1, "kmeans_iterations": 2, "kmeans_chunk_size": 4, "seed": 2, "deterministic": True}, "recycling": {"enabled": False, "phases": ["full"], "start_step": 200, "interval_steps": 100, "ema_count_threshold": 0.5, "max_fraction_per_event": 0.05, "candidate_pool_multiplier": 4, "revived_cluster_size": 1.0, "seed": 2}}},
    }
    model = AdaptiveCFRVQ(embedding_dim=128, coarse_codebook_size=2, fine_codebook_size=2)
    trainer = FixedVQTrainer(config, model, device="cpu")
    output = tmp_path / "output"
    output.mkdir()
    trainer._train_log = trainer._epoch_log = None
    loaders = build_dataloaders(config)
    phase = PhaseState("full", 0, "full", None, 0.0)
    trainer._maybe_initialize_fine_codebook(phase_state=phase, epoch=0, global_step=0, loaders=loaders)
    first_hash = model.fine_quantizer.initialization_hash_hex
    trainer._maybe_initialize_fine_codebook(phase_state=phase, epoch=0, global_step=0, loaders=loaders)
    assert bool(model.fine_quantizer.initialization_completed.item())
    assert model.fine_quantizer.initialization_hash_hex == first_hash
    assert (output / "checkpoints" / "full_start_initialized.pt").is_file()
