"""Regression tests for controlled dynamic fine-codebook update policies."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from models.adaptive_cfrvq import AdaptiveCFRVQ
from quantizers.ema_vq import EMAVectorQuantizer
from utils.config import load_config
from audit_dynamic_codebook_pilot import _write_current_code_metrics, select_dynamic_policy


def _fine_state(model: AdaptiveCFRVQ) -> dict[str, torch.Tensor]:
    """Clone every codebook tensor that must remain frozen under this policy."""
    fine = model.fine_quantizer
    return {
        "embedding": fine.embedding.weight.detach().clone(),
        "ema_cluster_size": fine.ema_cluster_size.detach().clone(),
        "ema_embed": fine.ema_embed.detach().clone(),
    }


def _tiny_adaptive(policy: str) -> AdaptiveCFRVQ:
    """Build a CPU-compatible adaptive model with a named fine update policy."""
    return AdaptiveCFRVQ(
        embedding_dim=128,
        coarse_codebook_size=8,
        fine_codebook_size=8,
        fine_dynamic_update_policy=policy,
    )


def test_quantizer_separates_commitment_mask_from_ema_mask() -> None:
    """All-candidate EMA updates must not change selected-only commitment math."""
    quantizer = EMAVectorQuantizer(codebook_size=4, embedding_dim=2, decay=0.0)
    quantizer.train()
    with torch.no_grad():
        quantizer.embedding.weight.copy_(
            torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        )
        quantizer.ema_cluster_size.zero_()
        quantizer.ema_embed.zero_()
    features = torch.tensor(
        [[[[0.1, 0.9], [0.1, 0.9]], [[0.1, 0.1], [0.9, 0.9]]]],
        dtype=torch.float32,
    )
    selected = torch.tensor([[[[1, 0], [0, 0]]]], dtype=torch.bool)

    output = quantizer(features, mask=selected, ema_mask=torch.ones_like(selected))

    expected_commitment = 0.25 * ((torch.tensor([0.1, 0.1]) ** 2).mean())
    torch.testing.assert_close(output.commitment_loss, expected_commitment)
    assert int(quantizer.ema_cluster_size.sum().item()) == 4


@pytest.mark.parametrize("policy", ["selected_ema", "all_candidate_ema"])
def test_dynamic_policy_keeps_selected_only_commitment(policy: str) -> None:
    """Changing the EMA population cannot broaden the fine commitment mask."""
    torch.manual_seed(4)
    model = _tiny_adaptive(policy).train()
    images = torch.rand(1, 3, 128, 128)
    output = model(images, gate_mode="coarse")
    assert torch.isfinite(output.commitment_loss)
    # Coarse mode has no selected residuals, so fine commitment is exactly zero
    # under both update policies even though all-candidate EMA may update.
    assert output.fine_perplexity.item() == 0.0


def test_selected_and_all_candidate_ema_use_different_update_populations() -> None:
    """Dynamic selected EMA updates fewer fine assignments than all-candidate EMA."""
    torch.manual_seed(7)
    selected = _tiny_adaptive("selected_ema").train()
    all_candidate = _tiny_adaptive("all_candidate_ema").train()
    all_candidate.load_state_dict(deepcopy(selected.state_dict()), strict=True)
    images = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        selected.gate.output.bias.fill_(0.0)
        all_candidate.gate.output.bias.fill_(0.0)

    selected(images, gate_mode="dynamic", threshold=0.5)
    all_candidate(images, gate_mode="dynamic", threshold=0.5)

    assert selected.fine_quantizer.ema_cluster_size.sum() < all_candidate.fine_quantizer.ema_cluster_size.sum()


def test_frozen_fine_policy_does_not_mutate_fine_codebook() -> None:
    """Frozen-fine dynamic training still has a finite selected commitment loss."""
    torch.manual_seed(8)
    model = _tiny_adaptive("frozen_fine").train()
    before = _fine_state(model)
    output = model(torch.rand(2, 3, 128, 128), gate_mode="dynamic")
    assert torch.isfinite(output.commitment_loss)
    after = _fine_state(model)
    for key in before:
        assert torch.equal(before[key], after[key]), key


def test_invalid_dynamic_fine_update_policy_is_rejected() -> None:
    """A typo cannot silently change the experimental codebook semantics."""
    with pytest.raises(ValueError, match="fine_dynamic_update_policy"):
        _tiny_adaptive("everything")


def test_pilot_policy_configs_are_controlled_and_recycling_is_disabled() -> None:
    """The three branches expose one experimental difference: fine EMA policy."""
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "pilot_dynamic_codebook"
    configs = {
        path.stem: load_config(str(path))
        for path in (
            config_dir / "selected_ema.yaml",
            config_dir / "all_candidate_ema.yaml",
            config_dir / "frozen_fine.yaml",
        )
    }
    policies = {
        name: value["quantizer"]["fine"]["dynamic_update_policy"]
        for name, value in configs.items()
    }
    assert policies == {
        "selected_ema": "selected_ema",
        "all_candidate_ema": "all_candidate_ema",
        "frozen_fine": "frozen_fine",
    }
    for config in configs.values():
        assert config["quantizer"]["fine"]["recycling"]["enabled"] is False
        assert config["train"]["phases"] == {
            "coarse_epochs": 0,
            "full_epochs": 0,
            "dynamic_epochs": 8,
            "dynamic_ramp_epochs": 2,
        }
        assert config["budget"]["lambda_hard"] == 0.01


def _selection_row(policy: str, *, mse: float, active: int = 300, perplexity: float = 200.0) -> dict[str, object]:
    """Produce one minimally complete, otherwise healthy validation row."""
    return {
        "policy": policy,
        "mse": mse,
        "psnr": 21.0,
        "ssim": 0.65,
        "validation_hard_rate": 0.5,
        "codec_exact": True,
        "allocation_status": "strong",
        "full_psnr": 21.0,
        "active_code_count": active,
        "aggregate_perplexity": perplexity,
        "zero_count_dead_fraction": 0.4,
        "ema_state_consistent": True,
        "training_nonfinite": False,
        "post_ramp": True,
    }


def test_policy_selection_prefers_simple_policy_when_mse_is_within_one_percent() -> None:
    """Frozen fine wins a practical tie only after all quality/retention checks."""
    rows = [
        _selection_row("all_candidate_ema", mse=0.0100),
        _selection_row("selected_ema", mse=0.01005),
        _selection_row("frozen_fine", mse=0.01008),
    ]
    selected = select_dynamic_policy(
        rows,
        shared_full={"active_code_count": 426, "aggregate_perplexity": 323.0},
        shared_full_psnr=21.1,
    )
    assert selected["selection_status"] == "pass"
    assert selected["selected_policy"] == "frozen_fine"


def test_policy_selection_rejects_codebook_retention_failure() -> None:
    """A visually acceptable policy cannot win after severe usage collapse."""
    row = _selection_row("selected_ema", mse=0.01, active=15, perplexity=10.0)
    row["zero_count_dead_fraction"] = 0.97
    selected = select_dynamic_policy(
        [row],
        shared_full={"active_code_count": 426, "aggregate_perplexity": 323.0},
        shared_full_psnr=21.1,
    )
    assert selected["selection_status"] == "repair_failed"
    assert selected["selected_policy"] is None
    assert "active_code_retention" in selected["rejection_reasons"]["selected_ema"]


def test_unified_metric_table_skips_unavailable_optional_fixed_run(tmp_path: Path) -> None:
    """The final audit table must not fabricate a missing fixed baseline row."""
    output = tmp_path / "current_code_metrics.csv"
    _write_current_code_metrics(
        output,
        {
            "fixed": None,
            "dynamic": {
                "metrics": {
                    "mse_mean": 0.01,
                    "psnr_mean": 20.0,
                    "ssim_mean": 0.5,
                    "token_mean": 192.0,
                    "mask_bits_mean": 64.0,
                    "core_bits_mean": 1792.0,
                    "official": True,
                    "metric_source": "token_packet_decode",
                },
                "metrics_path": "dynamic/metrics.json",
            },
        },
    )
    rows = output.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2
    assert rows[1].startswith("dynamic,")
    assert "fixed" not in rows[1]
