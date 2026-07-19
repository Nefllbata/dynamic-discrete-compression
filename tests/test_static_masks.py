"""Static CA-CFRVQ masks and side-information accounting contracts."""

from __future__ import annotations

import pytest
import torch

from compression.bitrate import adaptive_token_bitrate
from metrics.token_metrics import deterministic_static_mask
from models.adaptive_cfrvq import AdaptiveCFRVQ
from utils.config import load_config


@pytest.mark.parametrize(
    ("rate", "expected_selected"),
    [(0.25, 16), (0.50, 32), (0.75, 48)],
)
def test_deterministic_static_masks_have_required_cardinality(
    rate: float,
    expected_selected: int,
) -> None:
    """The mandated 8-by-8 rates select exactly the requested group counts."""
    mask = deterministic_static_mask(rate)

    assert mask.shape == (1, 1, 8, 8)
    assert mask.dtype == torch.bool
    assert int(mask.sum()) == expected_selected


def test_half_rate_static_mask_is_a_checkerboard() -> None:
    """The 0.50 baseline is the fixed even-parity checkerboard."""
    mask = deterministic_static_mask(0.50)[0, 0]
    expected = ((torch.arange(8).view(8, 1) + torch.arange(8).view(1, 8)) % 2 == 0)

    assert torch.equal(mask, expected)


def test_static_mode_has_uniform_tokens_and_no_per_image_mask_side_bits() -> None:
    """One static mask yields equal counts, while dynamic cost reserves 64 bits."""
    model = AdaptiveCFRVQ().cpu().eval()
    static_mask = deterministic_static_mask(0.50)
    output = model(torch.rand(2, 3, 128, 128), gate_mode="static", static_mask=static_mask)

    assert torch.equal(output.token_count, torch.full((2,), 192, dtype=torch.long))
    static_cost = adaptive_token_bitrate(192, 512, 512, mask_bits=0)
    dynamic_cost = adaptive_token_bitrate(192, 512, 512, mask_bits=64)
    assert static_cost.mask_bits == 0
    assert dynamic_cost.mask_bits == 64
    assert dynamic_cost.core_bits == static_cost.core_bits + 64


def test_total_bit_accounting_for_static_200_matches_payload_definition() -> None:
    """Static 200 has 34 selected groups and no dynamic per-image mask field."""
    mask = deterministic_static_mask(34 / 64)
    cost = adaptive_token_bitrate(200, 512, 512, mask_bits=0)

    assert int(mask.sum()) == 34
    assert cost.token_bits == 200 * 9
    assert cost.core_bits == 1800


def test_static_config_variants_encode_their_shared_mask_rates() -> None:
    """The published static baselines select 32 and 34 groups respectively."""
    static192 = load_config("configs/static_cfrvq_192.yaml")
    static200 = load_config("configs/static_cfrvq_200.yaml")

    assert int(deterministic_static_mask(static192["model"]["gate"]["static_rate"]).sum()) == 32
    assert int(deterministic_static_mask(static200["model"]["gate"]["static_rate"]).sum()) == 34
