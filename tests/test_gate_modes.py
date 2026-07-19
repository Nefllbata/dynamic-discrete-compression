"""Gate-mode and exact token-count contracts for CA-CFRVQ."""

from __future__ import annotations

import pytest
import torch

from models.adaptive_cfrvq import AdaptiveCFRVQ


def _checkerboard_mask() -> torch.Tensor:
    """Return a one-image 8-by-8 binary checkerboard with exactly 32 active groups."""
    rows = torch.arange(8).view(8, 1)
    columns = torch.arange(8).view(1, 8)
    return ((rows + columns) % 2 == 0).to(dtype=torch.float32).view(1, 1, 8, 8)


def test_coarse_and_full_modes_have_exact_counts_and_dense_index_sentinels() -> None:
    """Coarse emits 64 tokens; full emits 64 plus all 256 residual tokens."""
    model = AdaptiveCFRVQ().cpu().eval()
    images = torch.rand(2, 3, 128, 128)

    coarse = model(images, gate_mode="coarse")
    full = model(images, gate_mode="full")

    assert torch.equal(coarse.token_count, torch.full((2,), 64, dtype=torch.long))
    assert bool(torch.all(coarse.fine_indices_dense == -1))
    assert torch.equal(full.token_count, torch.full((2,), 320, dtype=torch.long))
    assert not bool(torch.any(full.fine_indices_dense == -1))


def test_static_all_zero_and_all_one_are_equivalent_to_coarse_and_full() -> None:
    """Static masks override gate decisions while retaining the corresponding reconstruction."""
    model = AdaptiveCFRVQ().cpu().eval()
    images = torch.rand(1, 3, 128, 128)
    static_zero = torch.zeros(1, 1, 8, 8)
    static_one = torch.ones(1, 1, 8, 8)

    coarse = model(images, gate_mode="coarse")
    zero = model(images, gate_mode="static", static_mask=static_zero)
    full = model(images, gate_mode="full")
    one = model(images, gate_mode="static", static_mask=static_one)

    torch.testing.assert_close(zero.reconstruction, coarse.reconstruction)
    torch.testing.assert_close(one.reconstruction, full.reconstruction)
    torch.testing.assert_close(zero.fine_indices_dense, coarse.fine_indices_dense)
    torch.testing.assert_close(one.fine_indices_dense, full.fine_indices_dense)
    torch.testing.assert_close(zero.token_count, coarse.token_count)
    torch.testing.assert_close(one.token_count, full.token_count)


def test_checkerboard_static_mask_has_exact_per_image_token_count() -> None:
    """Thirty-two selected 8px groups expose exactly 128 residual token slots."""
    output = AdaptiveCFRVQ().cpu().eval()(
        torch.rand(1, 3, 128, 128),
        gate_mode="static",
        static_mask=_checkerboard_mask(),
    )

    assert torch.equal(output.token_count, torch.tensor([192], dtype=torch.long))
    active = _checkerboard_mask().repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
    assert bool(torch.all(output.fine_indices_dense[active[:, 0].bool()] >= 0))
    assert bool(torch.all(output.fine_indices_dense[~active[:, 0].bool()] == -1))


@pytest.mark.parametrize(
    ("mode", "static_mask", "message"),
    [
        ("unknown", None, "gate_mode"),
        ("static", None, "static_mask"),
        ("static", torch.zeros(1, 1, 7, 8), "static_mask"),
        ("static", torch.full((1, 1, 8, 8), 0.5), "binary"),
        ("static", torch.zeros(2, 1, 8, 8), "batch"),
    ],
)
def test_gate_modes_report_invalid_modes_and_static_masks(
    mode: str,
    static_mask: torch.Tensor | None,
    message: str,
) -> None:
    """Reject unknown modes and masks that cannot represent one 8-by-8 group grid."""
    model = AdaptiveCFRVQ().cpu().eval()

    with pytest.raises(ValueError, match=message):
        model(torch.rand(1, 3, 128, 128), gate_mode=mode, static_mask=static_mask)


@pytest.mark.parametrize("threshold", (-0.1, 1.1))
def test_gate_threshold_must_be_a_probability(threshold: float) -> None:
    """Threshold validation applies before dynamic assignment."""
    model = AdaptiveCFRVQ().cpu().eval()

    with pytest.raises(ValueError, match="threshold"):
        model(torch.rand(1, 3, 128, 128), gate_mode="dynamic", threshold=threshold)
