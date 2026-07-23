"""Contracts for differentiable dynamic-token budget terms."""

from __future__ import annotations

import math

import pytest
import torch

from losses import BudgetLossOutput, budget_terms
from metrics import TokenMetricOutput, ema_usage, token_metrics
from models.gating import GroupGate


def test_target_budget_loss_is_zero_when_soft_rate_matches_target() -> None:
    """The target penalty vanishes when the mean probability is the target."""
    gate_probs = torch.tensor([[[[0.2, 0.4], [0.6, 0.8]]]])

    output = budget_terms(gate_probs, mode="target", target_rate=0.5)

    assert isinstance(output, BudgetLossOutput)
    assert output.soft_rate.item() == pytest.approx(0.5)
    assert output.budget_loss.item() == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("probability", (0.2, 0.8))
def test_target_budget_loss_is_positive_away_from_target(probability: float) -> None:
    """Both undershooting and overshooting the target incur a penalty."""
    gate_probs = torch.full((1, 1, 2, 2), probability)

    output = budget_terms(gate_probs, mode="target", target_rate=0.5)

    assert output.budget_loss.item() > 0.0


def test_budget_terms_provide_finite_gradient_through_gate_probabilities() -> None:
    """All soft loss terms remain differentiable with respect to probabilities."""
    gate_probs = torch.tensor(
        [[[[0.1, 0.3], [0.7, 0.9]]]], requires_grad=True
    )

    output = budget_terms(gate_probs, mode="target", target_rate=0.4)
    (output.budget_loss + output.hardening_loss + output.tv_loss).backward()

    assert gate_probs.grad is not None
    assert torch.isfinite(gate_probs.grad).all()
    assert bool(torch.any(gate_probs.grad != 0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA AMP")
def test_hardening_gradient_stays_finite_under_cuda_amp_scaling() -> None:
    """The half-probability gate is safe with the production GradScaler path."""
    torch.manual_seed(23)
    gate = GroupGate(initial_rate=0.5).cuda().train()
    with torch.no_grad():
        gate.output.weight.zero_()
        gate.output.bias.zero_()
    optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    features = torch.randn(2, 256, 8, 8, device="cuda")

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        _logits, probabilities = gate(features)
        loss = 0.01 * budget_terms(
            probabilities,
            mode="target",
            target_rate=1.0,
        ).hardening_loss
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    gradients = [
        parameter.grad
        for parameter in gate.parameters()
        if parameter.requires_grad
    ]
    assert gradients
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)


def test_optimizing_logits_moves_soft_rate_toward_target() -> None:
    """The target term supplies a useful gradient to a simple sigmoid gate."""
    target_rate = 0.75
    logits = torch.nn.Parameter(torch.zeros(1, 1, 1, 1))
    optimizer = torch.optim.SGD([logits], lr=1.0)
    initial_rate = torch.sigmoid(logits.detach()).mean().item()

    for _ in range(160):
        optimizer.zero_grad()
        output = budget_terms(
            torch.sigmoid(logits), mode="target", target_rate=target_rate
        )
        output.budget_loss.backward()
        optimizer.step()

    final_rate = torch.sigmoid(logits.detach()).mean().item()
    assert abs(final_rate - target_rate) < abs(initial_rate - target_rate)


def test_lagrangian_mode_allows_zero_rate_multiplier() -> None:
    """A disabled Lagrangian penalty produces a finite zero budget loss."""
    output = budget_terms(
        torch.full((1, 1, 2, 2), 0.5),
        mode="lagrangian",
        lambda_rate=0.0,
    )

    assert torch.isfinite(output.budget_loss)
    assert output.budget_loss.item() == pytest.approx(0.0)


def test_auxiliary_terms_report_hard_rate_and_handle_singleton_grids() -> None:
    """Hardening, total variation, and externally selected hard rate are explicit."""
    gate_probs = torch.tensor([[[[0.0, 0.5], [1.0, 0.5]]]])
    group_mask = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]], requires_grad=True)

    output = budget_terms(
        gate_probs, group_mask, mode="lagrangian", lambda_rate=2.0
    )
    singleton = budget_terms(
        torch.tensor([[[[0.3]]]]), mode="target", target_rate=0.3
    )

    assert output.hard_rate.item() == pytest.approx(0.5)
    assert output.hardening_loss.item() == pytest.approx(0.125)
    assert output.tv_loss.item() == pytest.approx(1.0)
    assert singleton.tv_loss.item() == pytest.approx(0.0)
    assert torch.isfinite(singleton.tv_loss)
    assert group_mask.grad is None


def test_singleton_total_variation_is_differentiable_zero() -> None:
    """A one-by-one grid has a zero TV value that remains connected to its input."""
    gate_probs = torch.tensor([[[[0.3]]]], requires_grad=True)

    output = budget_terms(gate_probs, mode="target", target_rate=0.3)
    output.tv_loss.backward()

    assert gate_probs.grad is not None
    assert torch.isfinite(gate_probs.grad).all()


@pytest.mark.parametrize("dtype", (torch.bool, torch.int64, torch.float32))
def test_group_mask_accepts_binary_bool_integer_and_float_values(
    dtype: torch.dtype,
) -> None:
    """Hard-rate reporting accepts all supported binary mask dtypes."""
    group_mask = torch.tensor([[[[1, 0], [1, 0]]]], dtype=dtype)

    output = budget_terms(
        torch.full((1, 1, 2, 2), 0.5),
        group_mask,
        mode="target",
        target_rate=0.5,
    )

    assert output.hard_rate.item() == pytest.approx(0.5)


def test_group_mask_rejects_mismatched_or_nonbinary_values() -> None:
    """A reporting mask must share the probability grid's shape and device."""
    gate_probs = torch.full((1, 1, 2, 2), 0.5)

    with pytest.raises(ValueError, match="group_mask.*shape"):
        budget_terms(
            gate_probs,
            torch.ones(1, 1, 1, 2),
            mode="target",
            target_rate=0.5,
        )
    with pytest.raises(ValueError, match="group_mask.*device"):
        budget_terms(
            gate_probs,
            torch.ones(1, 1, 2, 2, device="meta"),
            mode="target",
            target_rate=0.5,
        )
    with pytest.raises(ValueError, match="group_mask.*binary"):
        budget_terms(
            gate_probs,
            torch.full((1, 1, 2, 2), 0.5),
            mode="target",
            target_rate=0.5,
        )
    with pytest.raises(ValueError, match="group_mask.*finite"):
        budget_terms(
            gate_probs,
            torch.full((1, 1, 2, 2), float("nan")),
            mode="target",
            target_rate=0.5,
        )


@pytest.mark.parametrize(
    ("mode", "target_rate", "lambda_rate", "message"),
    [
        ("target", 0.5, 1.0, "lambda_rate"),
        ("lagrangian", 0.5, 1.0, "target_rate"),
        ("lagrangian", None, -0.1, "lambda_rate"),
        ("lagrangian", None, math.nan, "lambda_rate"),
        ("lagrangian", None, math.inf, "lambda_rate"),
        ("lagrangian", None, -math.inf, "lambda_rate"),
        ("target", None, None, "target_rate"),
        ("target", -0.1, None, "target_rate"),
        ("target", 1.1, None, "target_rate"),
        ("target", math.nan, None, "target_rate"),
    ],
)
def test_budget_mode_validation_rejects_mixed_or_invalid_rate_parameters(
    mode: str,
    target_rate: float | None,
    lambda_rate: float | None,
    message: str,
) -> None:
    """The two budget formulations require mutually exclusive valid parameters."""
    with pytest.raises(ValueError, match=message):
        budget_terms(
            torch.full((1, 1, 1, 1), 0.5),
            mode=mode,
            target_rate=target_rate,
            lambda_rate=lambda_rate,
        )


def test_token_metrics_report_observed_counts_percentiles_and_mask_extremes() -> None:
    """Observed token counts and hard groups drive their respective reports."""
    token_count = torch.tensor([64, 128, 256, 320])
    group_mask = torch.tensor(
        [
            [[[0, 0, 0, 0]]],
            [[[1, 0, 0, 0]]],
            [[[1, 1, 1, 1]]],
            [[[1, 0, 1, 0]]],
        ],
        dtype=torch.int64,
    )
    gate_probs = torch.tensor(
        [
            [[[0.0, 0.5, 1.0, 0.5]]],
            [[[0.0, 0.5, 1.0, 0.5]]],
            [[[0.0, 0.5, 1.0, 0.5]]],
            [[[0.0, 0.5, 1.0, 0.5]]],
        ]
    )

    output = token_metrics(token_count, group_mask, gate_probs)

    assert isinstance(output, TokenMetricOutput)
    assert output.soft_rate.item() == pytest.approx(0.5)
    assert output.hard_rate.item() == pytest.approx(7.0 / 16.0)
    assert output.avg_tokens.item() == pytest.approx(192.0)
    assert output.min_tokens.item() == pytest.approx(64.0)
    assert output.max_tokens.item() == pytest.approx(320.0)
    assert output.std_tokens.item() == pytest.approx(torch.tensor([64.0, 128.0, 256.0, 320.0]).std(unbiased=False).item())
    assert output.p10_tokens.item() == pytest.approx(83.2)
    assert output.p25_tokens.item() == pytest.approx(112.0)
    assert output.p50_tokens.item() == pytest.approx(192.0)
    assert output.p75_tokens.item() == pytest.approx(272.0)
    assert output.p90_tokens.item() == pytest.approx(300.8)
    assert output.all_zero_mask_fraction.item() == pytest.approx(0.25)
    assert output.all_one_mask_fraction.item() == pytest.approx(0.25)
    assert output.gate_probability_mean.item() == pytest.approx(0.5)
    assert output.gate_probability_std.item() == pytest.approx(
        gate_probs.std(unbiased=False).item()
    )


def test_token_metrics_preserve_large_integral_token_counts_in_float64() -> None:
    """Integer token totals beyond float32 precision retain their exact values."""
    output = token_metrics(
        torch.tensor([16_777_217, 16_777_219], dtype=torch.int64),
        torch.tensor([[[[0]]], [[[1]]]], dtype=torch.int64),
        torch.full((2, 1, 1, 1), 0.5),
    )

    assert output.avg_tokens.dtype == torch.float64
    assert output.min_tokens.dtype == torch.float64
    assert output.max_tokens.dtype == torch.float64
    assert output.avg_tokens.item() == 16_777_218.0
    assert output.min_tokens.item() == 16_777_217.0
    assert output.max_tokens.item() == 16_777_219.0


def test_token_metrics_count_long_float16_masks_without_overflow() -> None:
    """Long fp16 masks distinguish all-one and nearly-all-one images."""
    all_one_output = token_metrics(
        torch.tensor([65_536]),
        torch.ones(1, 1, 1, 65_536, dtype=torch.bool),
        torch.ones(1, 1, 1, 65_536, dtype=torch.float16),
    )
    nearly_all_one_mask = torch.ones(1, 1, 1, 65_536, dtype=torch.bool)
    nearly_all_one_mask[..., -1] = False
    nearly_all_one_output = token_metrics(
        torch.tensor([65_535]),
        nearly_all_one_mask,
        torch.ones(1, 1, 1, 65_536, dtype=torch.float16),
    )

    assert torch.isfinite(all_one_output.all_one_mask_fraction)
    assert all_one_output.all_one_mask_fraction.item() == pytest.approx(1.0)
    assert torch.isfinite(nearly_all_one_output.all_one_mask_fraction)
    assert nearly_all_one_output.all_one_mask_fraction.item() == pytest.approx(0.0)


def test_token_metrics_gate_entropy_is_log_two_for_half_probability() -> None:
    """The Bernoulli entropy reaches its natural-log maximum at p=0.5."""
    output = token_metrics(
        torch.tensor([128]),
        torch.ones(1, 1, 1, 1, dtype=torch.bool),
        torch.full((1, 1, 1, 1), 0.5),
    )

    assert output.gate_probability_entropy.item() == pytest.approx(math.log(2.0))


def test_token_metrics_singleton_count_has_finite_population_standard_deviation() -> None:
    """A batch of one has zero, rather than NaN, token-count variation."""
    output = token_metrics(
        torch.tensor([320]),
        torch.zeros(1, 1, 1, 1),
        torch.zeros(1, 1, 1, 1),
    )

    assert torch.isfinite(output.std_tokens)
    assert output.std_tokens.item() == pytest.approx(0.0)
    assert torch.isfinite(output.gate_probability_std)
    assert output.gate_probability_std.item() == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("token_count", "group_mask", "gate_probs", "message"),
    [
        (torch.tensor([[128]]), torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1), "token_count.*one-dimensional"),
        (torch.tensor([float("nan")]), torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1), "token_count.*finite"),
        (torch.tensor([128]), torch.ones(1, 1, 1, 2), torch.ones(1, 1, 1, 1), "group_mask.*shape"),
        (torch.tensor([128]), torch.full((1, 1, 1, 1), 0.5), torch.ones(1, 1, 1, 1), "group_mask.*binary"),
        (torch.tensor([128]), torch.ones(1, 1, 1, 1), torch.full((1, 1, 1, 1), 1.1), "gate_probs.*range"),
    ],
)
def test_token_metrics_reject_invalid_inputs(
    token_count: torch.Tensor,
    group_mask: torch.Tensor,
    gate_probs: torch.Tensor,
    message: str,
) -> None:
    """Token reports reject malformed counts, masks, and gate probabilities."""
    with pytest.raises(ValueError, match=message):
        token_metrics(token_count, group_mask, gate_probs)


def test_ema_usage_normalizes_counts_and_handles_an_empty_observation() -> None:
    """EMA codebook counts become normalized usage without division by zero."""
    torch.testing.assert_close(
        ema_usage(torch.tensor([1.0, 3.0])), torch.tensor([0.25, 0.75])
    )
    torch.testing.assert_close(
        ema_usage(torch.zeros(3)), torch.zeros(3)
    )


@pytest.mark.parametrize(
    ("ema_cluster_size", "message"),
    [
        (torch.tensor([[1.0]]), "one-dimensional"),
        (torch.tensor([]), "empty"),
        (torch.tensor([1.0, float("nan")]), "finite"),
        (torch.tensor([1.0, -0.1]), "nonnegative"),
    ],
)
def test_ema_usage_rejects_invalid_counts(
    ema_cluster_size: torch.Tensor, message: str
) -> None:
    """EMA usage accepts only finite, nonnegative one-dimensional counts."""
    with pytest.raises(ValueError, match=message):
        ema_usage(ema_cluster_size)
