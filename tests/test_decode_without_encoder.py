"""Decode must be independent from the original-image encoder and gate."""

from __future__ import annotations

import pytest
import torch

from models.adaptive_cfrvq import AdaptiveCFRVQ


def test_decode_tokens_never_calls_encoder_or_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A packet remains decodable after encoder and gate methods are made unusable."""
    model = AdaptiveCFRVQ(gate_initial_rate=0.5).cpu().eval()
    packets = model.encode_to_tokens(torch.rand(1, 3, 128, 128))

    def unavailable(*_args: object, **_kwargs: object) -> torch.Tensor:
        raise RuntimeError("must not be called while decoding tokens")

    monkeypatch.setattr(model.encoder, "forward", unavailable)
    monkeypatch.setattr(model.gate, "forward", unavailable)

    reconstruction = model.decode_tokens(packets)

    assert reconstruction.shape == (1, 3, 128, 128)
    assert torch.isfinite(reconstruction).all()
    assert float(reconstruction.amin()) >= 0.0
    assert float(reconstruction.amax()) <= 1.0
