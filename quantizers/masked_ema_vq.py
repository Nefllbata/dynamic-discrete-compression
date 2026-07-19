"""Named mask-aware EMA quantizer used by CA-CFRVQ residual tokens."""

from __future__ import annotations

from quantizers.ema_vq import EMAVectorQuantizer


class MaskedEMAVectorQuantizer(EMAVectorQuantizer):
    """EMA VQ whose inherited ``mask`` controls fine-token statistics and updates.

    :class:`EMAVectorQuantizer` already implements the required NCHW nearest
    neighbor, hard-mask EMA, masked commitment, and empty-mask safeguards.  A
    distinct semantic class keeps the coarse and fine codebook roles explicit
    without changing the frozen base quantizer interface.
    """


__all__ = ["MaskedEMAVectorQuantizer"]
