"""Numerical profiles and canonical inference helpers for official artifacts."""

from .profile import InferenceProfile, canonical_profile, fast_profile

__all__ = ["InferenceProfile", "canonical_profile", "fast_profile"]
"""Reproducible deployment-time inference profiles and helpers."""

from .canonical import (
    CanonicalGateRecord,
    canonical_collect_gate_scores,
    canonical_direct_reconstruction_batch,
    canonical_decode_packets,
    canonical_encode_batch,
    canonical_stage_tensors,
)
from .profile import (
    InferenceProfile,
    canonical_inference_context,
    canonical_profile,
    fast_profile,
    profile_from_config,
)

__all__ = [
    "CanonicalGateRecord",
    "InferenceProfile",
    "canonical_collect_gate_scores",
    "canonical_direct_reconstruction_batch",
    "canonical_decode_packets",
    "canonical_encode_batch",
    "canonical_inference_context",
    "canonical_profile",
    "fast_profile",
    "profile_from_config",
]
