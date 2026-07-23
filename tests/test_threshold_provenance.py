"""Schema-v2 canonical calibration provenance contracts."""

from __future__ import annotations

import json

import pytest

from evaluate import (
    THRESHOLD_SCHEMA_VERSION,
    _build_threshold_calibration_payload,
    _validate_threshold_payload,
    _validate_official_request,
)
from inference.profile import canonical_profile


def _payload() -> dict[str, object]:
    return _build_threshold_calibration_payload(
        threshold=0.500123,
        hard_rate=0.5,
        average_tokens=192.0,
        target_rate=0.5,
        model_hash="a" * 64,
        checkpoint_sha256="b" * 64,
        validation_manifest_hash="c" * 64,
        manifest_bundle_hash="d" * 64,
        input_score_set_hash="e" * 64,
        git_commit="f" * 40,
        cublas_workspace_config=None,
    )


def test_threshold_v2_roundtrip() -> None:
    payload = _payload()
    assert payload["schema_version"] == THRESHOLD_SCHEMA_VERSION
    threshold = _validate_threshold_payload(
        payload,
        expected_model_hash="a" * 64,
        expected_checkpoint_sha256="b" * 64,
        expected_manifest_bundle_hash="d" * 64,
        allow_legacy=False,
    )
    assert threshold == pytest.approx(0.500123)
    assert payload["inference_profile"] == json.loads(json.dumps(canonical_profile().__dict__))


def test_threshold_hex_roundtrip() -> None:
    payload = _payload()
    assert float.fromhex(str(payload["threshold_hex"])) == payload["threshold"]


def test_legacy_threshold_rejected_by_default() -> None:
    with pytest.raises(ValueError, match="schema v2"):
        _validate_threshold_payload(
            {"threshold": 0.5},
            expected_model_hash="a" * 64,
            expected_checkpoint_sha256="b" * 64,
            expected_manifest_bundle_hash="d" * 64,
            allow_legacy=False,
        )


def test_official_evaluation_requires_packets() -> None:
    with pytest.raises(ValueError, match="threshold"):
        _validate_official_request(
            official=True,
            profile_name="canonical",
            selected_mode="dynamic",
            threshold_file=None,
            calibrate_threshold=False,
            git_dirty=False,
            allow_dirty_git=False,
        )


def test_official_evaluation_rejects_fast_profile() -> None:
    with pytest.raises(ValueError, match="canonical"):
        _validate_official_request(
            official=True,
            profile_name="fast",
            selected_mode="dynamic",
            threshold_file="calibration.json",
            calibrate_threshold=False,
            git_dirty=False,
            allow_dirty_git=False,
        )


def test_official_evaluation_rejects_dirty_git_by_default() -> None:
    with pytest.raises(ValueError, match="dirty"):
        _validate_official_request(
            official=True,
            profile_name="canonical",
            selected_mode="dynamic",
            threshold_file="calibration.json",
            calibrate_threshold=False,
            git_dirty=True,
            allow_dirty_git=False,
        )
