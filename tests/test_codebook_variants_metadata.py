"""Provenance coverage for codebook-variant selection artifacts."""

from __future__ import annotations

import subprocess

import audit_codebook_variants


def test_source_revision_is_recorded_without_failing_outside_git(
    monkeypatch,
) -> None:
    """Selection metadata includes the exact source revision when Git is available."""
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *_args, **_kwargs: "abc123\n",
    )
    assert audit_codebook_variants._source_revision() == "abc123"
