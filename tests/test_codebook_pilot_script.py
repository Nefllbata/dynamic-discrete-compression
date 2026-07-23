"""Regression tests for the controlled codebook-pilot shell graph."""

from __future__ import annotations

from pathlib import Path


def test_codebook_pilot_does_not_assign_bash_random_special_variable() -> None:
    """The random baseline directory must not overwrite Bash's `$RANDOM` generator."""
    script = (Path(__file__).resolve().parents[1] / "scripts" / "run_codebook_pilot.sh").read_text(
        encoding="utf-8"
    )
    assert "\nRANDOM=" not in script
    assert "RANDOM_BASELINE=" in script
