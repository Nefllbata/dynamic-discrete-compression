"""Regression coverage for evaluator-required controlled-pilot configuration fields."""

from __future__ import annotations

from pathlib import Path

from utils.config import load_config


def test_all_codebook_pilot_configs_supply_evaluator_settings() -> None:
    """The real-pilot runner may invoke evaluate.py for every declared variant."""
    for path in sorted((Path(__file__).resolve().parents[1] / "configs/pilot_codebook").glob("*.yaml")):
        config = load_config(str(path))
        assert config["evaluation"] == {"max_reconstructions": 8}
