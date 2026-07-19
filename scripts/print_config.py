"""Print key fields from one fully resolved experiment configuration."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from utils.config import load_config


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_config(args.config, overrides=args.overrides)
    experiment = config.get("experiment", {})
    data = config.get("data", {})
    model = config.get("model", {})
    summary: dict[str, Any] = {
        "experiment": experiment,
        "output_dir": config.get("project", {}).get("output_dir"),
        "data": {"root": data.get("root"), "manifest_dir": data.get("manifest_dir")},
        "model": {"name": model.get("name"), "gate": model.get("gate")},
        "tokenization": config.get("tokenization"),
        "budget": config.get("budget"),
        "phases": config.get("train", {}).get("phases"),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
