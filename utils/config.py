"""Configuration loading and validation using PyYAML and the standard library."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml


_MAX_SEED: Final[int] = 2**64 - 1


@dataclass(frozen=True, slots=True)
class _FieldSpec:
    """Validation rules for one required configuration leaf."""

    path: str
    expected_type: type[Any]
    minimum: int | None = None
    maximum: int | None = None


_REQUIRED_FIELDS: Final[tuple[_FieldSpec, ...]] = (
    _FieldSpec("project.output_dir", str),
    _FieldSpec("data.root", str),
    _FieldSpec("data.manifest_dir", str),
    _FieldSpec("data.image_size", int, 1),
    _FieldSpec("data.num_classes", int, 1),
    _FieldSpec("data.max_train_per_class", int, 0),
    _FieldSpec("data.max_val_per_class", int, 0),
    _FieldSpec("data.max_test_per_class", int, 0),
    _FieldSpec("data.batch_size", int, 1),
    _FieldSpec("data.num_workers", int, 0),
    _FieldSpec("data.seed", int, minimum=0, maximum=_MAX_SEED),
    _FieldSpec("train.seed", int, minimum=0, maximum=_MAX_SEED),
    _FieldSpec("train.amp", bool),
    _FieldSpec("model.name", str),
)


def _parse_override_value(override: str, value_text: str) -> Any:
    """Parse one override value with the same safe YAML rules as the config."""
    try:
        return yaml.safe_load(value_text)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid YAML value in override {override!r}: {exc}"
        ) from exc


def _apply_override(config: MutableMapping[str, Any], override: str) -> None:
    """Apply one dotted ``key=value`` override to a configuration mapping."""
    if not isinstance(override, str):
        raise TypeError(
            "Each configuration override must be a string in dotted.key=value "
            f"form, got {type(override).__name__}"
        )

    key, separator, value_text = override.partition("=")
    key = key.strip()
    value_text = value_text.strip()
    if not separator or not key or not value_text:
        raise ValueError(
            f"Malformed override {override!r}; expected dotted.key=value"
        )

    parts = key.split(".")
    if any(not part or part != part.strip() for part in parts):
        raise ValueError(
            f"Malformed override key {key!r}; path components must be non-empty"
        )

    node: MutableMapping[str, Any] = config
    traversed: list[str] = []
    for part in parts[:-1]:
        traversed.append(part)
        parent_path = ".".join(traversed)
        if part not in node:
            raise ValueError(
                f"Cannot apply override {override!r}: parent path "
                f"'{parent_path}' does not exist"
            )
        candidate = node[part]
        if not isinstance(candidate, MutableMapping):
            raise ValueError(
                f"Cannot apply override {override!r}: '{parent_path}' is not a mapping"
            )
        node = candidate

    node[parts[-1]] = _parse_override_value(override, value_text)


def _required_value(config: Mapping[str, Any], path: str) -> Any:
    """Return a required dotted-path value or raise an error naming that path."""
    node: Any = config
    traversed: list[str] = []
    for part in path.split("."):
        if not isinstance(node, Mapping):
            parent_path = ".".join(traversed) or "<root>"
            raise TypeError(
                f"Configuration field '{path}' is invalid because "
                f"'{parent_path}' must be a mapping"
            )
        if part not in node:
            raise ValueError(f"Missing required configuration field '{path}'")
        node = node[part]
        traversed.append(part)
    return node


def _validate_config(config: Mapping[str, Any]) -> None:
    """Validate all required fields, their exact types, and numeric bounds."""
    for spec in _REQUIRED_FIELDS:
        value = _required_value(config, spec.path)
        valid_type = isinstance(value, spec.expected_type)
        if spec.expected_type is int and isinstance(value, bool):
            valid_type = False
        if not valid_type:
            raise TypeError(
                f"Configuration field '{spec.path}' must be "
                f"{spec.expected_type.__name__}, got {type(value).__name__}"
            )
        if spec.minimum is not None and value < spec.minimum:
            comparison = "positive" if spec.minimum == 1 else "non-negative"
            raise ValueError(
                f"Configuration field '{spec.path}' must be {comparison}, got {value}"
            )
        if spec.maximum is not None and value > spec.maximum:
            raise ValueError(
                f"Configuration field '{spec.path}' must be at most "
                f"{spec.maximum}, got {value}"
            )
    # Import lazily so the lightweight YAML loader remains usable by tools
    # that only need the base schema.  A supplied inference section is still
    # validated at load time with the full dotted-path diagnostics required for
    # official token generation.
    from inference.profile import validate_inference_config

    validate_inference_config(config)


def load_config(
    path: str,
    overrides: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load, override, and validate a YAML configuration file.

    Args:
        path: Path to a local YAML configuration file.
        overrides: Optional dotted ``key=value`` assignments. Values are parsed with
            :func:`yaml.safe_load`, so booleans and numbers retain their YAML types.
            Existing mappings may receive new leaf keys.

    Returns:
        A validated plain dictionary. Extra configuration fields are preserved.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        TypeError: If the YAML root or a required value has the wrong type.
        ValueError: If YAML, an override, a required field, or a value bound is invalid.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file does not exist: {config_path}")
    if not config_path.is_file():
        raise ValueError(f"Configuration path is not a file: {config_path}")

    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Failed to parse YAML configuration '{config_path}': {exc}"
        ) from exc

    if not isinstance(loaded, Mapping):
        raise TypeError(
            f"Configuration root in '{config_path}' must be a mapping, "
            f"got {type(loaded).__name__}"
        )

    config: dict[str, Any] = dict(loaded)
    if overrides is not None:
        if isinstance(overrides, (str, bytes)):
            raise TypeError("Configuration overrides must be a sequence of strings")
        for override in overrides:
            _apply_override(config, override)

    _validate_config(config)
    return config


def save_resolved_config(config: Mapping[str, Any], path: str | Path) -> Path:
    """Write one complete, already-resolved configuration as plain YAML.

    The caller must select a safe output directory before invoking this helper;
    this function only serializes the exact mapping used for a run and never
    applies environment-dependent defaults or overrides itself.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    destination = Path(path).expanduser().resolve()
    if destination.exists() and not destination.is_file():
        raise ValueError(f"resolved config path must be a file: '{destination}'")
    try:
        destination.write_text(
            yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    except (OSError, yaml.YAMLError) as error:
        raise RuntimeError(f"could not write resolved configuration '{destination}': {error}") from error
    return destination
