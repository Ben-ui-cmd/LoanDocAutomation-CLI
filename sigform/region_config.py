from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from sigform.errors import ConfigError

REQUIRED_KEYS = ("x", "y", "w", "h", "canonical_width", "canonical_height")
DEFAULT_PADDING_RATIO = 0.15


@dataclass(frozen=True)
class SignatureRegion:
    """A signature's expected location on a deskewed, canonically-sized
    form, expressed as normalized (0..1) fractions of the page so the same
    config works regardless of the pixel size the page was scanned at."""

    x: float
    y: float
    w: float
    h: float
    canonical_width: int
    canonical_height: int
    padding_ratio: float = DEFAULT_PADDING_RATIO


def _require_number(data: dict, key: str) -> float:
    if key not in data:
        raise ConfigError(f"Region config is missing required key '{key}'.")
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Region config key '{key}' must be a number, got {value!r}.")
    return float(value)


def _validate_unit_fraction(name: str, value: float) -> None:
    if not (0.0 <= value <= 1.0):
        raise ConfigError(f"Region config key '{name}' must be between 0 and 1, got {value}.")


def load_region_config(path: str | Path) -> SignatureRegion:
    """Load and validate a :class:`SignatureRegion` from a JSON file.

    Raises :class:`ConfigError` if the file is missing, is not valid JSON,
    is missing a required key, or has a value outside its valid range.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Region config file not found: '{path}'.")

    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError as err:
        raise ConfigError(f"Could not read region config file '{path}': {err}") from err

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as err:
        raise ConfigError(f"Region config file '{path}' is not valid JSON: {err}") from err

    if not isinstance(data, dict):
        raise ConfigError(f"Region config file '{path}' must contain a JSON object.")

    for key in REQUIRED_KEYS:
        if key not in data:
            raise ConfigError(f"Region config is missing required key '{key}'.")

    x = _require_number(data, "x")
    y = _require_number(data, "y")
    w = _require_number(data, "w")
    h = _require_number(data, "h")

    for name, value in (("x", x), ("y", y), ("w", w), ("h", h)):
        _validate_unit_fraction(name, value)

    if x + w > 1.0:
        raise ConfigError(f"Region config is invalid: x + w = {x + w} exceeds 1.0.")
    if y + h > 1.0:
        raise ConfigError(f"Region config is invalid: y + h = {y + h} exceeds 1.0.")

    canonical_width = _require_number(data, "canonical_width")
    canonical_height = _require_number(data, "canonical_height")
    if canonical_width <= 0 or canonical_height <= 0:
        raise ConfigError("Region config canonical_width and canonical_height must be positive.")

    padding_ratio = data.get("padding_ratio", DEFAULT_PADDING_RATIO)
    if isinstance(padding_ratio, bool) or not isinstance(padding_ratio, (int, float)):
        raise ConfigError(f"Region config key 'padding_ratio' must be a number, got {padding_ratio!r}.")
    padding_ratio = float(padding_ratio)
    if padding_ratio < 0:
        raise ConfigError(f"Region config key 'padding_ratio' must not be negative, got {padding_ratio}.")

    return SignatureRegion(
        x=x,
        y=y,
        w=w,
        h=h,
        canonical_width=int(canonical_width),
        canonical_height=int(canonical_height),
        padding_ratio=padding_ratio,
    )
