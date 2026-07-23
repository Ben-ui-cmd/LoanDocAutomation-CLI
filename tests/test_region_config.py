from __future__ import annotations

import json

import pytest

from sigform.errors import ConfigError
from sigform.region_config import DEFAULT_PADDING_RATIO, SignatureRegion, load_region_config

VALID_CONFIG = {
    "x": 0.55,
    "y": 0.82,
    "w": 0.35,
    "h": 0.1,
    "padding_ratio": 0.15,
    "canonical_width": 2480,
    "canonical_height": 3508,
}


def _write_config(tmp_path, data) -> str:
    path = tmp_path / "region.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_load_region_config_shipped_default_is_valid():
    region = load_region_config("config/loan_form_region.json")
    assert isinstance(region, SignatureRegion)
    assert 0 <= region.x <= 1
    assert 0 <= region.y <= 1
    assert region.x + region.w <= 1
    assert region.y + region.h <= 1


def test_load_region_config_valid_values(tmp_path):
    path = _write_config(tmp_path, VALID_CONFIG)
    region = load_region_config(path)
    assert region.x == 0.55
    assert region.y == 0.82
    assert region.w == 0.35
    assert region.h == 0.1
    assert region.padding_ratio == 0.15
    assert region.canonical_width == 2480
    assert region.canonical_height == 3508


def test_load_region_config_missing_file_raises_config_error(tmp_path):
    with pytest.raises(ConfigError):
        load_region_config(tmp_path / "does_not_exist.json")


def test_load_region_config_invalid_json_raises_config_error(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_region_config(path)


def test_load_region_config_non_object_json_raises_config_error(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_region_config(path)


@pytest.mark.parametrize("missing_key", ["x", "y", "w", "h", "canonical_width", "canonical_height"])
def test_load_region_config_missing_required_key_raises_config_error(tmp_path, missing_key):
    data = dict(VALID_CONFIG)
    del data[missing_key]
    path = _write_config(tmp_path, data)
    with pytest.raises(ConfigError):
        load_region_config(path)


@pytest.mark.parametrize("key", ["x", "y", "w", "h"])
@pytest.mark.parametrize("bad_value", [-0.1, 1.1, 2.0])
def test_load_region_config_out_of_range_fraction_raises_config_error(tmp_path, key, bad_value):
    data = dict(VALID_CONFIG)
    data[key] = bad_value
    path = _write_config(tmp_path, data)
    with pytest.raises(ConfigError):
        load_region_config(path)


def test_load_region_config_x_plus_w_exceeds_one_raises_config_error(tmp_path):
    data = dict(VALID_CONFIG)
    data["x"] = 0.8
    data["w"] = 0.5
    path = _write_config(tmp_path, data)
    with pytest.raises(ConfigError):
        load_region_config(path)


def test_load_region_config_y_plus_h_exceeds_one_raises_config_error(tmp_path):
    data = dict(VALID_CONFIG)
    data["y"] = 0.9
    data["h"] = 0.5
    path = _write_config(tmp_path, data)
    with pytest.raises(ConfigError):
        load_region_config(path)


def test_load_region_config_x_plus_w_equal_one_is_allowed(tmp_path):
    data = dict(VALID_CONFIG)
    data["x"] = 0.5
    data["w"] = 0.5
    path = _write_config(tmp_path, data)
    region = load_region_config(path)
    assert region.x + region.w == 1.0


def test_load_region_config_non_numeric_fraction_raises_config_error(tmp_path):
    data = dict(VALID_CONFIG)
    data["x"] = "not a number"
    path = _write_config(tmp_path, data)
    with pytest.raises(ConfigError):
        load_region_config(path)


def test_load_region_config_boolean_fraction_raises_config_error(tmp_path):
    data = dict(VALID_CONFIG)
    data["x"] = True
    path = _write_config(tmp_path, data)
    with pytest.raises(ConfigError):
        load_region_config(path)


def test_load_region_config_non_positive_canonical_size_raises_config_error(tmp_path):
    data = dict(VALID_CONFIG)
    data["canonical_width"] = 0
    path = _write_config(tmp_path, data)
    with pytest.raises(ConfigError):
        load_region_config(path)


def test_load_region_config_negative_padding_ratio_raises_config_error(tmp_path):
    data = dict(VALID_CONFIG)
    data["padding_ratio"] = -0.5
    path = _write_config(tmp_path, data)
    with pytest.raises(ConfigError):
        load_region_config(path)


def test_load_region_config_non_numeric_padding_ratio_raises_config_error(tmp_path):
    data = dict(VALID_CONFIG)
    data["padding_ratio"] = "lots"
    path = _write_config(tmp_path, data)
    with pytest.raises(ConfigError):
        load_region_config(path)


def test_load_region_config_padding_ratio_defaults_when_omitted(tmp_path):
    data = dict(VALID_CONFIG)
    del data["padding_ratio"]
    path = _write_config(tmp_path, data)
    region = load_region_config(path)
    assert region.padding_ratio == DEFAULT_PADDING_RATIO


def test_signature_region_is_frozen():
    region = SignatureRegion(x=0.1, y=0.1, w=0.1, h=0.1, canonical_width=100, canonical_height=100)
    with pytest.raises(Exception):
        region.x = 0.5  # type: ignore[misc]
