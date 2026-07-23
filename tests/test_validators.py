from __future__ import annotations

import pytest

from sigform.utils.validators import (
    ValidationError,
    validate_image_file,
    validate_input_dir,
    validate_output_dir,
    validate_padding_ratio,
    validate_template_path,
)


# ---------------------------------------------------------------------------
# validate_input_dir
# ---------------------------------------------------------------------------


def test_validate_input_dir_accepts_existing_directory(tmp_path):
    assert validate_input_dir(tmp_path) == tmp_path


def test_validate_input_dir_missing_raises(tmp_path):
    with pytest.raises(ValidationError):
        validate_input_dir(tmp_path / "does_not_exist")


def test_validate_input_dir_rejects_a_file(tmp_path):
    file_path = tmp_path / "file.txt"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_input_dir(file_path)


# ---------------------------------------------------------------------------
# validate_template_path
# ---------------------------------------------------------------------------


def test_validate_template_path_accepts_docx_file(tmp_path):
    path = tmp_path / "template.docx"
    path.write_bytes(b"fake docx bytes")
    assert validate_template_path(path) == path


def test_validate_template_path_missing_raises(tmp_path):
    with pytest.raises(ValidationError):
        validate_template_path(tmp_path / "missing.docx")


def test_validate_template_path_rejects_directory(tmp_path):
    with pytest.raises(ValidationError):
        validate_template_path(tmp_path)


def test_validate_template_path_rejects_non_docx_extension(tmp_path):
    path = tmp_path / "template.txt"
    path.write_text("hi", encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_template_path(path)


def test_validate_template_path_accepts_uppercase_extension(tmp_path):
    path = tmp_path / "TEMPLATE.DOCX"
    path.write_bytes(b"fake")
    assert validate_template_path(path) == path


# ---------------------------------------------------------------------------
# validate_output_dir
# ---------------------------------------------------------------------------


def test_validate_output_dir_creates_missing_directory(tmp_path):
    output_dir = tmp_path / "nested" / "output"
    result = validate_output_dir(output_dir)
    assert result == output_dir
    assert output_dir.exists()


def test_validate_output_dir_accepts_existing_directory(tmp_path):
    assert validate_output_dir(tmp_path) == tmp_path


def test_validate_output_dir_rejects_existing_file(tmp_path):
    file_path = tmp_path / "already_a_file"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_output_dir(file_path)


def test_validate_output_dir_does_not_create_when_create_false(tmp_path):
    output_dir = tmp_path / "should_not_exist"
    validate_output_dir(output_dir, create=False)
    assert not output_dir.exists()


# ---------------------------------------------------------------------------
# validate_padding_ratio
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0.0, 0.15, 0.5, 1.0, "0.3"])
def test_validate_padding_ratio_accepts_valid_values(value):
    result = validate_padding_ratio(value)
    assert 0.0 <= result <= 1.0


@pytest.mark.parametrize("value", [-0.01, -1.0, 1.01, 5.0])
def test_validate_padding_ratio_rejects_out_of_range_values(value):
    with pytest.raises(ValidationError):
        validate_padding_ratio(value)


def test_validate_padding_ratio_rejects_non_numeric_string():
    with pytest.raises(ValidationError):
        validate_padding_ratio("not-a-number")


def test_validate_padding_ratio_rejects_nan():
    with pytest.raises(ValidationError):
        validate_padding_ratio(float("nan"))


def test_validate_padding_ratio_rejects_none():
    with pytest.raises(ValidationError):
        validate_padding_ratio(None)


# ---------------------------------------------------------------------------
# validate_image_file
# ---------------------------------------------------------------------------


def test_validate_image_file_accepts_existing_file(tmp_path):
    path = tmp_path / "scan.png"
    path.write_bytes(b"fake")
    assert validate_image_file(path) == path


def test_validate_image_file_missing_raises(tmp_path):
    with pytest.raises(ValidationError):
        validate_image_file(tmp_path / "missing.png")


def test_validate_image_file_rejects_directory(tmp_path):
    with pytest.raises(ValidationError):
        validate_image_file(tmp_path)
