from __future__ import annotations

from pathlib import Path

from sigform.errors import SigFormError

MIN_PADDING_RATIO = 0.0
MAX_PADDING_RATIO = 1.0


class ValidationError(SigFormError):
    """Raised when a CLI argument fails validation before any file is
    read or written."""


def validate_input_dir(path: str | Path) -> Path:
    """Validate that ``path`` exists and is a directory containing scans
    to process. Raises before any file in it is touched."""
    input_dir = Path(path)

    if not input_dir.exists():
        raise ValidationError(f"Input directory not found: '{path}'.")
    if not input_dir.is_dir():
        raise ValidationError(f"'{path}' is a file, not a directory.")

    return input_dir


def validate_image_file(path: str | Path) -> Path:
    """Validate that ``path`` exists and is a file before it is opened as
    an image (used by the ``inspect`` subcommand, which operates on a
    single scan rather than a whole folder)."""
    image_path = Path(path)

    if not image_path.exists():
        raise ValidationError(f"Image file not found: '{path}'.")
    if image_path.is_dir():
        raise ValidationError(f"'{path}' is a directory, not an image file.")

    return image_path


def validate_template_path(path: str | Path) -> Path:
    """Validate that ``path`` exists, is a file, and looks like a .docx
    template before it is opened."""
    template_path = Path(path)

    if not template_path.exists():
        raise ValidationError(f"Template file not found: '{path}'.")
    if template_path.is_dir():
        raise ValidationError(f"'{path}' is a directory, not a template file.")
    if template_path.suffix.lower() != ".docx":
        raise ValidationError(f"'{path}' does not look like a .docx template file.")

    return template_path


def validate_output_dir(path: str | Path, *, create: bool = True) -> Path:
    """Validate that ``path`` is usable as an output directory, creating
    it (and any missing parents) unless ``create`` is False, e.g. for a
    dry run that must not touch the filesystem."""
    output_dir = Path(path)

    if output_dir.exists() and not output_dir.is_dir():
        raise ValidationError(f"'{path}' is a file, not a directory.")

    if create:
        output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


def validate_padding_ratio(value: float | str) -> float:
    """Validate a padding ratio (fraction of ROI size to expand by, or the
    fixed-pixel ink-box padding ratio). Must be between 0 and 1 inclusive."""
    try:
        ratio = float(value)
    except (TypeError, ValueError) as err:
        raise ValidationError(f"'{value}' is not a valid padding ratio.") from err

    if ratio != ratio:  # NaN check without importing math
        raise ValidationError("Padding ratio must not be NaN.")
    if ratio < MIN_PADDING_RATIO or ratio > MAX_PADDING_RATIO:
        raise ValidationError(
            f"Padding ratio must be between {MIN_PADDING_RATIO} and "
            f"{MAX_PADDING_RATIO}, got {ratio}."
        )

    return ratio
