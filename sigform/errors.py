from __future__ import annotations


class SigFormError(Exception):
    """Root exception for every error raised by the sigform package."""


class FormDetectionError(SigFormError):
    """Raised when a scanned form's page/border cannot be located or
    normalized reliably."""


class NoSignatureDetectedError(SigFormError):
    """Raised when no ink survives the signature-extraction filtering
    inside the configured region of interest."""


class TemplateError(SigFormError):
    """Raised when the docx template is missing the signature placeholder,
    has it more than once, or otherwise cannot be filled in."""


class ConfigError(SigFormError):
    """Raised when a region-of-interest configuration file is missing keys
    or has values outside their valid range."""
