from __future__ import annotations

import pytest

from sigform.errors import (
    ConfigError,
    FormDetectionError,
    NoSignatureDetectedError,
    SigFormError,
    TemplateError,
)


@pytest.mark.parametrize(
    "exception_class",
    [FormDetectionError, NoSignatureDetectedError, TemplateError, ConfigError],
)
def test_every_domain_exception_is_a_sigform_error(exception_class):
    assert issubclass(exception_class, SigFormError)


def test_sigform_error_is_an_exception():
    assert issubclass(SigFormError, Exception)


@pytest.mark.parametrize(
    "exception_class",
    [SigFormError, FormDetectionError, NoSignatureDetectedError, TemplateError, ConfigError],
)
def test_every_exception_carries_its_message(exception_class):
    with pytest.raises(exception_class, match="something went wrong"):
        raise exception_class("something went wrong")
