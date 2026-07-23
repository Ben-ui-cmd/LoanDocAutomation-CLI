from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from sigform.utils.logging_setup import LOG_FILENAME, _handle_uncaught_exception, setup_logging


def test_setup_logging_creates_log_directory(tmp_path):
    log_dir = tmp_path / "logs"
    setup_logging(log_dir)
    assert log_dir.exists()


def test_setup_logging_returns_expected_log_path(tmp_path):
    log_dir = tmp_path / "logs"
    log_path = setup_logging(log_dir)
    assert log_path == log_dir / LOG_FILENAME


def test_setup_logging_writes_info_messages_to_file(tmp_path):
    log_path = setup_logging(tmp_path)
    logger = logging.getLogger("sigform")
    logger.info("hello from test")

    content = log_path.read_text(encoding="utf-8")
    assert "hello from test" in content


def test_setup_logging_console_handler_level_is_warning(tmp_path):
    setup_logging(tmp_path)
    logger = logging.getLogger("sigform")
    console_handlers = [h for h in logger.handlers if not isinstance(h, RotatingFileHandler)]
    assert console_handlers[0].level == logging.WARNING


def test_setup_logging_file_handler_level_is_debug(tmp_path):
    setup_logging(tmp_path)
    logger = logging.getLogger("sigform")
    file_handlers = [h for h in logger.handlers if isinstance(h, RotatingFileHandler)]
    assert file_handlers[0].level == logging.DEBUG


def test_setup_logging_file_handler_has_expected_rotation_settings(tmp_path):
    setup_logging(tmp_path)
    logger = logging.getLogger("sigform")
    file_handlers = [h for h in logger.handlers if isinstance(h, RotatingFileHandler)]
    assert file_handlers[0].maxBytes == 1_000_000
    assert file_handlers[0].backupCount == 3


def test_setup_logging_is_idempotent_across_repeated_calls(tmp_path):
    setup_logging(tmp_path)
    setup_logging(tmp_path)
    logger = logging.getLogger("sigform")
    assert len(logger.handlers) == 2


def test_setup_logging_does_not_propagate_to_root(tmp_path):
    setup_logging(tmp_path)
    logger = logging.getLogger("sigform")
    assert logger.propagate is False


def test_uncaught_exception_hook_logs_critical_record(tmp_path, monkeypatch):
    log_path = setup_logging(tmp_path)
    monkeypatch.setattr(sys, "__excepthook__", lambda *_: None)

    try:
        raise RuntimeError("boom")
    except RuntimeError:
        exc_type, exc_value, exc_tb = sys.exc_info()

    _handle_uncaught_exception(exc_type, exc_value, exc_tb)

    content = log_path.read_text(encoding="utf-8")
    assert "CRITICAL" in content
    assert "Unhandled exception" in content


def test_uncaught_exception_hook_passes_through_keyboard_interrupt(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "__excepthook__", lambda *args: calls.append(args))

    try:
        raise KeyboardInterrupt()
    except KeyboardInterrupt:
        exc_type, exc_value, exc_tb = sys.exc_info()

    _handle_uncaught_exception(exc_type, exc_value, exc_tb)

    assert len(calls) == 1
