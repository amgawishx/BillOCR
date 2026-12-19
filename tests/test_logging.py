"""Logging setup: explicit, idempotent, and resolved relative to the CWD or
environment - never relative to the package.

pytest attaches its own handlers to the root logger (capture handlers and, on
Windows, a NUL file handler), so each test executes against a cleared handler
list and restores that list afterwards."""

import logging
from pathlib import Path

from billocr._logging import setup_logging


def _clear_root_handlers():
    root = logging.getLogger()
    saved = list(root.handlers)
    root.handlers.clear()
    return saved


def _restore(saved):
    logging.getLogger().handlers[:] = saved


def _file_handlers():
    return [h for h in logging.getLogger().handlers if isinstance(h, logging.FileHandler)]


def _stream_handlers():
    return [
        h
        for h in logging.getLogger().handlers
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
    ]


def test_setup_adds_one_stream_and_one_file_idempotently(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BILL_OCR_LOG_FILE", raising=False)
    saved = _clear_root_handlers()
    try:
        setup_logging()
        after_first = list(logging.getLogger().handlers)
        setup_logging()  # idempotent: a second call adds no further handlers
        assert logging.getLogger().handlers == after_first
        assert len(_stream_handlers()) == 1
        files = _file_handlers()
        assert len(files) == 1
        assert Path(files[0].baseFilename) == tmp_path / "bill_ocr.log"
    finally:
        _restore(saved)


def test_log_file_env_override(tmp_path, monkeypatch):
    custom = tmp_path / "custom.log"
    monkeypatch.setenv("BILL_OCR_LOG_FILE", str(custom))
    saved = _clear_root_handlers()
    try:
        setup_logging()
        files = _file_handlers()
        assert len(files) == 1
        assert Path(files[0].baseFilename) == custom
    finally:
        _restore(saved)


def test_utf8_encoding_on_the_file_handler(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BILL_OCR_LOG_FILE", raising=False)
    saved = _clear_root_handlers()
    try:
        setup_logging()
        handler = _file_handlers()[0]
        encoding = getattr(getattr(handler, "stream", None), "encoding", "")
        assert encoding.lower() in ("utf-8", "utf8")
    finally:
        _restore(saved)
