"""Shared test setup: the src/ path entry that permits execution from a
checkout without installation, logging isolation that prevents handler
propagation between tests."""

import logging
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pytest


@pytest.fixture(autouse=True)
def pin_quality_mode(monkeypatch):
    """Neutralize an ambient BILL_OCR_BRANCHES so the mode-default tests
    exercise the architectural default regardless of the shell that runs
    the suite."""
    monkeypatch.delenv("BILL_OCR_BRANCHES", raising=False)


@pytest.fixture(autouse=True)
def clean_logging():
    """Restore the root logger's handlers and level after every test."""
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    yield
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)