"""Explicit logging setup for the BillOCR entry points.

Library imports perform no logging side effects; every CLI entry point calls
``setup_logging()`` once at startup. The log file defaults to ``./bill_ocr.log``
(the working directory) and is overridable with ``$BILL_OCR_LOG_FILE`` -
never a path derived from the installed package location.
"""

import logging
import os
from pathlib import Path

LOG_FORMAT = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
DEFAULT_LOG_FILE = "bill_ocr.log"


def setup_logging(level: int = logging.INFO) -> None:
    """Attaches one stderr stream handler and one file handler to the root
    logger, idempotently (repeated invocations are safe; duplicates are
    eliminated by handler kind / resolved file path). File output is utf-8
    encoded: the Windows default locale cannot represent the Arabic text
    present in bill data."""
    root = logging.getLogger()
    root.setLevel(level)
    has_stream = any(
        isinstance(h, logging.StreamHandler)
        and not isinstance(h, logging.FileHandler)
        for h in root.handlers
    )
    if not has_stream:
        stream = logging.StreamHandler()
        stream.setFormatter(logging.Formatter(LOG_FORMAT))
        root.addHandler(stream)
    log_path = Path(os.environ.get("BILL_OCR_LOG_FILE", DEFAULT_LOG_FILE))
    already = any(
        isinstance(h, logging.FileHandler)
        and os.path.abspath(h.baseFilename) == os.path.abspath(str(log_path))
        for h in root.handlers
    )
    if not already:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        root.addHandler(file_handler)