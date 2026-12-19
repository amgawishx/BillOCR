"""CLI entry point: ``python -m billocr.preprocess PATH... [options]``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Iterable

import cv2

from billocr._logging import setup_logging
from .pipeline import (
    LOGGER,
    SUPPORTED_EXTS,
    BillExtractor,
    preprocess_images,
)

def collect_images(inputs: Iterable[Path]) -> list[Path]:
    """Expands files/directories to a deduplicated, order-preserving list.

    Deduplication is by resolved path; only supported extensions are kept.

    Raises:
        FileNotFoundError: If an input path does not exist.
    """
    candidates: list[Path] = []
    for raw in inputs:
        if raw.is_dir():
            candidates.extend(sorted(p for p in raw.iterdir() if p.is_file()))
        elif raw.is_file():
            candidates.append(raw)
        else:
            raise FileNotFoundError(f"no such file or directory: {raw}")
    unique: dict[Path, Path] = {}
    for path in candidates:
        if path.suffix.lower() in SUPPORTED_EXTS:
            unique.setdefault(path.resolve(), path)
    return list(unique.values())


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="billocr.preprocess",
        description="Extract, flatten and enhance bills from photographs.",
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="files or directories")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="maximum images to process; 0 means no limit")
    parser.add_argument("--diagnose", metavar="DIR", type=Path, default=None)
    parser.add_argument("--no-flatten", action="store_true")
    return parser.parse_args()


def main() -> int:
    setup_logging()
    args = _parse_args()
    try:
        images = collect_images(args.inputs)
    except FileNotFoundError as exc:
        LOGGER.error("%s", exc)
        return 2
    if not images:
        LOGGER.error("no input images found")
        return 2
    if args.limit > 0:
        images = images[: args.limit]

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.diagnose:
        args.diagnose.mkdir(parents=True, exist_ok=True)

    # Construct a configured extractor instead of mutating a shared singleton.
    extractor = BillExtractor(diagnose_dir=args.diagnose, flatten=not args.no_flatten)

    started = time.monotonic()
    LOGGER.info("processing %d image(s) with %d worker(s)", len(images), args.workers)
    results = asyncio.run(
        preprocess_images(images, workers=args.workers, extractor=extractor)
    )
    n_ok = 0
    for path, img in zip(images, results):
        if img is None:
            continue
        if cv2.imwrite(str(out_dir / f"{path.stem}_extracted.jpg"), img):
            n_ok += 1
        else:
            LOGGER.error("failed to write output for %s", path.name)
    LOGGER.info(
        "done in %.1fs: %d/%d preprocessed -> %s",
        time.monotonic() - started,
        n_ok,
        len(images),
        out_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
