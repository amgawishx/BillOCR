"""Console entry point (``billocr``): argument parsing, .env loading and
logging setup, then the queue pipeline runs.

Configuration comes from BILL_OCR_* environment variables (.env.example
documents each one); a .env file in the working directory is loaded
automatically when python-dotenv is installed - before any billocr import,
because the backend configuration constants read the environment at import
time.
"""

import argparse
import sys
from pathlib import Path


def main() -> int:
    """CLI front end: parses arguments, configures the environment and
    logging, delegates to the pipeline, and returns the process exit
    code."""
    parser = argparse.ArgumentParser(
        prog="billocr",
        description=(
            "Batch pipeline: photographed bills/invoices/receipts -> "
            "structured records appended to an Excel workbook."
        ),
    )
    parser.add_argument("source", type=Path, help="image file or folder of images")
    parser.add_argument("target", type=Path, help="existing target workbook (.xlsx)")
    parser.add_argument(
        "--replicas",
        type=int,
        default=1,
        help=(
            "number of parallel items-OCR replicas. The default of 1 is "
            "conservative; the usable count is bounded by available GPU memory."
        ),
    )
    parser.add_argument(
        "--branches",
        choices=["a", "b", "both"],
        default=None,
        help=(
            "quality mode: 'a' runs the deterministic stages only, 'b' the "
            "collapse turn only, 'both' (default) the full dual-reading "
            "cross-validation with compare/merge. Falls back to the "
            "BILL_OCR_BRANCHES environment variable when unset."
        ),
    )
    parser.add_argument(
        "--image-preprocess",
        choices=["true", "false"],
        default=None,
        help=(
            "run the CV preprocessing chain (YOLOS ROI + BiRefNet mask + "
            "perspective unwrap + mesh flattening + enhancement) on every "
            "photo before the OCR lanes; 'false' (default) feeds the "
            "originals. Requires the [local] extra. Falls back to the "
            "BILL_OCR_IMAGE_PREPROCESS environment variable when unset."
        ),
    )
    parser.add_argument(
        "--preprocess-workers",
        type=int,
        default=1,
        help="concurrent extractions when --image-preprocess is true (default 1)",
    )
    parser.add_argument(
        "--no-flatten",
        action="store_true",
        help="skip the mesh-flattening stage (perspective unwrap only)",
    )
    parser.add_argument(
        "--diagnose",
        metavar="DIR",
        type=Path,
        default=None,
        help=(
            "render diagnostic sheets (3x3 panel dashboards, budget 5 per "
            "run) into DIR; needs matplotlib"
        ),
    )
    args = parser.parse_args()

    # .env before any billocr import: the backends' config constants read
    # the environment at import time.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    from billocr._logging import setup_logging

    setup_logging()

    # Deferred for the same reason: importing the pipeline transitively
    # imports the backends.
    from billocr.pipeline import run_batch

    return run_batch(
        args.source,
        args.target,
        args.replicas,
        args.branches,
        image_preprocess=args.image_preprocess,
        preprocess_workers=args.preprocess_workers,
        no_flatten=args.no_flatten,
        diagnose_dir=args.diagnose,
    )


if __name__ == "__main__":
    sys.exit(main())