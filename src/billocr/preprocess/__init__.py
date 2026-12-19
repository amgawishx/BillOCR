"""Image preprocessing for the invoice pipeline (CV only).

Each bill photo: YOLOS ROI detection -> BiRefNet bill mask -> perspective
unwrap (rotation fallback) -> physical flattening (per-row-affine edge
rectification + skew-aware baseline straightening, composed into one dense
2-D warp guaranteed non-folding) -> hole inpainting -> mask-aware enhancement
-> unsharp deblurring.

Public API:
    BillExtractor, load_extractor, preprocess_images, enhance_document, ...

CLI: ``python -m billocr.preprocess PATH... [-o DIR] [--workers N]
      [--diagnose DIR] [--no-flatten] [--limit N]``
"""

from __future__ import annotations

import logging

from .enhance import deblur, enhance_document, unsharp_mask
from .flatten import flatten_document
from .geometry import (
    horizontal_stretch,
    order_corners,
    rotate_expand,
    unwrap_perspective,
)
from .pipeline import (
    SUPPORTED_EXTS,
    BillExtractor,
    load_extractor,
    preprocess_images,
)

LOGGER = logging.getLogger("billocr.preprocess")

__all__ = [
    "BillExtractor",
    "LOGGER",
    "SUPPORTED_EXTS",
    "deblur",
    "enhance_document",
    "flatten_document",
    "horizontal_stretch",
    "load_extractor",
    "order_corners",
    "preprocess_images",
    "rotate_expand",
    "unsharp_mask",
    "unwrap_perspective",
]
