"""End-to-end bill extraction and the async batch API.

Per photo: YOLOS ROI detection -> BiRefNet bill mask -> perspective unwrap
(rotation/stretch fallback) -> physical flattening -> hole inpaint ->
mask-aware enhancement -> unsharp deblur. The two models are ANN request
backends reached via ``ImageRequest`` calls.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from billocr.backends.image_models import birefnet_segment, yolos_detect
from billocr.schemas.request_types import ImageRequest, ImageRequestContent

from .diagnostics import DiagnosticRecorder
from .enhance import deblur, enhance_document
from .flatten import EDGE_SMOOTH, flatten_document
from .geometry import (
    apply_mask_and_crop,
    estimate_rotation_deg,
    horizontal_stretch,
    inpaint_holes,
    is_landscape,
    rotate_expand,
    tight_crop,
    unwrap_perspective,
)

LOGGER = logging.getLogger("billocr.preprocess")

SUPPORTED_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})


class BillExtractor:
    """Stateless-per-call bill extraction; safe to share across threads.

    Args:
        diagnose_dir: If set, render up to ``max_diagnose`` debug sheets here.
        flatten: Enable the physical-flattening stage.
        max_diagnose: Diagnostic budget for this extractor's lifetime.
    """

    def __init__(
        self,
        diagnose_dir: Path | str | None = None,
        flatten: bool = True,
        max_diagnose: int = 5,
    ):
        self.flatten = bool(flatten)
        self._recorder = (
            DiagnosticRecorder(diagnose_dir, budget=max_diagnose)
            if diagnose_dir
            else None
        )

    def _segment(self, path: Path) -> tuple[np.ndarray, np.ndarray, tuple]:
        """Loads the photo and composites the ROI-level BiRefNet mask full-frame."""
        with Image.open(path) as pil:
            rgb = np.asarray(pil.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        roi, (rx1, ry1, rx2, ry2) = yolos_detect(
            ImageRequest(
                role="user",
                content=[ImageRequestContent(type="yolos", image=str(path))],
            )
        )
        roi_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        roi_mask = birefnet_segment(roi_pil)

        h, w = bgr.shape[:2]
        x0, y0 = max(rx1, 0), max(ry1, 0)
        x1, y1 = min(rx2, w), min(ry2, h)
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[y0:y1, x0:x1] = roi_mask[y0 - ry1 : y1 - ry1, x0 - rx1 : x1 - rx1]
        return bgr, full_mask, (rx1, ry1, roi_mask)

    def _unwrap(
        self, bgr: np.ndarray, full_mask: np.ndarray, path: Path, roi: tuple
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Homography unwrap, or rotation + horizontal-stretch fallback."""
        unwrapped = unwrap_perspective(bgr, full_mask)
        if unwrapped is not None:
            return *unwrapped, "homography (bounds from mask)"

        rx1, ry1, roi_mask = roi
        theta = estimate_rotation_deg(roi_mask, (rx1, ry1))
        img_rot, mask_rot = rotate_expand(bgr, full_mask, theta - 90)
        if is_landscape(mask_rot):
            img_rot, mask_rot = rotate_expand(bgr, full_mask, 90 - theta)
        img_c, mask_c = tight_crop(img_rot, mask_rot)
        img_u, mask_u, _ = horizontal_stretch(img_c, mask_c, EDGE_SMOOTH)
        img_u = inpaint_holes(img_u, mask_u)
        img_u, mask_u = apply_mask_and_crop(img_u, mask_u)
        LOGGER.warning("%s: no clean quad — using stretch fallback + mask", path.name)
        return img_u, mask_u, "stretch-fallback + mask"

    def extract(self, image: Path | str) -> np.ndarray:
        """Extracts, flattens, and enhances one bill photo.

        Args:
            image: Path to a photograph containing a bill.

        Returns:
            Enhanced grayscale uint8 image of the rectified bill.
        """
        path = Path(image)
        bgr, full_mask, roi = self._segment(path)
        img_u, mask_u, method = self._unwrap(bgr, full_mask, path, roi)
        stage1 = img_u

        claimed = self._recorder.claim() if self._recorder else False
        info: dict = {}
        if self.flatten:
            img_u, mask_u, info = flatten_document(img_u, mask_u, debug=claimed)
            if info.get("flattened"):
                method += " + mesh-flatten"
        if claimed:
            self._recorder.render(
                path.stem,
                bgr=bgr,
                full_mask=full_mask,
                stage1=stage1,
                output=img_u,
                output_mask=mask_u,
                method=method,
                info=info,
            )

        gray = enhance_document(
            cv2.cvtColor(img_u, cv2.COLOR_BGR2GRAY), valid_mask=mask_u
        )
        return deblur(gray)


_default_extractor: BillExtractor | None = None
_extractor_lock = threading.Lock()


def load_extractor() -> BillExtractor:
    """Returns the shared default extractor (double-checked locking)."""
    global _default_extractor
    if _default_extractor is None:
        with _extractor_lock:
            if _default_extractor is None:
                _default_extractor = BillExtractor()
    return _default_extractor


async def preprocess_images(
    images: Sequence[Path],
    workers: int = 1,
    extractor: BillExtractor | None = None,
) -> list[np.ndarray | None]:
    """Preprocesses a batch concurrently, preserving input order.

    A semaphore bounds in-flight ``asyncio.to_thread`` calls, replacing the
    former queue/producer/sentinel machinery. OpenCV/NumPy release the GIL
    during computationally heavy operations and the ANN backends are
    I/O-bound, so threads are effective.

    Args:
        images: Image paths to process.
        workers: Maximum concurrent extractions (clamped to batch size).
        extractor: Optional configured extractor; defaults to the singleton.

    Returns:
        One result per input (None where extraction failed), in input order.
    """
    paths = list(images)
    if not paths:
        return []
    workers = max(1, min(int(workers), len(paths)))
    extractor = extractor or load_extractor()
    semaphore = asyncio.Semaphore(workers)
    total = len(paths)
    completed = 0
    LOGGER.info("preprocess_images: %d image(s), %d worker(s)", total, workers)

    async def run_one(path: Path) -> np.ndarray | None:
        nonlocal completed
        async with semaphore:
            started = time.monotonic()
            try:
                result = await asyncio.to_thread(extractor.extract, path)
            except Exception:
                completed += 1  # event-loop side: no lock needed
                LOGGER.exception("[%d/%d] %s: failed", completed, total, path.name)
                return None
            completed += 1
            LOGGER.info(
                "[%d/%d] %s: ok (%.1fs)",
                completed,
                total,
                path.name,
                time.monotonic() - started,
            )
            return result

    return list(await asyncio.gather(*(run_one(p) for p in paths)))
