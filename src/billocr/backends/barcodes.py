"""Pixel-level barcode scanning: the orthogonal third vote.

Text readers fail alike under shared artifacts (glare, tilted paper,
cursive-ambiguous digits); a barcode read from pixels does not share those
failure modes. decode_barcodes() extracts every readable symbol payload from
one image file for apply_barcode_truth() arbitration downstream.

Engines, probed in order:
1. zxing-cpp (``pip install zxing-cpp``, part of the [local] extra) - the
   reference 1D/2D decoder lineage (OpenCV's own barcode work references
   ZXing); used when importable. Wheel integrity verified 2026-12-18: it
   decodes spec-faithful synthetic EAN-13s through every input route,
   including large symbols the bundled detector misses.
2. OpenCV's bundled ``cv2.barcode.BarcodeDetector`` (already a dependency
   of the [local] extra) - measured limitation (2026-12-18, OpenCV 4.10 and
   5.0.0): it decodes clean synthetic EAN-13s only within a narrow
   small-pitch band (native ~2px modules); larger renders, JPEG/noise
   variants, and downscale ladders yield no decodes.

Corpus measurement (same date): on three WhatsApp-compressed phone photos
of Arabic pharmacy/retail receipts - where visual inspection confirmed that
striped symbols and QRs were present and nominally sharp - neither engine
returned a single decode or even a failed-candidate position, across
full-frame reads, scale ladders, banded crops upscaled 2-4x, denoising, and
EXIF-transpose-aware input. At approximately 2px/module after recompression
these symbols fall below blind-scan readability; the feature activates on
captures whose symbols survive compression (higher-resolution photos,
native digital invoices, preprocessing-pass output). Scan silence never
degrades the textual pipeline.

Failure of either engine yields []; callers interpret that as "no pixel
evidence".
"""

import logging
from pathlib import Path

LOGGER = logging.getLogger("barcodes")

_detector = None
_warned_no_engine = False


def _dedupe(seq) -> list[str]:
    """Strips whitespace, removes empty entries, and deduplicates while
    preserving first-seen order."""
    seen: dict[str, None] = {}
    for s in seq:
        s = (s or "").strip()
        if s and s not in seen:
            seen[s] = None
    return list(seen)


def _cv2_frame(path: Path):
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"image unreadable by cv2: {path}")
    return img


def _via_zxing(path: Path) -> list[str]:
    import zxingcpp

    res = zxingcpp.read_barcodes(_cv2_frame(path), try_denoise=True)
    return _dedupe(getattr(r, "text", "") for r in res)


# Measured working band of the bundled detector: candidate scales are
# traversed per image (INTER_AREA prevents thin bars from aliasing at
# reduced sizes).
_LADDER = (1.0, 0.5, 0.25, 0.125)


def _cv2_detector():
    global _detector
    if _detector is None:
        import cv2

        _detector = cv2.barcode.BarcodeDetector()
    return _detector


def _via_cv2(path: Path) -> list[str]:
    import cv2

    img = _cv2_frame(path)
    det = _cv2_detector()
    out: list[str] = []
    for factor in _LADDER:
        frame = (
            img
            if factor == 1.0
            else cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        )
        try:
            _ok, info, _types, _points = det.detectAndDecodeWithType(frame)
        except Exception:
            continue  # a scale the detector cannot process must not invalidate the scan
        out.extend(t for t in info if t)
        if out:
            break
    return _dedupe(out)


def decode_barcodes(image) -> list[str]:
    """Every barcode payload readable from one image file, deduplicated in
    order.

    Never raises: an absent engine, an unreadable file, or a detector
    failure all yield [] (logged once at info level when no engine is
    installed), and the caller's textual codes remain unamended.
    """
    global _warned_no_engine
    path = Path(image)
    try:
        import zxingcpp  # noqa: F401 - presence probe only

        try:
            return _via_zxing(path)
        except Exception as e:
            LOGGER.debug("zxing-cpp scan failed (%s); trying OpenCV", type(e).__name__)
    except ImportError:
        pass
    try:
        return _via_cv2(path)
    except Exception as e:
        if not _warned_no_engine:
            _warned_no_engine = True
            LOGGER.info(
                "pixel barcode scanning unavailable (%s: %s); textual codes stand unamended",
                type(e).__name__,
                e,
            )
        return []