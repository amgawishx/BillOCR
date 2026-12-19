"""Mask-aware grayscale enhancement for OCR: denoise, CLAHE, detail-weighted
blend of an aggressive and a gentle rendition, then unsharp deblur.
"""

from __future__ import annotations

import cv2
import numpy as np

_DENOISE_H = 6
_CLAHE_CLIP = 3.0
_CLAHE_GRID = (8, 8)
_GAIN, _BIAS = 1.05, 10
_STRETCH_PCTS = (2, 98)
_DETAIL_PCT = 95
_DEBLUR_SIGMA = 2.5
_PERCENTILE_MAX_SAMPLES = 1_000_000

# Computed once at import; the original implementation recomputed this
# with a Python loop on every call.
_GAMMA_LUT = (np.power(np.arange(256) / 255.0, 1.0 / 1.15) * 255).astype(np.uint8)
_BLACKHAT_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))


def unsharp_mask(gray: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    """Unsharp masking: ``gray * (1 + amount) - blur(gray, sigma) * amount``."""
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(gray, 1.0 + amount, blurred, -amount, 0)


def deblur(gray: np.ndarray, sigma: float = _DEBLUR_SIGMA) -> np.ndarray:
    """Final mild unsharp pass (amount 0.5) to recover edge crispness."""
    return unsharp_mask(gray, sigma, 0.5)


def _percentiles(
    arr: np.ndarray, pcts, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    """Computes percentiles over valid pixels, with deterministic
    subsampling for very large inputs.

    Strided sampling caps the partition cost at approximately 1M values;
    the error on 2/98/95-percentile estimates is negligible for tone
    mapping.
    """
    if valid_mask is not None and valid_mask.shape == arr.shape and valid_mask.any():
        values = arr[valid_mask > 0]
    else:
        values = arr.ravel()
    if values.size > _PERCENTILE_MAX_SAMPLES:
        step = values.size // _PERCENTILE_MAX_SAMPLES + 1
        values = values[::step]
    return np.percentile(values, pcts)


def _contrast_stretch(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Maps [lo, hi] -> [0, 255] with clipping, via a 256-entry LUT.

    The input is uint8, so a LUT is exactly equivalent to per-pixel float
    computation while executing in C without full-frame float temporaries.
    """
    if hi <= lo:
        return img
    lut = np.clip(
        (np.arange(256, dtype=np.float64) - lo) * (255.0 / (hi - lo)), 0, 255
    ).astype(np.uint8)
    return cv2.LUT(img, lut)


def enhance_document(
    gray: np.ndarray, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    """Produces an OCR-friendly grayscale rendition of the bill.

    Pipeline: NLM denoise -> CLAHE -> unsharp -> gamma/brighten -> percentile
    stretch ("aggressive"), blended with a gently stretched denoised image
    ("gentle") using a black-hat detail weight, so that text regions receive
    the aggressive treatment while flat paper remains smooth.

    Args:
        gray: Single-channel uint8 image.
        valid_mask: Optional bill mask; tone statistics ignore background.

    Returns:
        Enhanced uint8 grayscale image.
    """
    denoised = cv2.fastNlMeansDenoising(
        gray, h=_DENOISE_H, templateWindowSize=7, searchWindowSize=21
    )
    clahe = cv2.createCLAHE(clipLimit=_CLAHE_CLIP, tileGridSize=_CLAHE_GRID)
    contrasted = clahe.apply(denoised)
    sharpened = unsharp_mask(contrasted, sigma=1.0, amount=1.0)
    brightened = cv2.convertScaleAbs(
        cv2.LUT(sharpened, _GAMMA_LUT), alpha=_GAIN, beta=_BIAS
    )

    lo, hi = _percentiles(brightened, _STRETCH_PCTS, valid_mask)
    enhanced = _contrast_stretch(brightened, float(lo), float(hi))
    lo_g, hi_g = _percentiles(denoised, _STRETCH_PCTS, valid_mask)
    gentle = cv2.convertScaleAbs(
        _contrast_stretch(denoised, float(lo_g), float(hi_g)),
        alpha=_GAIN,
        beta=_BIAS,
    )

    blackhat = cv2.morphologyEx(denoised, cv2.MORPH_BLACKHAT, _BLACKHAT_KERNEL)
    detail = cv2.GaussianBlur(blackhat, (11, 11), 0)
    detail_p95 = float(_percentiles(detail, _DETAIL_PCT, valid_mask))
    weight = np.clip(detail / (detail_p95 + 1e-5), 0, 1).astype(np.float32)

    # g + (e - g) * w == e*w + g*(1-w), with fewer temporaries. The result is
    # a convex combination of two [0, 255] images, so no clipping is needed.
    gentle_f = gentle.astype(np.float32)
    blended = gentle_f + (enhanced.astype(np.float32) - gentle_f) * weight
    return blended.astype(np.uint8)
