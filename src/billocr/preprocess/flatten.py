"""Physical flattening: per-row-affine edge rectification + skew-aware
projection-band baseline straightening, composed into a single dense 2-D
warp that is non-folding by construction (monotone remap in both axes).
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import cv2
import numpy as np

from .geometry import (
    apply_mask_and_crop,
    inpaint_holes,
    normalize_span,
    row_affine_map_x,
)
from .smoothing import moving_average, running_median

LOGGER = logging.getLogger(__name__)

# --- tuning constants -------------------------------------------------------
FLATTEN_MAX_DIM = 4096
EDGE_SMOOTH = 51
FIT_CLIP_SIGMA = 2.5
FIT_ITERS = 6
MIN_INLIER_FRAC = 0.50
TEXT_MIN_WIDTH_FRAC = 0.28
TEXT_MIN_LINES = 3
TEXT_MAX_CORR_FRAC = 0.06
TEXT_MAX_BOW_FRAC = 0.10
BOW_DEAD_FRAC = 0.004
BOW_GAIN_SPAN = 2.0
BOW_COH_LO, BOW_COH_HI = 0.55, 0.80
SKEW_SEARCH_DEG = 20.0
SKEW_MIN_APPLY = 0.3
MARKER_HUE_LO, MARKER_HUE_HI = 35, 100
MARKER_SAT_MIN = 70
MARKER_VAL_MIN = 70

_SKEW_PROFILE_WIDTH = 400
_SKEW_MAX_INK_SAMPLES = 60_000
_BASELINE_SAMPLES = 128
_KERNEL_3X3 = np.ones((3, 3), np.uint8)
_KERNEL_CLOSE_V = np.ones((5, 1), np.uint8)


class PolyFit(NamedTuple):
    """Robust polynomial fit on x normalized to [-1, 1] over [x0, x1]."""

    coef: np.ndarray
    x0: float
    x1: float
    y_lo: float
    y_hi: float


class Baseline(NamedTuple):
    """A detected text baseline: target row, sampled curve, and bow gain."""

    target_y: float
    xs: np.ndarray
    ys: np.ndarray
    gain: float


class _RawLine(NamedTuple):
    fit: PolyFit
    xs: np.ndarray
    bow: np.ndarray
    amp: float


# ---------------------------------------------------------------------------
# robust fitting
# ---------------------------------------------------------------------------
def _robust_polyfit(x: np.ndarray, y: np.ndarray, deg: int) -> PolyFit | None:
    """Iteratively reweighted (sigma-clipped) polynomial fit.

    Fits on x normalized to [-1, 1] for conditioning, then clips residuals
    beyond ``FIT_CLIP_SIGMA`` robust sigmas (MAD-based) for ``FIT_ITERS``
    rounds. Returns None if too few points or too few surviving inliers.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    min_pts = max(deg + 2, 8)
    if x.size < min_pts:
        return None
    x0, x1 = float(x.min()), float(x.max())
    if x1 - x0 < 1e-6:
        return None
    t = (x - x0) / (x1 - x0) * 2.0 - 1.0

    keep = np.ones(x.size, dtype=bool)
    coef = np.polyfit(t, y, deg)
    for _ in range(FIT_ITERS):
        resid = y - np.polyval(coef, t)
        med = float(np.median(resid[keep]))
        mad = float(np.median(np.abs(resid[keep] - med)))
        sigma = max(1.4826 * mad, 1.0)
        new_keep = np.abs(resid - med) <= FIT_CLIP_SIGMA * sigma
        if new_keep.sum() < min_pts or np.array_equal(new_keep, keep):
            break
        keep = new_keep
        coef = np.polyfit(t[keep], y[keep], deg)
    # No post-loop refit: `coef` is already fitted on the final inlier set.
    if keep.mean() < MIN_INLIER_FRAC:
        return None
    return PolyFit(coef, x0, x1, float(y[keep].min()), float(y[keep].max()))


def _fit_t(fit: PolyFit, x: np.ndarray) -> np.ndarray:
    t = (np.asarray(x, dtype=np.float64) - fit.x0) / max(fit.x1 - fit.x0, 1e-6)
    return t * 2.0 - 1.0


def _eval_clipped(fit: PolyFit, x: np.ndarray) -> np.ndarray:
    """Evaluate with t clamped to [-1, 1] and values to the inlier y-range."""
    values = np.polyval(fit.coef, np.clip(_fit_t(fit, x), -1.0, 1.0))
    pad = 0.05 * max(fit.y_hi - fit.y_lo, 1.0)
    return np.clip(values, fit.y_lo - pad, fit.y_hi + pad)


def _eval_full(fit: PolyFit, x: np.ndarray) -> np.ndarray:
    """Evaluate without extrapolation guards (used on the fit's own grid)."""
    return np.polyval(fit.coef, _fit_t(fit, x))


# ---------------------------------------------------------------------------
# mask / ink analysis
# ---------------------------------------------------------------------------
def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Retains only the largest connected foreground component (0/255 mask)."""
    binary = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if n <= 2:
        return binary * 255
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == best, np.uint8(255), np.uint8(0))


def _marker_mask(img: np.ndarray) -> np.ndarray | None:
    """Boolean mask of saturated green-hued highlighter pixels, or None."""
    if img.ndim != 3:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([MARKER_HUE_LO, MARKER_SAT_MIN, MARKER_VAL_MIN], np.uint8)
    upper = np.array([MARKER_HUE_HI, 255, 255], np.uint8)
    return cv2.inRange(hsv, lower, upper) > 0


def estimate_skew(gray: np.ndarray, mask: np.ndarray) -> float:
    """Coarse-to-fine skew search maximizing row-projection variance.

    Instead of warping the image ~50 times, the ink pixel coordinates are
    rotated analytically (same convention as ``cv2.getRotationMatrix2D``) and
    binned with ``np.bincount``; no interpolation or full-frame warps needed.
    """
    h, w = gray.shape[:2]
    scale = _SKEW_PROFILE_WIDTH / max(w, 1)
    sw, sh = max(80, int(w * scale)), max(80, int(h * scale))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    ink = cv2.adaptiveThreshold(
        small,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10,
    )
    ink[small_mask == 0] = 0
    ys, xs = np.nonzero(ink)
    if xs.size == 0:
        return 0.0
    if xs.size > _SKEW_MAX_INK_SAMPLES:  # ranking is invariant to subsampling
        step = xs.size // _SKEW_MAX_INK_SAMPLES + 1
        xs, ys = xs[::step], ys[::step]
    x = xs.astype(np.float64) - sw / 2.0
    y = ys.astype(np.float64) - sh / 2.0

    def score(angle_deg: float) -> float:
        rad = np.deg2rad(angle_deg)
        c, s = np.cos(rad), np.sin(rad)
        xr = c * x + s * y + sw / 2.0
        yr = -s * x + c * y + sh / 2.0
        inside = (xr >= 0) & (xr < sw) & (yr >= 0) & (yr < sh)
        rows = np.bincount(yr[inside].astype(np.int32), minlength=sh)
        return float(np.var(rows))

    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-SKEW_SEARCH_DEG, SKEW_SEARCH_DEG + 0.01, 1.0):
        value = score(float(angle))
        if value > best_score:
            best_score, best_angle = value, float(angle)
    for angle in np.arange(best_angle - 1.0, best_angle + 1.01, 0.25):
        value = score(float(angle))
        if value > best_score:
            best_score, best_angle = value, float(angle)
    return best_angle


def detect_baselines(gray: np.ndarray, mask: np.ndarray) -> list[Baseline]:
    """Projection-band text-line detector, tolerant of strong page bow.

    A bowed line stays inside one horizontal ink band, so bands are found on
    the row projection; each band's ink centroid is robustly fitted, and a
    consensus across lines gates how much of the residual bow is corrected.

    Returns:
        Baselines sorted by target row, deduplicated by minimum gap; empty
        when fewer than ``TEXT_MIN_LINES`` survive.
    """
    h, w = mask.shape[:2]
    ink = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10,
    )
    valid = cv2.erode(mask, _KERNEL_3X3)
    ink[valid == 0] = 0
    if not ink.any():
        return []

    proj = moving_average(ink.sum(axis=1, dtype=np.float64) / 255.0, 3)
    nonzero = proj[proj > 0]
    if nonzero.size == 0:
        return []
    thr = max(3.0, 0.20 * float(np.percentile(nonzero, 90)))
    active = (proj > thr).astype(np.uint8).reshape(h, 1)
    active = cv2.morphologyEx(active, cv2.MORPH_CLOSE, _KERNEL_CLOSE_V)
    active = active.ravel() > 0

    # Run-length detection via diff instead of a row-by-row Python scan.
    edges = np.diff(np.concatenate(([False], active, [False])).astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    raw: list[_RawLine] = []
    for y0, y1 in zip(starts, ends):
        band_h = y1 - y0
        if band_h < 3 or band_h > 0.12 * h:  # skips noise and QR/barcode blocks
            continue
        sub = ink[y0:y1]
        colcnt = sub.sum(axis=0, dtype=np.float64) / 255.0
        cx = np.flatnonzero(colcnt > 0)
        if cx.size < max(16, int(0.15 * w)):
            continue
        if (cx[-1] - cx[0]) < TEXT_MIN_WIDTH_FRAC * w:
            continue
        ys_idx = np.arange(y0, y1, dtype=np.float64)
        colsum = (ys_idx @ sub) / 255.0  # BLAS dot; no band x width temporary
        cy = colsum[cx] / colcnt[cx]
        fit2 = _robust_polyfit(cx, cy, 2)
        fit1 = _robust_polyfit(cx, cy, 1)
        if fit2 is None or fit1 is None:
            continue
        xs_t = np.linspace(cx[0], cx[-1], 64)
        ys2 = _eval_clipped(fit2, xs_t)
        if (ys2.max() - ys2.min()) > TEXT_MAX_BOW_FRAC * h:
            continue
        if abs(ys2[-1] - ys2[0]) > 0.35 * (xs_t[-1] - xs_t[0]):
            continue
        bow = ys2 - _eval_clipped(fit1, xs_t)
        amp = float(np.percentile(np.abs(bow), 95))
        raw.append(_RawLine(fit1, xs_t, bow, amp))
    if len(raw) < TEXT_MIN_LINES:
        return []

    # Consensus bow shape across lines, weighted by |consensus| per column.
    u_grid = np.linspace(0, 1, 33) * (w - 1)
    bows = np.stack([np.interp(u_grid, r.xs, r.bow) for r in raw])
    bows -= bows.mean(axis=1, keepdims=True)
    consensus = np.median(bows, axis=0)
    consensus_amp = float(np.abs(consensus).max())
    weight = np.abs(consensus)
    weight_sum = float(weight.sum()) + 1e-6
    dead = max(1.0, BOW_DEAD_FRAC * h)
    xs_f = np.linspace(0, w - 1, _BASELINE_SAMPLES)

    lines: list[Baseline] = []
    for fit1, xs_t, bow, amp in raw:
        b = np.interp(u_grid, xs_t, bow)
        b -= b.mean()
        agree = float((weight * (np.sign(b) == np.sign(consensus))).sum())
        coherence = float(
            np.clip(
                (agree / weight_sum - BOW_COH_LO) / (BOW_COH_HI - BOW_COH_LO),
                0,
                1,
            )
        )
        if consensus_amp < 0.5 * dead:
            coherence = 0.0
        amp_gate = float(np.clip((amp - dead) / (BOW_GAIN_SPAN * dead), 0, 1))
        gain = amp_gate * coherence
        ys_f = _eval_full(fit1, xs_f) + gain * np.interp(xs_f, xs_t, bow)
        lines.append(Baseline(float(np.median(ys_f)), xs_f, ys_f, gain))

    lines.sort(key=lambda ln: ln.target_y)
    kept: list[Baseline] = []
    min_gap = max(5.0, 0.010 * h)
    for line in lines:
        if kept and line.target_y - kept[-1].target_y < min_gap:
            continue
        kept.append(line)
    return kept if len(kept) >= TEXT_MIN_LINES else []


def edge_profiles(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Smoothed left/right page-edge x-position per row, fully vectorized.

    First/last foreground column per row come from ``argmax`` on the binary
    mask (and its reverse); missing rows are interpolated, then the profiles
    are median- and box-smoothed. Returns None with fewer than 8 valid rows.
    """
    binary = mask > 0
    h, w = binary.shape
    valid = np.flatnonzero(binary.any(axis=1))
    if valid.size < 8:
        return None
    left = np.argmax(binary, axis=1).astype(np.float32)
    right = (w - 1 - np.argmax(binary[:, ::-1], axis=1)).astype(np.float32)
    idx = np.arange(h)
    left = np.interp(idx, valid, left[valid])
    right = np.interp(idx, valid, right[valid])
    win = max(51, h // 4) | 1
    left = moving_average(running_median(left, win), EDGE_SMOOTH)
    right = np.maximum(
        moving_average(running_median(right, win), EDGE_SMOOTH), left + 1.0
    )
    return left.astype(np.float32), right.astype(np.float32)


def _resample_curves(
    curves: np.ndarray, grid: np.ndarray, x_new: np.ndarray
) -> np.ndarray:
    """Interpolates every row of ``curves`` (shared ``grid``) at ``x_new``.

    One searchsorted + gather replaces one ``np.interp`` call per baseline.
    Exact for x_new within the grid range (endpoints included).
    """
    j = np.clip(np.searchsorted(grid, x_new) - 1, 0, grid.size - 2)
    t = ((x_new - grid[j]) / (grid[j + 1] - grid[j])).astype(np.float32)
    return curves[:, j] * (1.0 - t) + curves[:, j + 1] * t


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------
def flatten_document(
    img: np.ndarray, mask: np.ndarray, debug: bool = False
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Flatten a photographed bill with a single non-folding dense warp.

    Horizontal: per-row affine edge rectification (no shear), sampled at the
    row-mean vertical warp. Vertical: skew-aware baseline field interpolated
    between detected text lines. Both maps are made monotone with
    ``np.maximum.accumulate`` so the warp cannot fold or tear.

    Args:
        img: BGR uint8 image, already perspective-unwrapped.
        mask: Single-channel uint8 bill mask aligned with ``img``.
        debug: If True, include baselines and dense maps in the info dict.

    Returns:
        (image, mask, info). On any early-exit the inputs are returned
        unchanged and ``info["flattened"]`` is False.
    """
    info = {
        "flattened": False,
        "n_lines": 0,
        "max_corr": 0.0,
        "out_w": 0,
        "bow_gain": 0.0,
        "skew": 0.0,
    }
    h, w = mask.shape[:2]
    if h < 64 or w < 64 or not mask.any():
        return img, mask, info

    clean = cv2.morphologyEx(_largest_component(mask), cv2.MORPH_OPEN, _KERNEL_3X3)
    if not clean.any():
        return img, mask, info

    markers = _marker_mask(img)
    if markers is not None and markers.any():
        img = img.copy()
        img[markers] = 255
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    profiles = edge_profiles(clean)
    if profiles is None:
        return img, mask, info
    left, right = profiles
    span = right - left
    out_w = int(np.ceil(np.percentile(span, 98)))
    out_w = int(np.clip(out_w, 32, FLATTEN_MAX_DIM))
    span = normalize_span(span, out_w)

    skew = estimate_skew(gray, clean)
    info["skew"] = skew
    xs_f = np.linspace(0, w - 1, _BASELINE_SAMPLES)
    if abs(skew) >= SKEW_MIN_APPLY:
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), skew, 1.0)
        gray_rot = cv2.warpAffine(
            gray,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        mask_rot = cv2.warpAffine(
            clean,
            matrix,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        inverse = cv2.invertAffineTransform(matrix)
        lines = []
        for target, xs, ys, gain in detect_baselines(gray_rot, mask_rot):
            pts = np.stack([xs, ys, np.ones_like(xs)], axis=1) @ inverse.T
            order = np.argsort(pts[:, 0])
            ys_f = np.interp(xs_f, pts[order, 0], pts[order, 1])
            lines.append(Baseline(float(np.median(ys_f)), xs_f, ys_f, gain))
    else:
        lines = detect_baselines(gray, clean)

    info["n_lines"] = len(lines)
    if lines:
        info["bow_gain"] = float(np.median([ln.gain for ln in lines]))

    u = np.linspace(0.0, 1.0, out_w, dtype=np.float32)
    x_src = u * (w - 1)
    rows = np.arange(h, dtype=np.float32)
    if len(lines) >= 2:
        targets = np.array([ln.target_y for ln in lines], dtype=np.float64)
        curves = np.stack([ln.ys - ln.target_y for ln in lines])
        curves = _resample_curves(curves.astype(np.float32), lines[0].xs, x_src)
        idx = np.clip(np.searchsorted(targets, rows) - 1, 0, len(lines) - 2)
        t = np.clip(
            (rows - targets[idx]) / np.maximum(targets[idx + 1] - targets[idx], 1e-6),
            0,
            1,
        ).astype(np.float32)
        corr = (1 - t)[:, None] * curves[idx] + t[:, None] * curves[idx + 1]
        corr = np.clip(corr, -TEXT_MAX_CORR_FRAC * h, TEXT_MAX_CORR_FRAC * h)
        corr = cv2.GaussianBlur(corr, (0, 0), 3.0)
        info["max_corr"] = float(np.abs(corr).max())
    else:
        corr = np.zeros((h, out_w), dtype=np.float32)

    # Per-row-affine horizontal (no shear), sampled at the row-mean warp.
    row_src = np.clip(rows + corr.mean(axis=1), 0, h - 1)
    left_at = np.interp(row_src, rows, left).astype(np.float32)
    span_at = np.interp(row_src, rows, span).astype(np.float32)
    map_x = row_affine_map_x(left_at, span_at, out_w)
    map_y = rows[:, None] + corr
    # Guarantees non-folding: monotone in X (along rows) and Y (along columns).
    map_x = np.maximum.accumulate(map_x, axis=1)
    map_y = np.maximum.accumulate(map_y, axis=0)

    img_f = cv2.remap(
        img, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    mask_f = cv2.remap(
        clean,
        map_x,
        map_y,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    img_f = inpaint_holes(img_f, mask_f)
    img_f, mask_f = apply_mask_and_crop(img_f, mask_f)

    info["flattened"] = True
    info["out_w"] = out_w
    if debug:
        info["lines"] = [(ln.xs, ln.ys, ln.target_y) for ln in lines]
        info["map_x"], info["map_y"] = map_x, map_y
    return img_f, mask_f, info
