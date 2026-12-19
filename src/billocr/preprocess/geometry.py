"""Mask geometry: crops, rotation, quad-based unwrap and stretch fallback.

Conventions: masks are single-channel uint8 (0 = background, nonzero = bill),
images are BGR uint8. Corner order is always TL, TR, BR, BL.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from .smoothing import robust_smooth

LOGGER = logging.getLogger(__name__)

_MIN_QUAD_SIDE = 32
_QUAD_PAD = 2.0


# ---------------------------------------------------------------------------
# mask / crop utilities
# ---------------------------------------------------------------------------
def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box (x0, y0, x1, y1) of nonzero pixels, or None if empty.

    ``cv2.boundingRect`` is a single C pass; ``np.where(mask > 0)`` would
    allocate two index arrays proportional to the foreground size.
    """
    x, y, w, h = cv2.boundingRect(mask)
    return (x, y, x + w, y + h) if w and h else None


def tight_crop(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Crops the image and mask to the mask's bounding box (copies)."""
    box = _bbox(mask)
    if box is None:
        return img, mask
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy()


def apply_mask_and_crop(
    img: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Paints the background white, then crops to the mask bounding box."""
    if mask.size == 0 or not mask.any():
        return img, mask
    img = img.copy()
    img[mask == 0] = 255  # scalar broadcasts across channels; no ndim branch
    return tight_crop(img, mask)


def inpaint_holes(
    img: np.ndarray, mask: np.ndarray, max_frac: float = 0.10, radius: int = 5
) -> np.ndarray:
    """Telea-inpaints background holes inside the page, provided they are
    small.

    Skipped when holes cover >= ``max_frac`` of the frame (the mask is then
    considered unreliable rather than merely perforated by holes).
    """
    holes = np.where(mask == 0, np.uint8(255), np.uint8(0))
    n_holes = cv2.countNonZero(holes)
    if n_holes == 0 or n_holes / holes.size >= max_frac:
        return img
    return cv2.inpaint(img, holes, radius, cv2.INPAINT_TELEA)


def is_landscape(mask: np.ndarray) -> bool:
    """True if the mask bounding box is wider than it is tall."""
    _, _, w, h = cv2.boundingRect(mask)
    return w > h


# ---------------------------------------------------------------------------
# corners / rotation
# ---------------------------------------------------------------------------
def order_corners(pts: np.ndarray) -> np.ndarray:
    """Orders four points as TL, TR, BR, BL using sum/difference heuristics."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    s = pts[:, 0] + pts[:, 1]
    d = pts[:, 1] - pts[:, 0]
    return np.stack(
        [
            pts[int(np.argmin(s))],  # TL
            pts[int(np.argmin(d))],  # TR
            pts[int(np.argmax(s))],  # BR
            pts[int(np.argmax(d))],  # BL
        ]
    )


def rotate_expand(
    img: np.ndarray, mask: np.ndarray, angle_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotates about the image center, expanding the canvas to fit content.

    The image uses cubic interpolation with replicated borders; the mask uses
    nearest-neighbor with a zero border so that no foreground is invented.
    """
    h, w = img.shape[:2]
    rad = np.radians(angle_deg)
    c, s = abs(np.cos(rad)), abs(np.sin(rad))
    new_w = int(np.ceil(w * c + h * s))  # ceil: truncation could clip a corner
    new_h = int(np.ceil(h * c + w * s))
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    matrix[0, 2] += (new_w - w) / 2
    matrix[1, 2] += (new_h - h) / 2
    img_r = cv2.warpAffine(
        img,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    mask_r = cv2.warpAffine(
        mask,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return img_r, mask_r


def estimate_rotation_deg(mask_roi: np.ndarray, offset_xy: tuple[int, int]) -> float:
    """Angle (degrees) of the ROI's min-area-rect long axis, in full-image
    coordinates."""
    contours, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    tl, tr, br, bl = order_corners(cv2.boxPoints(cv2.minAreaRect(contour)))
    origin = np.asarray(offset_xy, dtype=np.float32)
    mid_top = (tl + tr) / 2 + origin
    mid_bot = (bl + br) / 2 + origin
    dx, dy = mid_bot - mid_top
    return float(np.degrees(np.arctan2(dy, dx)))


# ---------------------------------------------------------------------------
# per-row affine helpers (shared by stretch fallback and flattening)
# ---------------------------------------------------------------------------
def normalize_span(span: np.ndarray, out_width: int) -> np.ndarray:
    """Clamps the per-row horizontal scale to [0.8, 1.25] x its median.

    Prevents individual rows from being excessively stretched by mask noise.

    Args:
        span: Per-row source width (left-to-right edge distance).
        out_width: Target output width in pixels.

    Returns:
        Adjusted per-row span (float32) honoring the scale clamp.
    """
    scale = out_width / np.maximum(span, 1.0)
    med = float(np.median(scale))
    scale = np.clip(scale, 0.8 * med, 1.25 * med)
    return np.maximum(out_width / scale, 1.0).astype(np.float32)


def row_affine_map_x(left: np.ndarray, span: np.ndarray, out_width: int) -> np.ndarray:
    """Builds the horizontal remap: each output row samples [left, left+span]."""
    u = np.linspace(0.0, 1.0, out_width, dtype=np.float32)
    return left[:, None] + u[None, :] * span[:, None]


def _row_edge_quantiles(
    mask: np.ndarray, tail: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row 5th/95th-percentile foreground column, fully vectorized.

    Uses cumulative counts along each row (nearest-rank quantile; differs
    from linear-interpolated ``np.percentile`` by < 1 px, which the downstream
    robust smoothing absorbs). Empty rows default to (0, w - 1), matching the
    original per-row loop.
    """
    binary = mask > 0
    w = binary.shape[1]
    counts = binary.sum(axis=1, dtype=np.int32)
    thr = np.maximum(tail * counts, 1.0)[:, None]
    csum = np.cumsum(binary, axis=1, dtype=np.int32)
    left = np.argmax(csum >= thr, axis=1).astype(np.float32)
    del csum  # halve peak memory before the reversed pass
    rcsum = np.cumsum(binary[:, ::-1], axis=1, dtype=np.int32)
    right = (w - 1 - np.argmax(rcsum >= thr, axis=1)).astype(np.float32)
    return left, right


def horizontal_stretch(
    img: np.ndarray,
    mask: np.ndarray,
    smooth: int,
    out_width: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Rectifies mild horizontal curvature with a per-row affine stretch.

    Serves as fallback when no clean quadrilateral is found. Each row is
    resampled between its robust 5th/95th-percentile foreground edges.

    Returns:
        (stretched image, stretched mask, output width).
    """
    h, _ = img.shape[:2]
    x_left, x_right = _row_edge_quantiles(mask)
    x_left = robust_smooth(x_left, smooth)
    x_right = np.maximum(robust_smooth(x_right, smooth), x_left + 1.0)
    span = x_right - x_left
    if out_width is None:
        out_width = int(np.ceil(np.percentile(span, 98)))
    out_width = max(int(out_width), 1)
    span = normalize_span(span, out_width)

    map_x = row_affine_map_x(x_left, span, out_width)
    # cv2.remap needs a materialized (contiguous) map_y.
    map_y = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], map_x.shape).copy()
    img_o = cv2.remap(
        img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    mask_o = cv2.remap(
        mask,
        map_x,
        map_y,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return img_o, mask_o, out_width


# ---------------------------------------------------------------------------
# perspective unwrap
# ---------------------------------------------------------------------------
def _approx_quad(contour: np.ndarray, fracs: tuple[float, ...]) -> np.ndarray | None:
    """Tries increasing simplification tolerances until exactly 4 points remain."""
    peri = cv2.arcLength(contour, True)
    for frac in fracs:
        approx = cv2.approxPolyDP(contour, frac * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
        if len(approx) < 4:  # vertex count is non-increasing in epsilon
            break
    return None


def find_quad(mask: np.ndarray) -> np.ndarray | None:
    """Finds a plausible bill quadrilateral (TL, TR, BR, BL) in the mask.

    Tries polygon simplification of the largest contour, then of its convex
    hull; rejects degenerate quads (negligible diagonal or sliver sides).
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.05 * mask.size:
        return None

    quad = _approx_quad(contour, (0.01, 0.02, 0.03, 0.05, 0.08, 0.10))
    if quad is None:
        quad = _approx_quad(cv2.convexHull(contour), (0.02, 0.04, 0.06, 0.10, 0.15))
    if quad is None:
        return None

    quad = order_corners(quad)
    diag = float(np.linalg.norm(quad[2] - quad[0]))
    if diag < 16.0:
        return None
    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    if float(sides.min()) < 0.05 * diag:
        return None
    return quad


def _projected_mask_bounds(
    mask: np.ndarray, homography: np.ndarray
) -> tuple[float, float, float, float] | None:
    """Extent of the mask after a homography, from convex-hull vertices only.

    A homography maps line segments to line segments, so the projected extent
    of a polygon is attained at its hull vertices (assuming the page stays on
    one side of the vanishing line, which holds for bill photos). This turns
    an O(contour points) transform into O(hull vertices).
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea)).astype(np.float32)
    projected = cv2.perspectiveTransform(hull, homography).reshape(-1, 2)
    x_min, y_min = projected.min(axis=0)
    x_max, y_max = projected.max(axis=0)
    return float(x_min), float(y_min), float(x_max), float(y_max)


def unwrap_perspective(
    img: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Dewarps via a quad homography, sized from the mask extent.

    The destination canvas is derived from where the mask actually projects
    (plus padding), not merely the quad, so that mask regions outside the
    quad are not clipped. Returns None when no trustworthy quad exists.
    """
    quad = find_quad(mask)
    if quad is None:
        return None

    widths = np.linalg.norm(quad[[1, 2]] - quad[[0, 3]], axis=1)
    heights = np.linalg.norm(quad[[3, 2]] - quad[[0, 1]], axis=1)
    w_out = int(round(float(widths.max())))
    h_out = int(round(float(heights.max())))
    if w_out < _MIN_QUAD_SIDE or h_out < _MIN_QUAD_SIDE:
        return None
    if w_out > h_out:  # bills are portrait: rotate corner labeling
        quad = np.roll(quad, -1, axis=0)
        w_out, h_out = h_out, w_out

    dst = np.array(
        [[0, 0], [w_out - 1, 0], [w_out - 1, h_out - 1], [0, h_out - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    extent = _projected_mask_bounds(mask, matrix)
    if extent is None:
        return None
    x_min, y_min, x_max, y_max = extent
    x_min -= _QUAD_PAD
    y_min -= _QUAD_PAD
    x_max += _QUAD_PAD
    y_max += _QUAD_PAD
    w_dest = int(np.ceil(x_max - x_min))
    h_dest = int(np.ceil(y_max - y_min))
    if w_dest < _MIN_QUAD_SIDE or h_dest < _MIN_QUAD_SIDE:
        return None
    if w_dest > 3.0 * w_out or h_dest > 3.0 * h_out:
        LOGGER.warning(
            "mask extends %.1fx/%.1fx beyond quad — quad may be wrong",
            w_dest / max(w_out, 1),
            h_dest / max(h_out, 1),
        )

    shift = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float32)
    matrix = shift @ matrix
    img_u = cv2.warpPerspective(
        img,
        matrix,
        (w_dest, h_dest),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    mask_u = cv2.warpPerspective(
        mask,
        matrix,
        (w_dest, h_dest),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if cv2.countNonZero(mask_u) < 0.10 * mask_u.size:
        return None
    img_u = inpaint_holes(img_u, mask_u)
    return apply_mask_and_crop(img_u, mask_u)
