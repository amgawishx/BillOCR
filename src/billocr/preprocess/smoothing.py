"""Vectorized 1-D smoothing primitives shared by the geometry stages.

All functions take a 1-D array and return ``float32``. Edge handling matches
the original pipeline: box filters pad with the median of the first/last
half-window samples; median filters replicate the edge.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import median_filter

FloatArray = NDArray[np.float32]


def moving_average(values: np.ndarray, window: int) -> FloatArray:
    """Edge-padded box filter in O(n) via a cumulative sum.

    Replaces ``np.convolve`` (O(n * window)). End padding uses the median of
    the first/last ``window // 2 + 1`` samples so boundary rows are not pulled
    toward zero.

    Args:
        values: 1-D input signal.
        window: Kernel width; forced odd. Values of ``window <= 1`` or signals
            shorter than the window are returned unchanged (as float32).

    Returns:
        Smoothed signal, same length as ``values``.
    """
    arr = np.asarray(values, dtype=np.float32)
    if window <= 1 or arr.size < window:
        return arr.copy()
    window |= 1
    half = window // 2
    lo = float(np.median(arr[: half + 1]))
    hi = float(np.median(arr[-(half + 1) :]))
    padded = np.pad(arr, half, mode="constant", constant_values=(lo, hi))
    csum = np.concatenate(([0.0], np.cumsum(padded, dtype=np.float64)))
    return ((csum[window:] - csum[:-window]) / window).astype(np.float32)


def running_median(values: np.ndarray, window: int) -> FloatArray:
    """Edge-replicating running median via ``scipy.ndimage.median_filter``.

    The C implementation is ~O(n) regardless of window size, versus
    O(n * w log w) for a ``sliding_window_view`` + ``np.median`` approach.

    Args:
        values: 1-D input signal.
        window: Kernel width; forced odd and at least 3.

    Returns:
        Filtered signal, same length as ``values``.
    """
    arr = np.asarray(values, dtype=np.float32)
    window = max(3, int(window) | 1)
    if arr.size < window:
        return arr.copy()
    return median_filter(arr, size=window, mode="nearest")


def robust_smooth(
    values: np.ndarray, window: int, outlier_pct: float = 95.0
) -> FloatArray:
    """Box smoothing with outlier rejection against a wide-window reference.

    Samples deviating from a ``5 * window`` reference by more than the
    ``outlier_pct`` percentile deviation (min 2.0) are replaced by the
    reference before the final smoothing pass.

    Args:
        values: 1-D input signal.
        window: Base kernel width; forced odd.
        outlier_pct: Percentile of |deviation| used as the clipping threshold.

    Returns:
        Smoothed signal, same length as ``values``.
    """
    arr = np.asarray(values, dtype=np.float32)
    if window <= 1 or arr.size < window:
        return arr.copy()
    window |= 1
    reference = moving_average(arr, window * 5)
    deviation = np.abs(arr - reference)
    threshold = max(float(np.percentile(deviation, outlier_pct)), 2.0)
    cleaned = np.where(deviation > threshold, reference, arr)
    return moving_average(cleaned, window)
