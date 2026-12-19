"""Optional matplotlib diagnostic sheet (3x3 panels) for pipeline debugging.

Rendering is budgeted and thread-safe via ``DiagnosticRecorder``; matplotlib
is imported lazily so the core pipeline never depends on it.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from .geometry import find_quad

LOGGER = logging.getLogger(__name__)

_pyplot = None
_mpl_checked = False


def _load_pyplot():
    """Imports matplotlib once; returns pyplot, or None if unavailable."""
    global _pyplot, _mpl_checked
    if not _mpl_checked:
        _mpl_checked = True
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            _pyplot = plt
        except ImportError:
            LOGGER.error("matplotlib not installed — diagnostics disabled")
    return _pyplot


class DiagnosticRecorder:
    """Thread-safe budget of diagnostic sheets to render per run."""

    def __init__(self, out_dir: Path | str, budget: int = 5):
        self.out_dir = Path(out_dir)
        self._remaining = max(0, int(budget))
        self._lock = threading.Lock()

    def claim(self) -> bool:
        """Reserves one diagnostic slot (also enabling debug capture upstream)."""
        with self._lock:
            if self._remaining <= 0:
                return False
            self._remaining -= 1
            return True

    def render(self, tag: str, **panels) -> None:
        """Renders one sheet; rendering is permanently disabled if matplotlib
    is unavailable."""
        if _load_pyplot() is None:
            with self._lock:
                self._remaining = 0
            return
        _render_sheet(self.out_dir, tag, **panels)


def _show_bgr(ax, img: np.ndarray, title: str) -> None:
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis("off")


def _panel_quad(ax, bgr: np.ndarray, full_mask: np.ndarray) -> None:
    _show_bgr(ax, bgr, "quad (perspective) vs mask (extent)")
    quad = find_quad(full_mask)
    if quad is not None:
        closed = np.vstack([quad, quad[:1]])
        ax.plot(closed[:, 0], closed[:, 1], "r-", lw=2.5, label="quad (perspective)")
        for (x, y), name in zip(quad, ("TL", "TR", "BR", "BL")):
            ax.plot(x, y, "yo", markersize=8)
            ax.annotate(name, (x + 5, y - 5), color="yellow", fontsize=10)
    contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        outline = max(contours, key=cv2.contourArea).reshape(-1, 2)
        closed = np.vstack([outline, outline[:1]])
        ax.plot(closed[:, 0], closed[:, 1], "c-", lw=1.5, label="mask outline")
    ax.legend(fontsize=8)


def _panel_mesh(ax, stage1: np.ndarray, info: dict) -> None:
    _show_bgr(ax, stage1, "2-D dewarp mesh (monotone, no tearing)")
    map_x, map_y = info.get("map_x"), info.get("map_y")
    if map_x is None:
        return
    height, width = map_x.shape
    step = max(1, width // 200)
    for row in np.linspace(0, height - 1, 16).astype(int):
        ax.plot(map_x[row, ::step], map_y[row, ::step], "-", color="lime", lw=0.7)
    for col in np.linspace(0, width - 1, 10).astype(int):
        ax.plot(map_x[::step, col], map_y[::step, col], "-", color="cyan", lw=0.7)


def _render_sheet(
    out_dir: Path,
    tag: str,
    *,
    bgr: np.ndarray,
    full_mask: np.ndarray,
    stage1: np.ndarray,
    output: np.ndarray,
    output_mask: np.ndarray,
    method: str,
    info: dict,
) -> None:
    plt = _load_pyplot()
    if plt is None:
        return
    fig = None
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(3, 3, figsize=(20, 15))

        _show_bgr(ax[0, 0], bgr, "input + full mask")
        ax[0, 0].imshow(full_mask, alpha=0.35, cmap="spring")
        _panel_quad(ax[0, 1], bgr, full_mask)
        _show_bgr(ax[0, 2], stage1, "stage 1: homography / fallback")

        lines = info.get("lines", [])
        _show_bgr(
            ax[1, 0],
            stage1,
            f"{len(lines)} baselines, skew {info.get('skew', 0.0):.1f}°, "
            f"bow {info.get('bow_gain', 0.0):.2f}",
        )
        for xs, ys, target in lines:
            ax[1, 0].plot(xs, ys, "r-", lw=1.2)
            ax[1, 0].axhline(target, color="g", ls="--", lw=0.8, alpha=0.7)
        _panel_mesh(ax[1, 1], stage1, info)
        _show_bgr(ax[1, 2], output, "flattened output")

        ax[2, 0].imshow(output_mask, cmap="gray")
        ax[2, 0].set_title("output mask")
        ax[2, 0].axis("off")
        _show_bgr(ax[2, 1], output, "output + mask overlay")
        ax[2, 1].imshow(output_mask, alpha=0.35, cmap="spring")

        ax[2, 2].axis("off")
        text = (
            f"method: {method}\n\n"
            f"input : {bgr.shape[1]}×{bgr.shape[0]}\n"
            f"stage1: {stage1.shape[1]}×{stage1.shape[0]}\n"
            f"output: {output.shape[1]}×{output.shape[0]}\n\n"
            f"baselines : {info.get('n_lines', 0)}\n"
            f"skew      : {info.get('skew', 0.0):.2f} deg\n"
            f"bow gain  : {info.get('bow_gain', 0.0):.2f}\n"
            f"max corr  : {info.get('max_corr', 0.0):.1f} px\n"
            f"out width : {info.get('out_w', 0)}\n\n"
            "horizontal = per-row affine (no shear).\n"
            "vertical = baseline field, monotone (no tearing).\n"
            "mask==0 inside the page is white."
        )
        ax[2, 2].text(
            0.02,
            0.95,
            text,
            family="monospace",
            fontsize=10,
            va="top",
            transform=ax[2, 2].transAxes,
        )
        fig.tight_layout()
        out_path = out_dir / f"{tag}_unwrap.png"
        fig.savefig(out_path, dpi=110)
        LOGGER.info("diagnostic: %s", out_path)
    except Exception as exc:
        LOGGER.warning("diagnose failed for %s: %s", tag, exc)
    finally:
        if fig is not None:  # no figure leak on failure
            plt.close(fig)
