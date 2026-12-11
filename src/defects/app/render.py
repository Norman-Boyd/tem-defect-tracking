"""Numpy-side drawing for the app: gray images and RGBA overlays (outline rings, shaded masks). No Qt in here.

Outlines are pixel rings drawn just outside each region (`find_boundaries(mode="outer")`), as in the project's figures, so the region's own
pixels stay visible. Everything is at image resolution; the canvas scales it with nearest-neighbour, so a ring stays one image pixel wide.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

BLUE, ORANGE, INK = (42, 120, 214), (235, 104, 52), (11, 11, 11)       # project palette (large pass, small pass, text)
MIRROR, REJECT, BAND, DIM, VALID_SHADE = (214, 40, 160), (130, 130, 130), (230, 60, 60), (40, 90, 220), (0, 0, 0)


def to_gray_u8(img: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """H×W float -> H×W uint8 by a linear map of [lo, hi] (default: 1st and 99th percentile)."""
    a = np.asarray(img, np.float32)
    if lo is None or hi is None:
        lo, hi = np.percentile(a, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def gray_rgb(img: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    g = to_gray_u8(img, lo, hi)
    return np.repeat(g[..., None], 3, axis=2)


def outline_rgba(labels: np.ndarray, colours, alpha: int = 255) -> np.ndarray:
    """H×W×4 uint8: a one-pixel ring outside every region of `labels` (0 = background).

    `colours`: one RGB tuple for all regions, or an array / list indexed by label id (shape (max id + 1, 3)).
    """
    lab = np.asarray(labels)
    out = np.zeros((*lab.shape, 4), np.uint8)
    if not lab.any():
        return out
    ring = find_boundaries(lab, mode="outer") & (lab == 0)
    owner = ndi.maximum_filter(lab, size=3)                              # id of an adjacent region, for the ring pixels
    if isinstance(colours, tuple) and len(colours) == 3 and np.isscalar(colours[0]):
        out[ring, :3] = colours
    else:
        lut = np.asarray(colours, np.uint8)
        out[ring, :3] = lut[np.minimum(owner[ring], len(lut) - 1)]
    out[ring, 3] = alpha
    return out


def mask_rgba(mask: np.ndarray, rgb: tuple, alpha: int) -> np.ndarray:
    """H×W×4 uint8: `rgb` at opacity `alpha` (0-255) where `mask` is true."""
    m = np.asarray(mask, bool)
    out = np.zeros((*m.shape, 4), np.uint8)
    out[m, :3] = rgb
    out[m, 3] = alpha
    return out


def pass_colour_lut(table, n_labels: int, large=BLUE, small=ORANGE) -> np.ndarray:
    """Label-id -> RGB for a region table with `label` and `scale` columns: large-pass regions blue, small-pass orange."""
    lut = np.zeros((n_labels + 1, 3), np.uint8)
    lut[:] = REJECT
    for label, scale in zip(table["label"].to_numpy(), table["scale"].to_numpy()):
        if label <= n_labels:
            lut[label] = large if scale == "large" else small
    return lut
