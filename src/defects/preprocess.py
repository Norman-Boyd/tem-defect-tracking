"""Stage 1a (M1): background flattening, inversion and noise normalization.

Per frame, in this order:

  1. r = G_denoise * (background(f) - f). Defects are dark in diffraction-contrast frames, so subtracting the
     frame from its background makes them bright (positive) and puts the background near 0.
  2. Optional 3-frame temporal median of r (off by default: it blurs fast motion).
  3. z = (r - centre) / scale, a robust (median / MAD) z-score, so thresholds downstream are in noise sigmas.

`normalize="global"` uses one centre and one scale per frame. `normalize="local"` uses block-wise median and
MAD maps (smoothed, then interpolated to full resolution). `normalize="disk"` uses the median and MAD of the
pixels within `local_radius_px` of each pixel (a circle, not a block grid; see `disk_center_scale`). On the dev clip the global MAD of a Gaussian-
flattened frame is ~3x the pixel noise because it is dominated by band edges and dislocation texture, and the
block MAD varies ~5x across the frame, so a global "4 sigma" means different things in different regions;
see scripts/run_preprocess.py --compare and the M1 checkpoint. Neither mode is a model of detector noise: in
textured regions "sigma" is texture, which is the right yardstick for "can this defect be seen there".

Everything works on one frame at a time and is meant to be streamed.
"""

from __future__ import annotations

import collections
import time

import cv2
import numpy as np
from scipy import ndimage as ndi

from .parallel import pmap

_STACK = None   # set before a pool forks so workers inherit it without pickling
_PCFG = None


def mad_sigma(x) -> float:
    """Robust sigma: 1.4826 * median absolute deviation (equals the std for Gaussian data)."""
    x = np.asarray(x)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def valid_slices(yx) -> tuple[slice, slice] | None:
    """[y0, y1, x0, x1] (stage-0 `valid_region`, never reflect-padded in any frame) -> slices for statistics."""
    if yx is None:
        return None
    y0, y1, x0, x1 = yx
    return slice(y0, y1), slice(x0, x1)


# ---------------------------------------------------------------- background models

def gaussian_background(frame: np.ndarray, sigma: float) -> np.ndarray:
    return ndi.gaussian_filter(np.asarray(frame, np.float32), sigma, mode="reflect")


def poly_background(frame: np.ndarray, order: int = 2, clip: float = 2.5, iters: int = 4, stride: int = 8) -> np.ndarray:
    """Robust 2-D polynomial surface (total degree `order`): least squares on a stride-subsampled grid,
    re-fitted `iters` times after dropping pixels more than `clip` robust sigmas from the fit."""
    f = np.asarray(frame, np.float32)
    h, w = f.shape
    y, x = np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32)
    terms = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]
    a = np.stack([np.outer(y[::stride] ** i, x[::stride] ** j).ravel() for i, j in terms], 1).astype(np.float64)
    b = f[::stride, ::stride].ravel().astype(np.float64)
    keep = np.ones(b.size, bool)
    for _ in range(iters):
        c, *_ = np.linalg.lstsq(a[keep], b[keep], rcond=None)
        res = b - a @ c
        keep = np.abs(res) < clip * mad_sigma(res[keep])
    out = np.zeros((h, w), np.float32)
    for (i, j), cij in zip(terms, c):
        out += np.float32(cij) * np.outer(y**i, x**j)
    return out


def flatten(frame: np.ndarray, pcfg: dict) -> np.ndarray:
    """Step 1: inverted, background-subtracted, lightly denoised residual r (defects positive), in the
    frame's own gray levels. `background: none` subtracts only the frame's mean (a constant), so r is the flipped frame and every
    slow brightness change stays in it; normalization still centres each neighbourhood, which is the only background removal left."""
    f = np.asarray(frame, np.float32)
    method = pcfg.get("background", "gaussian")
    if method == "gaussian":
        bg = gaussian_background(f, pcfg["bg_sigma_px"])
    elif method == "poly":
        bg = poly_background(f, pcfg.get("poly_order", 2))
    elif method == "none":
        bg = np.float32(f.mean())
    else:
        raise ValueError(f"background must be 'gaussian', 'poly' or 'none', got {method!r}")
    r = bg - f
    s = pcfg.get("denoise_sigma_px") or 0
    return ndi.gaussian_filter(r, s, mode="reflect") if s else r


# ---------------------------------------------------------------- normalization

def block_center_scale(r: np.ndarray, block: int, smooth: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel robust centre (block median) and scale (block MAD sigma) maps from a block x block grid.

    The grid statistics are lightly smoothed (`smooth`, in blocks) and linearly interpolated to full
    resolution (cv2, pixel-centre aligned). Frames whose size is not a multiple of `block` are
    reflect-padded for the statistics only.
    """
    h, w = r.shape
    ph, pw = (-h) % block, (-w) % block
    rp = np.pad(r, ((0, ph), (0, pw)), mode="reflect") if ph or pw else r
    gh, gw = rp.shape[0] // block, rp.shape[1] // block
    blk = rp.reshape(gh, block, gw, block).transpose(0, 2, 1, 3).reshape(gh, gw, block * block)
    med = np.median(blk, axis=-1)
    mad = 1.4826 * np.median(np.abs(blk - med[..., None]), axis=-1)
    if smooth:
        med, mad = ndi.gaussian_filter(med, smooth, mode="nearest"), ndi.gaussian_filter(mad, smooth, mode="nearest")

    def up(g):
        return cv2.resize(g.astype(np.float32), (rp.shape[1], rp.shape[0]), interpolation=cv2.INTER_LINEAR)[:h, :w]

    return up(med), up(mad)


def disk_offsets(radius: float) -> tuple[np.ndarray, np.ndarray]:
    """(dy, dx) integer offsets of the pixels within `radius` of a pixel (dy^2 + dx^2 <= radius^2, the centre included)."""
    n = int(np.floor(radius))
    dy, dx = np.mgrid[-n:n + 1, -n:n + 1]
    keep = dy * dy + dx * dx <= radius * radius
    return dy[keep], dx[keep]


def _interp_matrix(n_out: int, nodes: np.ndarray) -> np.ndarray:
    """(n_out, len(nodes)) linear-interpolation weights: row p gives pixel p as a mix of the two nearest nodes."""
    pos = np.arange(n_out, dtype=np.float64)
    return np.stack([np.interp(pos, nodes, np.eye(len(nodes))[i]) for i in range(len(nodes))], axis=1).astype(np.float32)


def disk_center_scale(r: np.ndarray, radius: float, stride: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel robust centre (median) and scale (MAD sigma) of the pixels within `radius` of the pixel: a circle, so every
    direction counts equally, instead of `block_center_scale`'s square grid cells.

    The statistics are computed on a grid with spacing `stride` (the last row and column are always on it) and interpolated
    linearly to every pixel; at the default settings (radius 16, stride 4) neighbouring windows share about 85% of their pixels,
    so the maps are smooth and no extra smoothing is applied. Pixels beyond the frame edge are reflected, as in
    `block_center_scale`. Evaluated at a grid point the values are exactly the median and MAD sigma of the disk.
    """
    r = np.asarray(r, np.float32)
    h, w = r.shape
    dy, dx = disk_offsets(radius)
    pad = int(np.floor(radius))
    rp = np.pad(r, pad, mode="reflect")
    gy = np.unique(np.append(np.arange(0, h, stride), h - 1))
    gx = np.unique(np.append(np.arange(0, w, stride), w - 1))
    med = np.empty((len(gy), len(gx)), np.float32)
    mad = np.empty_like(med)
    step = max(1, int(4_000_000 // (len(gx) * len(dy))))            # grid rows per chunk: about 16 MB of gathered pixels
    for a in range(0, len(gy), step):
        rows = gy[a:a + step]
        v = rp[rows[:, None, None] + pad + dy, gx[None, :, None] + pad + dx]                  # (rows, len(gx), disk pixels)
        m = np.median(v, axis=-1)
        med[a:a + step] = m
        mad[a:a + step] = 1.4826 * np.median(np.abs(v - m[..., None]), axis=-1)
    wy, wx = _interp_matrix(h, gy), _interp_matrix(w, gx)
    return wy @ med @ wx.T, wy @ mad @ wx.T


def normalize(r: np.ndarray, pcfg: dict, valid=None) -> tuple[np.ndarray, dict]:
    """Step 3: robust z-score of the residual. `valid` (slices) restricts the global statistics and the
    reported percentiles to the region that is never reflect-padded by stabilization; every pixel is still
    normalized and returned. Returns (z float32, per-frame info)."""
    v = r if valid is None else r[valid]
    c0, s0 = float(np.median(v)), mad_sigma(v)
    info = {"center_global": c0, "sigma_global": s0}
    mode = pcfg.get("normalize", "local")
    if mode == "global":
        z = (r - c0) / s0
    elif mode in ("local", "disk"):
        if mode == "local":
            c, s = block_center_scale(r, pcfg["local_block_px"], pcfg.get("local_smooth_blocks", 1.0))
        else:
            c, s = disk_center_scale(r, pcfg["local_radius_px"], pcfg.get("local_stride_px", 4))
        s = np.maximum(s, pcfg.get("local_sigma_floor_frac", 0.25) * float(np.median(s)))   # flat blocks must not blow up z
        z = (r - c) / s
        sv = s if valid is None else s[valid]
        info |= {"sigma_local_p10": float(np.percentile(sv, 10)), "sigma_local_p50": float(np.median(sv)),
                 "sigma_local_p90": float(np.percentile(sv, 90))}
    else:
        raise ValueError(f"normalize must be 'global', 'local' or 'disk', got {mode!r}")
    return z.astype(np.float32, copy=False), info


# ---------------------------------------------------------------- streaming over a stack

def _flatten_job(i):
    return flatten(_STACK[i], _PCFG)


def preprocess_stack(stack, pcfg: dict, valid=None, workers: int = 1):
    """Yield (frame_index, z float32 H×W, info dict) for every frame, in order, one frame at a time.

    Flattening runs in `workers` forked processes (at most 4*workers finished frames in flight); the
    temporal median and normalization run in the calling process. `stack` only needs `shape` and `[i]`
    (a memmap is ideal).
    """
    global _STACK, _PCFG
    _STACK, _PCFG = stack, pcfg
    n = stack.shape[0]
    rs = pmap(_flatten_job, range(n), workers, chunksize=1, window=4 * max(workers, 1))
    try:
        if not pcfg.get("temporal_median", False):
            for i, r in enumerate(rs):
                z, info = normalize(r, pcfg, valid)
                yield i, z, info
            return
        buf: collections.deque = collections.deque(maxlen=3)   # (index, r)

        def emit(k):
            arrs = [r for j, r in buf if abs(j - k) <= 1]       # 3 frames, or 2 at the clip ends
            z, info = normalize(np.median(np.stack(arrs), axis=0).astype(np.float32), pcfg, valid)
            return k, z, info

        for i, r in enumerate(rs):
            buf.append((i, r))
            if i >= 1:
                yield emit(i - 1)
        yield emit(n - 1)
    finally:
        _STACK = _PCFG = None


# ---------------------------------------------------------------- diagnostics used for the M1 decisions

def background_flatness(r: np.ndarray, valid=None, mean_sigma_px: float = 10.0, margin: int = 15) -> float:
    """How flat is the background that is left? RMS (in the frame's gray levels) of the local mean of the
    background-only residual: pixels within 2.5 robust sigmas of the median, locally averaged with a masked
    Gaussian of `mean_sigma_px`, ignoring a `margin` of pixels at the border of the valid region. 0 is perfectly flat;
    a slowly varying offset or leftover band structure raises it. Compare methods in gray levels, not in
    their own sigma units: a method that leaves bands inflates its own sigma and would look flatter there."""
    v = r if valid is None else r[valid]
    c, s = np.median(v), mad_sigma(v)
    mask = (np.abs(r - c) < 2.5 * s).astype(np.float32)
    m = ndi.gaussian_filter((r - c) * mask, mean_sigma_px) / np.maximum(ndi.gaussian_filter(mask, mean_sigma_px), 1e-3)
    m = m if valid is None else m[valid]
    return float(np.sqrt((m[margin:-margin, margin:-margin] ** 2).mean()))


def noise_homogeneity(z: np.ndarray, valid=None, block: int = 64, offset: int = 32) -> float:
    """p90/p10 of the block-wise MAD sigma of z on a block grid shifted by `offset` px. 1.0 means "one sigma
    means the same thing everywhere". The shift keeps this honest when z was normalized on an aligned grid."""
    zz = z if valid is None else z[valid]
    zz = zz[offset:, offset:]
    hh, ww = (zz.shape[0] // block) * block, (zz.shape[1] // block) * block
    blk = zz[:hh, :ww].reshape(hh // block, block, ww // block, block).transpose(0, 2, 1, 3).reshape(-1, block * block)
    sg = 1.4826 * np.median(np.abs(blk - np.median(blk, axis=1, keepdims=True)), axis=1)
    return float(np.percentile(sg, 90) / np.percentile(sg, 10))


def pixel_noise_estimate(frame: np.ndarray, valid=None, sigma: float = 1.5) -> float:
    """Approximate per-pixel noise (gray levels) from the MAD of f - G_sigma*f, corrected for the filter's
    own attenuation of white noise. An upper bound: it also contains edges and small defects."""
    f = np.asarray(frame, np.float32)
    d = f - ndi.gaussian_filter(f, sigma)
    d = d if valid is None else d[valid]
    g0, g2 = 1 / (2 * np.pi * sigma**2), 1 / (4 * np.pi * sigma**2)
    return float(mad_sigma(d) / np.sqrt(1 - 2 * g0 + g2))


def compare_backgrounds(stack, frame_idx, pcfg: dict, valid=None, methods=None) -> list[dict]:
    """Per background method, mean over `frame_idx` of: global MAD sigma, flatness (gray levels), and seconds
    per frame. `methods` maps a name to a dict of `pcfg` overrides."""
    methods = methods or {"gaussian": {"background": "gaussian"}, "poly2": {"background": "poly", "poly_order": 2},
                          "poly4": {"background": "poly", "poly_order": 4}}
    rows = []
    for name, over in methods.items():
        cfg = {**pcfg, **over}
        sig, flat, secs = [], [], []
        for t in frame_idx:
            f = np.asarray(stack[t], np.float32)
            t0 = time.time()
            r = flatten(f, cfg)
            secs.append(time.time() - t0)
            v = r if valid is None else r[valid]
            sig.append(mad_sigma(v))
            flat.append(background_flatness(r, valid))
        rows.append({"method": name, "sigma_global_gl": float(np.mean(sig)), "flatness_rms_gl": float(np.mean(flat)),
                     "seconds_per_frame": float(np.mean(secs)), "n_frames": len(frame_idx)})
    return rows
