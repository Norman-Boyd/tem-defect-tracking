"""Stage 0 wrapper around the existing `stabilization/tem_stabilize` package.

The existing scripts are not refactored. This module reuses their registration building blocks
(`clean_shift_outliers`, `smooth_shift_trajectory`, skimage's Guizar-Sicairos phase correlation) but
runs them frame by frame so a 2000+ frame 1024x1024 clip does not need `frames` plus `corrected`
(2 x 4 B/px x T) in memory at once, which `registration.rigid_register` does. With the same inputs it
returns the same shifts and frames as `rigid_register`; tests/test_stabilize.py checks that.

Also provides residual diagnostics. The residual is the noise floor for every later motion feature.
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.signal.windows import tukey
from skimage.registration import phase_cross_correlation

from . import io
from .parallel import default_workers, pmap as _pmap  # noqa: F401  (default_workers is re-exported)

OUTLIER_WINDOW = 15      # same defaults as registration.rigid_register
SMOOTH_POLYORDER = 3

_STACK = None            # set before a pool forks so workers inherit it without pickling
_SHIFTS = None


def _registration():
    path = str(io.REPO_ROOT / "stabilization")
    if path not in sys.path:
        sys.path.insert(0, path)
    from tem_stabilize import registration

    return registration


def _f32(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float32)


def _bandpass_windowed(frame: np.ndarray, sigma_lo=1.5, sigma_hi=20.0) -> np.ndarray:
    """Band-pass (removes vignetting/gradients and pixel noise) and Tukey-window a frame, so that the
    image border is not itself a strong static feature."""
    f = ndi.gaussian_filter(_f32(frame), sigma_lo) - ndi.gaussian_filter(_f32(frame), sigma_hi, truncate=3.0)
    return f * np.outer(tukey(f.shape[0], 0.25), tukey(f.shape[1], 0.25)).astype(np.float32)


def _estimate(a, b, upsample, method):
    if method == "phase":
        # What stabilization/ uses: raw frames, phase-normalized (Guizar-Sicairos upsampling).
        shift, _err, _phase = phase_cross_correlation(_f32(a), _f32(b), upsample_factor=upsample)
    else:
        shift, _err, _phase = phase_cross_correlation(
            _bandpass_windowed(a), _bandpass_windowed(b), upsample_factor=upsample, normalization=None
        )
    return shift


def _pair_worker(job):
    i, j, region, upsample, method = job
    a, b = _STACK[i], _STACK[j]
    if region is not None:
        a, b = a[region], b[region]
    return _estimate(a, b, upsample, method)


def alignment_ncc(a, b, shift, sigma=2.0, step=2) -> tuple[float, float]:
    """Normalized cross-correlation of two frames (blurred by `sigma`, taken every `step` px) before and after
    shifting `b` by `shift`, over the part of the frame that stays inside both after the shift. NaN where a
    frame has no variance (a blank or black frame). This is the quality check of `sequential_checked`: it
    tells a failed registration from a large but real shift, which the step size cannot.
    Limit: the frames are not high-passed, so on frames dominated by smooth brightness ramps (the bright edge of
    the foil sweeping through the field of view, as in the "01-Preheating" video) a wrong shift still scores
    near 1 and is accepted."""
    A = ndi.gaussian_filter(_f32(a), sigma)[::step, ::step]
    B = ndi.gaussian_filter(_f32(b), sigma)[::step, ::step]
    Bs = ndi.shift(B, np.asarray(shift) / step, order=1, mode="nearest")
    m = int(np.ceil(np.abs(shift).max() / step)) + 8
    if 2 * m >= min(A.shape) - 8:
        return float("nan"), float("nan")

    def ncc(x, y):
        x, y = x[m:-m, m:-m].astype(np.float64), y[m:-m, m:-m].astype(np.float64)
        x -= x.mean()
        y -= y.mean()
        den = np.sqrt((x * x).sum() * (y * y).sum())
        return float((x * y).sum() / den) if den > 0 else float("nan")

    return ncc(A, B), ncc(A, Bs)


def _checked_worker(job):
    i, j, upsample, method = job
    a, b = _STACK[i], _STACK[j]
    s = _estimate(a, b, upsample, method)
    return (*s, *alignment_ncc(a, b, s))


def checked_pair_shifts(stack, pairs, upsample_factor=20, workers=None, method="phase") -> np.ndarray:
    """Like `pair_shifts`, but N×4 rows (dy, dx, ncc before the shift, ncc after the shift)."""
    global _STACK
    workers = default_workers() if workers is None else workers
    _STACK = stack
    try:
        jobs = [(i, j, upsample_factor, method) for i, j in pairs]
        return np.array(list(_pmap(_checked_worker, jobs, workers)), dtype=np.float64).reshape(-1, 4)
    finally:
        _STACK = None


def _shift_worker(i):
    return ndi.shift(_f32(_STACK[i]), _SHIFTS[i], order=3, mode="reflect")


def pair_shifts(stack, pairs, region=None, upsample_factor=20, workers=None, method="phase") -> np.ndarray:
    """Shift (dy, dx) that registers stack[j] onto stack[i], for each (i, j) in `pairs`.

    `region` is an optional (slice, slice) window applied to both frames. method="phase" is the
    estimator the stabilization scripts use. method="xcorr" is an independent one (band-passed,
    windowed, plain cross-correlation) used for residual diagnostics; see `residual_report`.
    """
    global _STACK
    workers = default_workers() if workers is None else workers
    _STACK = stack
    try:
        jobs = [(i, j, region, upsample_factor, method) for i, j in pairs]
        return np.array(list(_pmap(_pair_worker, jobs, workers)), dtype=np.float64).reshape(-1, 2)
    finally:
        _STACK = None


def sequential_checked(stack, upsample_factor=20, workers=None, estimator="phase", min_ncc=0.6, snap_px=0.1,
                       snap_ncc=0.99) -> dict:
    """Sequential registration for footage with large real drift and duplicated frames (new here, not from
    `stabilization/`; see the `sequential` branch of `estimate_shifts` for why that one fails on it).

    Each frame is registered onto the most recent trusted frame (normally the previous one), and the shifts
    are accumulated. A frame is trusted when the correlation after applying its shift is at least `min_ncc`
    (`alignment_ncc`); this replaces the step-size outlier test of `clean_shift_outliers`, whose
    max(1 px, 3.5 MAD) threshold flags every real step once most steps are exactly zero (duplicates). An
    untrusted frame (blank, glitch) does not move the reference; its shift is interpolated between the
    trusted frames around it and it is reported in `outliers`. A step of at most `snap_px` px in both axes
    between frames whose correlation before shifting is at least `snap_ncc` is a duplicate frame (the
    codec's noise, not motion) and is set to exactly 0 so that it cannot random-walk the trajectory.
    Returns the same dict as `estimate_shifts` plus `ncc_after` (per frame, NaN for frame 0 and failures).
    """
    n = len(stack)
    pos = np.full((n, 2), np.nan)          # applied (snapped) cumulative shift, NaN until trusted
    raw = np.full((n, 2), np.nan)          # measured cumulative shift, no snapping
    pos[0] = raw[0] = 0.0
    trusted = np.zeros(n, bool)
    trusted[0] = True
    ncc_after = np.full(n, np.nan)
    first = checked_pair_shifts(stack, [(i - 1, i) for i in range(1, n)], upsample_factor, workers, estimator)
    ahead = max(1, default_workers() if workers is None else workers)
    cache = {}                              # frame -> row measured against the current `last`
    last = 0
    for i in range(1, n):
        if last == i - 1:
            row = first[i - 1]
        else:
            if i not in cache:              # `last` stays put while frames fail, so measure the next few at once
                js = list(range(i, min(i + ahead, n)))
                cache = dict(zip(js, checked_pair_shifts(stack, [(last, j) for j in js], upsample_factor, workers, estimator)))
            row = cache[i]
        s, q0, q1 = row[:2], row[2], row[3]
        ncc_after[i] = q1
        if not q1 >= min_ncc:               # also catches NaN
            continue
        raw[i] = raw[last] + s
        pos[i] = pos[last] + (0.0 if (np.abs(s).max() <= snap_px and q0 >= snap_ncc) else s)
        trusted[i] = True
        last = i
        cache = {}
    idx = np.arange(n)
    for a in (pos, raw):
        for k in (0, 1):
            a[:, k] = np.interp(idx, idx[trusted], a[trusted, k])
    return {"shifts": pos, "raw_shifts": raw, "outliers": ~trusted, "reference": 0, "ncc_after": ncc_after}


def estimate_shifts(stack, reference=0, reference_mode="fixed", smooth=True, smooth_window=31,
                    upsample_factor=20, workers=None, estimator="phase", min_ncc=0.6, snap_px=0.1,
                    snap_ncc=0.99) -> dict:
    """Per-frame rigid shifts, following `registration.rigid_register` (fixed reference) or
    `rigid_register_sequential`. Returns shifts (applied), raw_shifts (measured) and outliers (bool).
    Frames are measured in parallel; cleaning and smoothing are the original functions, unchanged.
    reference_mode "sequential_checked" is `sequential_checked` (its own estimator / quality / snap
    arguments; `smooth` is ignored there because real motion between acquisitions is a staircase).
    """
    reg = _registration()
    n = len(stack)
    if reference_mode == "sequential_checked":
        return sequential_checked(stack, upsample_factor, workers, estimator, min_ncc, snap_px, snap_ncc)
    if reference_mode == "fixed":
        raw = np.zeros((n, 2))
        todo = [i for i in range(n) if i != reference]
        raw[todo] = pair_shifts(stack, [(reference, i) for i in todo], upsample_factor=upsample_factor, workers=workers)
        shifts, outliers = reg.clean_shift_outliers(raw, window=OUTLIER_WINDOW, reference_index=reference)
        outliers[reference] = False
        if smooth:
            shifts = reg.smooth_shift_trajectory(shifts, window=smooth_window, polyorder=SMOOTH_POLYORDER)
            shifts[reference] = 0.0
    elif reference_mode == "sequential":
        steps = np.zeros((n, 2))
        steps[1:] = pair_shifts(stack, [(i - 1, i) for i in range(1, n)], upsample_factor=upsample_factor, workers=workers)
        raw = np.cumsum(steps, axis=0)
        cleaned, outliers = reg.clean_shift_outliers(steps, window=OUTLIER_WINDOW, zero_snap_threshold=0)
        outliers[0] = False
        shifts = np.cumsum(cleaned, axis=0)
        reference = 0
    else:
        raise ValueError(f"reference_mode must be 'fixed', 'sequential' or 'sequential_checked', got {reference_mode!r}")
    return {"shifts": shifts, "raw_shifts": raw, "outliers": outliers, "reference": reference}


def corrected_frames(stack, shifts, reference=0, workers=None):
    """Yield float32 frames shifted by `shifts` (cubic spline, reflect borders), in order, one at a time.

    The reference frame is passed through untouched, as in `rigid_register`.
    """
    global _STACK, _SHIFTS
    workers = default_workers() if workers is None else workers
    _STACK, _SHIFTS = stack, shifts
    try:
        todo = [i for i in range(len(stack)) if i != reference]
        it = iter(_pmap(_shift_worker, todo, workers, chunksize=2, window=4 * max(workers, 1)))
        for i in range(len(stack)):
            yield _f32(stack[i]).copy() if i == reference else next(it)
    finally:
        _STACK = _SHIFTS = None


# ---------------------------------------------------------------- residual diagnostics

def _mag(shifts: np.ndarray) -> np.ndarray:
    return np.sqrt((shifts**2).sum(axis=-1))


def _stats(shifts: np.ndarray) -> dict:
    m = _mag(shifts)
    return {"n": int(len(m)), "rms_px": float(np.sqrt((m**2).mean())), "median_px": float(np.median(m)),
            "p95_px": float(np.percentile(m, 95)), "max_px": float(m.max())}


def block_regions(shape, grid):
    gy, gx = grid
    ys, xs = np.linspace(0, shape[0], gy + 1, dtype=int), np.linspace(0, shape[1], gx + 1, dtype=int)
    return [(slice(ys[a], ys[a + 1]), slice(xs[b], xs[b + 1])) for a in range(gy) for b in range(gx)]


def residual_report(stack, reference=0, blocks=(3, 3), block_every=10, block_lags=(1, 25),
                    upsample_factor=100, workers=None) -> dict:
    """Residual motion left in an (already stabilized) stack, in px.

    Measured with the independent band-passed, windowed cross-correlation (`method="xcorr"`), not the
    phase-normalized estimator that did the stabilization: on frames with non-periodic borders the
    phase-normalized estimate is pulled toward zero shift, so it would under-report its own error.
    `upsample_factor` 100 gives 0.01 px resolution (the stabilizer's 20 only resolves 0.05 px).

    consecutive: shift between frame t-1 and t over the whole frame. Frame-to-frame jitter, the noise
        floor for per-frame motion. It includes the estimator's own noise, so it is an upper bound on
        registration jitter, and it can include real motion of large features.
    to_reference: shift between the reference and frame t (reference itself excluded). Slow residual
        drift. When content has changed a lot since the reference, this estimate is itself less
        reliable, so also look at the fixed-vs-sequential trajectory comparison.
    blocks: the frame is cut into a grid; for each lag L the shift between frames t-L and t is measured
        in every block, and `spread` is the rms deviation of block shifts from their mean. A rigid
        shift cannot remove that spread, so it indicates non-uniform motion (foil bending). Sampled
        every `block_every` frames.
    """
    n, h, w = stack.shape
    kw = dict(upsample_factor=upsample_factor, workers=workers, method="xcorr")
    consecutive = pair_shifts(stack, [(i - 1, i) for i in range(1, n)], **kw)
    to_ref = pair_shifts(stack, [(reference, i) for i in range(n) if i != reference], **kw)

    regions = block_regions((h, w), blocks)
    block_out = {}
    for lag in block_lags:
        if lag >= n:                       # clip shorter than the lag: nothing to measure
            continue
        ts = np.arange(lag, n, block_every)
        per_block = np.stack([pair_shifts(stack, [(t - lag, t) for t in ts], region=r, **kw) for r in regions])
        dev = per_block - per_block.mean(axis=0, keepdims=True)              # (n_blocks, n_t, 2)
        spread = np.sqrt((dev**2).sum(axis=-1).mean(axis=0))                 # (n_t,)
        block_out[str(lag)] = {"n_frames": int(len(ts)), "spread_median_px": float(np.median(spread)),
                               "spread_p95_px": float(np.percentile(spread, 95)),
                               "block_shift_rms_px": float(np.sqrt((per_block**2).sum(-1).mean()))}
    return {"estimator": "band-passed windowed cross-correlation", "upsample_factor": upsample_factor,
            "consecutive": _stats(consecutive), "to_reference": _stats(to_ref),
            "blocks": {"grid": list(blocks), "block_shape_px": [h // blocks[0], w // blocks[1]], "by_lag": block_out},
            "consecutive_shifts": consecutive, "to_reference_shifts": to_ref}


def compare_trajectories(a: np.ndarray, b: np.ndarray) -> dict:
    """Difference between two shift trajectories (e.g. fixed-reference vs sequential), in px, after
    removing their mean offset (an overall translation of the output frame is irrelevant)."""
    d = (a - a.mean(0)) - (b - b.mean(0))
    return {"rms_px": float(np.sqrt((d**2).sum(-1).mean())), "max_px": float(_mag(d).max())}
