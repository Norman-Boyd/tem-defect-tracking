"""Two stabilization stages for TEM video, per the literature review's Stage 0
recommendation:

1. Rigid: one global subpixel shift per frame (Guizar-Sicairos et al. 2008, via
   skimage.registration.phase_cross_correlation). Cheap baseline; cannot represent
   non-uniform motion like foil bending.

2. Patch: a MotionCor2-style decomposition. Each frame is split into a grid of
   patches, each patch's local shift vs. the reference is measured independently,
   and a smooth low-order polynomial is fit across the patch centers to model the
   "bulk" field (drift / bending). The frame is warped by that smooth field rather
   than any single patch's noisy shift. The per-patch residual after subtracting
   the fitted field (patch_shift - field_predicted_shift) is the candidate
   independent/defect-motion signal, not noise to be corrected away.

Every frame is registered directly against a single fixed reference frame (not
frame-to-frame with accumulation), so registration error does not compound over a
long video. Pick a reference where the field of view still resembles the rest of
the video.
"""

from dataclasses import dataclass

import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.signal import savgol_filter
from skimage.registration import phase_cross_correlation


@dataclass
class RigidResult:
    corrected: np.ndarray  # (N, H, W)
    shifts: np.ndarray  # (N, 2) row_shift, col_shift applied to each frame
    raw_shifts: np.ndarray  # (N, 2) shift as directly measured, before outlier cleanup
    outliers: np.ndarray  # (N,) bool, frames whose shift was replaced


@dataclass
class PatchResult:
    corrected: np.ndarray  # (N, H, W)
    bulk_fields: np.ndarray  # (N, H, W, 2) dense (row_shift, col_shift) applied
    patch_centers: np.ndarray  # (n_patches, 2) row, col
    patch_shifts: np.ndarray  # (N, n_patches, 2) measured local shift per patch
    residuals: np.ndarray  # (N, n_patches, 2) patch_shift - field_predicted_shift


def clean_shift_outliers(
    shifts: np.ndarray,
    window: int = 15,
    clip_sigma: float = 3.5,
    zero_snap_threshold: float = 1.0,
    reference_index: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect and interpolate over registration failures in a shift trajectory.

    Registering every frame against one fixed, temporally distant reference
    (as rigid_register does) means correlation quality degrades as content
    drifts away from that reference over a long video. When it fails, the
    correlation doesn't wander to a plausible-but-wrong value -- it snaps to
    (0, 0), i.e. "no shift found", because at that point the "don't correct
    anything" hypothesis is about as consistent with the (weakly correlated)
    data as the true answer. This can happen for a single isolated frame, but
    on a long enough video it can also happen for a run of many consecutive
    frames -- long enough that a local window's own median gets dragged to
    (0, 0) too, so windowed-median outlier detection alone can't catch it.

    Since a legitimate (0, 0) shift is only expected very close to the
    reference frame itself, this flags any near-zero shift away from the
    reference as a failure directly, in addition to the usual local-median
    check (which still catches isolated failures that aren't near zero, e.g.
    a spurious wrong-but-nonzero peak). Flagged points are linearly
    interpolated from the nearest good measurements on either side, which
    works regardless of how long the bad run is, since it doesn't rely on a
    local window vote.

    Returns (cleaned_shifts, outlier_mask) where outlier_mask marks the frames
    that were replaced, for reporting.
    """
    med = ndi.median_filter(shifts, size=(window, 1), mode="nearest")
    dev = np.sqrt(np.sum((shifts - med) ** 2, axis=1))
    mad = 1.4826 * np.median(np.abs(dev - np.median(dev))) + 1e-6
    threshold = max(1.0, clip_sigma * mad)
    local_outlier = dev > threshold

    if zero_snap_threshold > 0:
        magnitude = np.sqrt(np.sum(shifts**2, axis=1))
        far_from_reference = np.abs(np.arange(len(shifts)) - reference_index) > window
        near_zero = (magnitude < zero_snap_threshold) & far_from_reference
        is_outlier = local_outlier | near_zero
    else:
        is_outlier = local_outlier

    cleaned = shifts.copy()
    idx = np.arange(len(shifts))
    good = ~is_outlier
    if good.sum() >= 2:
        for dim in range(shifts.shape[1]):
            cleaned[is_outlier, dim] = np.interp(
                idx[is_outlier], idx[good], shifts[good, dim]
            )
    return cleaned, is_outlier


def smooth_shift_trajectory(shifts: np.ndarray, window: int = 31, polyorder: int = 3) -> np.ndarray:
    """Enforce physical smoothness on a per-frame bulk-shift trajectory.

    This shift is the whole-frame (or, for the patch method, the fitted bulk
    field's) correction -- it represents specimen/stage drift, which is a slow,
    physically continuous process. It is NOT defect motion (that's a separate,
    later analysis of the stabilized video), so smoothing it aggressively
    cannot erase real defect signal. Any high-frequency, several-tenths-of-a-
    pixel-scale, frame-to-frame wobble left after clean_shift_outliers is
    subpixel correlation noise, not real sub-frame-interval stage motion --
    and at the scale of an individual defect, noise that small is still large
    enough to show up as visible jitter. A Savitzky-Golay filter suppresses it
    while preserving the genuine slower trend (drift reversals over dozens to
    hundreds of frames survive; single-frame noise does not)."""
    n = len(shifts)
    window = min(window, n - (1 - n % 2))  # keep window odd and <= n
    if window % 2 == 0:
        window -= 1
    if window <= polyorder:
        return shifts.copy()
    return savgol_filter(shifts, window_length=window, polyorder=polyorder, axis=0)


def rigid_register(
    frames: np.ndarray,
    reference_index: int = 0,
    upsample_factor: int = 20,
    clean_outliers: bool = True,
    outlier_window: int = 15,
    smooth: bool = True,
    smooth_window: int = 31,
    smooth_polyorder: int = 3,
) -> RigidResult:
    """Whole-frame subpixel registration of every frame against one reference.

    With clean_outliers=True (default), single/few-frame registration failures
    -- which get more likely as later frames decorrelate from a fixed, distant
    reference -- are detected and interpolated over before the correction is
    applied. See clean_shift_outliers for why.

    With smooth=True (default), the cleaned trajectory is further smoothed
    with a Savitzky-Golay filter -- see smooth_shift_trajectory for why this
    is safe to do aggressively."""
    reference = frames[reference_index]
    n = frames.shape[0]
    corrected = np.empty_like(frames)
    raw_shifts = np.zeros((n, 2), dtype=np.float64)

    for i in range(n):
        if i == reference_index:
            continue
        shift, _error, _phase = phase_cross_correlation(
            reference, frames[i], upsample_factor=upsample_factor
        )
        raw_shifts[i] = shift

    if clean_outliers:
        shifts, outliers = clean_shift_outliers(
            raw_shifts, window=outlier_window, reference_index=reference_index
        )
        outliers[reference_index] = False
    else:
        shifts = raw_shifts
        outliers = np.zeros(n, dtype=bool)

    if smooth:
        shifts = smooth_shift_trajectory(shifts, window=smooth_window, polyorder=smooth_polyorder)
        shifts[reference_index] = 0.0

    for i in range(n):
        if i == reference_index:
            corrected[i] = frames[i]
        else:
            corrected[i] = ndi.shift(frames[i], shifts[i], order=3, mode="reflect")

    return RigidResult(corrected=corrected, shifts=shifts, raw_shifts=raw_shifts, outliers=outliers)


def rigid_register_sequential(
    frames: np.ndarray,
    upsample_factor: int = 20,
    clean_outliers: bool = True,
    outlier_window: int = 15,
) -> RigidResult:
    """Whole-frame subpixel registration of each frame against the PREVIOUS
    frame, with shifts accumulated (cumulative sum) to get every frame's
    position relative to frame 0.

    Registering against a single fixed reference (rigid_register) is simple
    and doesn't accumulate error, but its correlation quality degrades as a
    frame's content drifts away from that one reference -- on a long video
    this can fail outright for a stretch of frames (not just single-frame
    noise) once the specimen has changed enough. Consecutive frames are
    always maximally similar regardless of how long the video is, so
    frame-to-frame correlation stays reliable throughout; the cost is that
    any small per-step bias can accumulate over very long videos. For most
    real TEM movies with gradual drift, that trade is worth it.

    clean_outliers is still applied to the per-step increments before
    accumulating, since an occasional bad/dropped frame can still throw off
    one step."""
    n = frames.shape[0]
    step_shifts = np.zeros((n, 2), dtype=np.float64)
    for i in range(1, n):
        shift, _error, _phase = phase_cross_correlation(
            frames[i - 1], frames[i], upsample_factor=upsample_factor
        )
        step_shifts[i] = shift

    raw_cumulative = np.cumsum(step_shifts, axis=0)

    if clean_outliers:
        # zero_snap_threshold is disabled here: unlike fixed-reference mode, a
        # near-zero per-step shift is the *expected* value for slow drift, not
        # a failure signature, so only the local-median check applies.
        cleaned_steps, outliers = clean_shift_outliers(
            step_shifts, window=outlier_window, zero_snap_threshold=0
        )
        outliers[0] = False
        cumulative = np.cumsum(cleaned_steps, axis=0)
    else:
        cumulative = raw_cumulative
        outliers = np.zeros(n, dtype=bool)

    corrected = np.empty_like(frames)
    corrected[0] = frames[0]
    for i in range(1, n):
        corrected[i] = ndi.shift(frames[i], cumulative[i], order=3, mode="reflect")

    return RigidResult(
        corrected=corrected, shifts=cumulative, raw_shifts=raw_cumulative, outliers=outliers
    )


def _patch_grid(h: int, w: int, grid: tuple[int, int], patch_size: int, margin_frac: float = 0.08):
    """Patch centers, kept away from the outermost border. Frame edges are the
    least reliable place to measure a local shift -- real acquisitions often
    have vignetting or a support/grid edge there, and any resampling done to
    produce the frame (real or, in our synthetic test data, a reflect-padded
    warp) tends to leave boundary artifacts that masquerade as a huge local
    shift. Keeping patches inside a margin avoids feeding those into the fit."""
    gy, gx = grid
    margin_y = max(patch_size / 2, margin_frac * h)
    margin_x = max(patch_size / 2, margin_frac * w)
    centers_y = np.linspace(margin_y, h - margin_y, gy)
    centers_x = np.linspace(margin_x, w - margin_x, gx)
    return centers_y, centers_x


def _fit_polynomial_field(
    centers_yx: np.ndarray,
    values: np.ndarray,
    h: int,
    w: int,
    degree: int,
    robust_iters: int = 3,
    clip_sigma: float = 3.0,
):
    """Robust least-squares fit of a smooth 2D polynomial to sparse (row, col) ->
    value samples, evaluated back out as a dense (H, W) field. Coordinates are
    normalized to [0, 1] for numerical stability.

    A single patch over a low-texture or weak-contrast region can give a wildly
    wrong local shift estimate; unweighted least squares lets that one outlier
    drag the whole frame's bulk-field fit off. This iteratively refits after
    dropping patches whose residual is far from the rest (sigma-clipping),
    matching the intent of MotionCor2's per-patch confidence weighting without
    requiring a confidence score out of phase_cross_correlation (which is not
    reliably informative here)."""
    y = centers_yx[:, 0] / h
    x = centers_yx[:, 1] / w
    n_params = 3 if degree < 2 else 6

    def basis(y, x):
        terms = [np.ones_like(y), x, y]
        if degree >= 2:
            terms += [x**2, x * y, y**2]
        return np.stack(terms, axis=-1)

    A_full = basis(y, x)

    # Seed the mask from distance to the plain median, not an unweighted fit:
    # with a heavily contaminated patch set (e.g. several corner patches all
    # thrown off by the same edge artifact), an OLS fit on iteration 1 is
    # already skewed by those outliers before residual-based clipping ever
    # gets a chance to remove them. The median has a much higher breakdown
    # point and gives a clean-ish starting mask instead.
    med = np.median(values)
    mad0 = 1.4826 * np.median(np.abs(values - med)) + 1e-6
    mask = np.abs(values - med) <= clip_sigma * mad0

    coeffs = None
    for _ in range(robust_iters):
        if mask.sum() < n_params + 2:
            mask[:] = True  # not enough inliers left; fall back to using all
        coeffs, *_ = np.linalg.lstsq(A_full[mask], values[mask], rcond=None)
        residual = values - A_full @ coeffs
        scale = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-6
        mask = np.abs(residual) <= clip_sigma * scale

    yy, xx = np.meshgrid(
        np.arange(h) / h, np.arange(w) / w, indexing="ij"
    )
    A_dense = basis(yy.ravel(), xx.ravel())
    dense = (A_dense @ coeffs).reshape(h, w)
    predicted_at_centers = A_full @ coeffs
    return dense, predicted_at_centers


def patch_register(
    frames: np.ndarray,
    reference_index: int = 0,
    grid: tuple[int, int] = (4, 4),
    patch_frac: float = 0.4,
    poly_degree: int = 2,
    upsample_factor: int = 20,
) -> PatchResult:
    """Patch-based bulk-field registration (MotionCor2-style decomposition)."""
    n, h, w = frames.shape
    reference = frames[reference_index]
    gy, gx = grid
    patch_h = int(h / gy * patch_frac * 2)
    patch_w = int(w / gx * patch_frac * 2)

    centers_y, centers_x = _patch_grid(h, w, grid, max(patch_h, patch_w))
    centers = np.array(
        [(cy, cx) for cy in centers_y for cx in centers_x], dtype=np.float64
    )
    n_patches = centers.shape[0]

    corrected = np.empty_like(frames)
    bulk_fields = np.zeros((n, h, w, 2), dtype=np.float32)
    patch_shifts = np.zeros((n, n_patches, 2), dtype=np.float64)
    residuals = np.zeros((n, n_patches, 2), dtype=np.float64)

    def extract(img, cy, cx):
        y0, y1 = int(cy - patch_h / 2), int(cy + patch_h / 2)
        x0, x1 = int(cx - patch_w / 2), int(cx + patch_w / 2)
        y0, x0 = max(y0, 0), max(x0, 0)
        y1, x1 = min(y1, h), min(x1, w)
        return img[y0:y1, x0:x1]

    for i in range(n):
        if i == reference_index:
            corrected[i] = frames[i]
            continue

        for p, (cy, cx) in enumerate(centers):
            ref_patch = extract(reference, cy, cx)
            mov_patch = extract(frames[i], cy, cx)
            shift, _error, _phase = phase_cross_correlation(
                ref_patch, mov_patch, upsample_factor=upsample_factor
            )
            patch_shifts[i, p] = shift

        dy_field, dy_pred = _fit_polynomial_field(
            centers, patch_shifts[i, :, 0], h, w, poly_degree
        )
        dx_field, dx_pred = _fit_polynomial_field(
            centers, patch_shifts[i, :, 1], h, w, poly_degree
        )
        residuals[i, :, 0] = patch_shifts[i, :, 0] - dy_pred
        residuals[i, :, 1] = patch_shifts[i, :, 1] - dx_pred

        bulk_fields[i, :, :, 0] = dy_field
        bulk_fields[i, :, :, 1] = dx_field

        # Build remap coordinates: dst(y,x) = src(y - dy, x - dx), matching the
        # ndi.shift(img, (dy, dx)) convention used by the rigid stage.
        base_x, base_y = np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
        )
        map_x = (base_x - dx_field).astype(np.float32)
        map_y = (base_y - dy_field).astype(np.float32)
        corrected[i] = cv2.remap(
            frames[i], map_x, map_y, interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        )

    return PatchResult(
        corrected=corrected,
        bulk_fields=bulk_fields,
        patch_centers=centers,
        patch_shifts=patch_shifts,
        residuals=residuals,
    )
