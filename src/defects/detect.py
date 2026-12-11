"""Stage 1b (M2), step 1: blob candidates on a preprocessed frame, and the per-frame detect -> segment -> filter chain.

Candidates are the union of

  * scale-space LoG hits from `skimage.feature.blob_log` (Lindeberg-style scale-normalized LoG; sigma between
    `min_sigma` and `max_sigma`), and
  * regional maxima of z above `threshold_snr`,

merged when they lie within `merge_radius_px` of each other (the LoG hit wins: it carries a scale).

Threshold units. z is already in noise sigmas, so `threshold_snr` is a peak height in z. blob_log thresholds the
scale-normalized response `-sigma^2 * LoG(z)`, which for a Gaussian blob of amplitude A is A/2 at the matching
scale (sigma = blob sd, measured in the already-smoothed z), so the LoG threshold is `threshold_snr / 2`: a matched
Gaussian blob passes the LoG test exactly when its peak reaches `threshold_snr`. Flat-topped or very small blobs
deviate from that, which is why the second criterion (peak height itself, `filters.min_snr`) is applied
afterwards, to the final regions.

Every candidate is hill-climbed to a local maximum of z (window `snap_radius_px`), so seeds sit on peaks for the
watershed and hits on one blob collapse to one seed.
Only z is used: no intensity or mass conservation is assumed (diffraction contrast).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.feature import blob_log, peak_local_max

from . import filters, segment

SEED_COLUMNS = ["y", "x", "sigma", "depth", "source"]


def _snap(z: np.ndarray, yx: np.ndarray, radius: int, max_iter: int = 10) -> np.ndarray:
    """Hill-climb each (y, x) to a local maximum of z: repeatedly move to the argmax of the (2r+1)^2 window, but
    only when it is strictly higher. A single step is not enough: two LoG hits of different scale on one blob can
    stop on neighbouring pixels, which would then be two seeds for one defect."""
    if len(yx) == 0 or radius <= 0:
        return yx
    h, w = z.shape
    off = np.arange(-radius, radius + 1)
    dy, dx = (a.ravel() for a in np.meshgrid(off, off, indexing="ij"))
    rows = np.arange(len(yx))
    yx = yx.copy()
    for _ in range(max_iter):
        yy = np.clip(yx[:, 0, None] + dy, 0, h - 1)
        xx = np.clip(yx[:, 1, None] + dx, 0, w - 1)
        vals = z[yy, xx]
        j = vals.argmax(1)
        move = vals[rows, j] > z[yx[:, 0], yx[:, 1]]
        if not move.any():
            break
        yx[move] = np.stack([yy[rows, j], xx[rows, j]], 1)[move]
    return yx


def find_candidates(z: np.ndarray, dcfg: dict) -> pd.DataFrame:
    """Seed table (`SEED_COLUMNS`): position of the peak, LoG scale (NaN for maxima-only seeds), peak z, source.

    No pixel of a returned seed is below `min_seed_depth` (the lowest z that can still pass `filters.min_snr`),
    which keeps the watershed from being seeded in noise.
    """
    thr = float(dcfg["threshold_snr"])
    z = np.asarray(z, np.float32)
    blobs = blob_log(z, min_sigma=dcfg["min_sigma"], max_sigma=dcfg["max_sigma"], num_sigma=dcfg.get("num_sigma", 10),
                     threshold=thr / 2, overlap=dcfg.get("log_overlap", 0.5), exclude_border=False)
    maxima = peak_local_max(z, min_distance=dcfg.get("min_distance_px", 2), threshold_abs=thr, exclude_border=False)

    log_yx = np.round(blobs[:, :2]).astype(int).reshape(-1, 2)
    log_s = blobs[:, 2].astype(float)
    rows_yx = [log_yx]
    rows_s = [log_s]
    rows_src = [np.full(len(log_yx), "log", dtype=object)]
    if len(maxima):
        keep = np.ones(len(maxima), bool)
        if len(log_yx):
            keep = cKDTree(log_yx).query(maxima, k=1)[0] > dcfg.get("merge_radius_px", 2)
        rows_yx.append(maxima[keep])
        rows_s.append(np.full(int(keep.sum()), np.nan))
        rows_src.append(np.full(int(keep.sum()), "max", dtype=object))
    yx = np.concatenate(rows_yx)
    if len(yx) == 0:
        return pd.DataFrame(columns=SEED_COLUMNS)
    sig, src = np.concatenate(rows_s), np.concatenate(rows_src)

    yx = _snap(z, yx, dcfg.get("snap_radius_px", 2))
    df = pd.DataFrame({"y": yx[:, 0], "x": yx[:, 1], "sigma": sig, "source": src})
    df["depth"] = z[df["y"].to_numpy(), df["x"].to_numpy()]
    # Candidates snapped onto the same pixel are one candidate; keep the one that carries a LoG scale.
    df = df.sort_values(["y", "x", "sigma"], na_position="last", kind="stable").drop_duplicates(["y", "x"]).reset_index(drop=True)
    return df[df["depth"] >= dcfg.get("min_seed_depth", 0.75 * thr)][SEED_COLUMNS].reset_index(drop=True)


def detect_frame(z: np.ndarray, cfg: dict, valid=None, bg_gl: np.ndarray | None = None, polarity: int = 1) -> dict:
    """Candidates -> half-depth masks -> region features -> artifact filters, for one frame.

    z: preprocessed frame (defects positive). `valid`: (slice, slice) of the region stage 0 never padded;
    regions whose centroid is outside it are rejected. `bg_gl`: optional smooth background in raw gray levels
    (same shape), sampled at each centroid into `bg_gl` for the brightness analysis. `polarity=-1` runs the
    whole chain on -z: a negative control (compact bright-in-original spots cannot be defects).

    Returns {"kept": uint32 labels, "rejected": uint32 labels, "table": DataFrame, "n_seeds": int}.
    Labels are unique per frame across both arrays (one counter), so a table `label` identifies exactly one
    region in exactly one of them.
    """
    zf = np.asarray(z, np.float32) * np.float32(polarity)
    seeds = find_candidates(zf, cfg["detect"])
    labels, seg = segment.segment_seeds(zf, seeds, cfg["segment"])
    tab = segment.region_features(labels, zf, seg)
    reasons = filters.rejection_reasons(tab, cfg["filters"], zf.shape, valid, cfg["segment"]["min_area_px"])
    tab["reject_reason"] = reasons
    tab["kept"] = tab["reject_reason"] == ""
    if bg_gl is None:
        tab["bg_gl"] = np.nan
    else:
        tab["bg_gl"] = bg_gl[np.round(tab["y"]).astype(int).clip(0, zf.shape[0] - 1),
                             np.round(tab["x"]).astype(int).clip(0, zf.shape[1] - 1)]
    keep_ids = tab.loc[tab["kept"], "label"].to_numpy(dtype=np.int64)
    lut = np.zeros(int(labels.max()) + 1, np.uint32)
    lut[keep_ids] = keep_ids
    kept = lut[labels]
    rejected = np.where(kept == 0, labels, 0).astype(np.uint32)
    return {"kept": kept.astype(np.uint32), "rejected": rejected, "table": tab, "n_seeds": len(seeds)}
