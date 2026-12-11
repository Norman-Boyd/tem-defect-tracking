"""Stage 1b (M2), step 2: candidate seeds -> instance masks with the half-depth rule, and region features.

The mask of a defect is the set of pixels connected to its peak whose z is at least `half_depth` (default 0.5)
of the peak height, i.e. a full-width-at-half-maximum contour measured from the local background (z = 0 after
M1). Two seeds are **one** defect when the weaker peak lies inside the stronger peak's half-depth contour, i.e.
when the saddle between them is not below `half_depth * max(peak_i, peak_j)`. That is the "one or two defects"
rule of PLAN.md: a single frame cannot tell, so shoulders and unresolved doublets stay one region and the
decision is left to temporal consistency in the tracker.

Implementation: seeded watershed on -z gives one basin per seed; the saddle height between touching basins is
the highest pass over their common boundary; basins are merged by union-find in order of decreasing saddle (so a
chain is judged against the strongest peak it has absorbed); the region is the part of the merged basin above
half of the merged peak that is 8-connected to the peak. Holes are not filled.

No intensity or mass conservation is assumed (diffraction contrast).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import label as cc_label
from skimage.measure import regionprops_table
from skimage.segmentation import watershed

_SHIFTS = ((0, 1), (1, 0), (1, 1), (1, -1))   # right, down, and the two diagonals: every 8-neighbour pair once


def basin_saddles(basins: np.ndarray, z: np.ndarray) -> pd.DataFrame:
    """Highest pass between each pair of touching basins: columns a < b, saddle. Over all 8-neighbour pixel
    pairs (p, q) with different non-zero basin labels, the pass is min(z_p, z_q); the saddle is its maximum."""
    parts = []
    h, w = basins.shape
    for dy, dx in _SHIFTS:
        ys, yd = slice(0, h - dy), slice(dy, h)
        if dx >= 0:
            xs, xd = slice(0, w - dx), slice(dx, w)
        else:
            xs, xd = slice(-dx, w), slice(0, w + dx)
        la, lb = basins[ys, xs], basins[yd, xd]
        m = (la != lb) & (la > 0) & (lb > 0)
        if m.any():
            va = np.minimum(z[ys, xs][m], z[yd, xd][m])
            a, b = la[m], lb[m]
            parts.append(pd.DataFrame({"a": np.minimum(a, b), "b": np.maximum(a, b), "saddle": va}))
    if not parts:
        return pd.DataFrame({"a": [], "b": [], "saddle": []}).astype({"a": int, "b": int, "saddle": float})
    return pd.concat(parts).groupby(["a", "b"], as_index=False)["saddle"].max()


def segment_seeds(z: np.ndarray, seeds: pd.DataFrame, scfg: dict) -> tuple[np.ndarray, pd.DataFrame]:
    """Half-depth instance masks. Returns (labels uint32 with ids 1..K, info) where `info` is indexed by label
    and holds `n_seeds` (candidates merged into the region), `seed_sigma` (LoG scale of the strongest one, NaN if
    it came from a regional maximum) and `peak_y`, `peak_x`, `depth` (peak z inside the region)."""
    frac = float(scfg.get("half_depth", 0.5))
    z = np.asarray(z, np.float32)
    n = len(seeds)
    empty = pd.DataFrame(columns=["n_seeds", "seed_sigma", "peak_y", "peak_x", "depth"])
    if n == 0:
        return np.zeros(z.shape, np.uint32), empty

    sy, sx = seeds["y"].to_numpy(), seeds["x"].to_numpy()
    markers = np.zeros(z.shape, np.int32)
    markers[sy, sx] = np.arange(1, n + 1)
    floor = frac * float(seeds["depth"].min())
    basins = watershed(-z, markers, mask=z > floor, connectivity=2)

    idx = np.arange(1, n + 1)
    peak = np.asarray(ndi.maximum(z, basins, idx), dtype=float)                          # true max of z in each basin
    pos = np.asarray(ndi.maximum_position(z, basins, idx), dtype=int).reshape(n, 2)

    parent = np.arange(n + 1)                                                           # union-find over basin ids
    gmax = np.concatenate([[0.0], peak])
    gcount = np.concatenate([[0], np.ones(n, int)])

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, s in basin_saddles(basins, z).sort_values("saddle", ascending=False).itertuples(index=False):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb and s >= frac * max(gmax[ra], gmax[rb]):
            keep, drop = (ra, rb) if gmax[ra] >= gmax[rb] else (rb, ra)
            parent[drop] = keep
            gmax[keep] = max(gmax[ra], gmax[rb])
            gcount[keep] += gcount[drop]

    root = np.array([find(i) for i in range(n + 1)])
    group = root[basins]                                                                # per-pixel merged-group id (0 = none)
    cand = (group > 0) & (z >= (frac * gmax)[group])
    lab = cc_label(np.where(cand, group, 0), connectivity=2, background=0)              # equal values only: groups never join
    roots = np.unique(root[1:])
    top = {r: pos[r - 1] for r in roots}                                                # peak pixel of the group's strongest basin
    root_of_comp = {int(lab[top[r][0], top[r][1]]): int(r) for r in roots}              # the component holding that peak
    keep_comp = np.zeros(lab.max() + 1, bool)
    keep_comp[list(root_of_comp)] = True
    keep_comp[0] = False
    lab = np.where(keep_comp[lab], lab, 0)

    ids = np.unique(lab[lab > 0])
    renumber = np.zeros(lab.max() + 1, np.uint32)
    renumber[ids] = np.arange(1, len(ids) + 1, dtype=np.uint32)
    labels = renumber[lab]

    rows = []
    for old in ids:
        r = root_of_comp[int(old)]
        py, px = top[r]
        rows.append({"n_seeds": int(gcount[r]), "seed_sigma": float(seeds["sigma"].iloc[r - 1]), "peak_y": int(py),
                     "peak_x": int(px), "depth": float(gmax[r])})
    info = pd.DataFrame(rows, index=np.arange(1, len(ids) + 1))
    return labels, info


def region_features(labels: np.ndarray, z: np.ndarray, info: pd.DataFrame) -> pd.DataFrame:
    """Detection-table columns (PLAN.md data contract) from `regionprops_table`, plus the segmentation info.

    y, x: centroid of the mask pixels (px); area (px); depth: peak z in the region; eq_diam: diameter of the circle
    of equal area; eccentricity, orientation (skimage convention, radians); major, minor: ellipse axes (px);
    elongation = major / max(minor, 1); mean_int: mean z; bbox_y0, bbox_x0, bbox_y1, bbox_x1 (half-open).
    """
    cols = ["label", "y", "x", "area", "depth", "eq_diam", "eccentricity", "orientation", "major", "minor",
            "elongation", "mean_int", "bbox_y0", "bbox_x0", "bbox_y1", "bbox_x1", "n_seeds", "seed_sigma"]
    if labels.max() == 0:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in cols})
    t = pd.DataFrame(regionprops_table(
        labels, intensity_image=np.asarray(z, np.float32),
        properties=("label", "centroid", "area", "equivalent_diameter_area", "eccentricity", "orientation",
                    "major_axis_length", "minor_axis_length", "intensity_mean", "intensity_max", "bbox")))
    t = t.rename(columns={"centroid-0": "y", "centroid-1": "x", "equivalent_diameter_area": "eq_diam",
                          "major_axis_length": "major", "minor_axis_length": "minor", "intensity_mean": "mean_int",
                          "intensity_max": "depth", "bbox-0": "bbox_y0", "bbox-1": "bbox_x0", "bbox-2": "bbox_y1",
                          "bbox-3": "bbox_x1"})
    t["elongation"] = t["major"] / np.maximum(t["minor"], 1.0)
    t["n_seeds"] = info.loc[t["label"], "n_seeds"].to_numpy()
    t["seed_sigma"] = info.loc[t["label"], "seed_sigma"].to_numpy()
    return t[cols].astype({"label": np.int64}).reset_index(drop=True)
