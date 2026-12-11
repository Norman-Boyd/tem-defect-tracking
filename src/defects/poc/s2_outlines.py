"""S2 (POC_PLAN.md): defect outlines on the ROI stack, grain boundaries excluded.

Wraps the M1/M2 chain that already exists for the dev clip, unchanged: background subtraction, inversion and robust
normalization (preprocess.flatten / normalize), blob candidates (detect.find_candidates: scale-space LoG plus regional
maxima), half-depth outlines with the watershed saddle rule (segment.segment_seeds) and the size / band filters
(filters.rejection_reasons), all through detect.detect_frame. The chain runs twice per frame and S2 merges the results:

  large pass  background sigma `bg_sigma_px` (30 px), the M1/M2 settings. Finds big dark features (rafts, clusters).
  small pass  background sigma `small.bg_sigma_px` (8 px), lighter denoise, LoG scales up to `small.max_sigma`. A defect a few
              px across has a contrast of 20-60 gray levels, but with a 30 px background the local sigma that z is divided by
              is ~18 gl (texture at every scale) against a pixel noise of ~7 gl, so only ~20% of the clearly visible
              dots reach z = 3. Removing the mid-scale texture with a smaller background sigma raises their z.
              A big feature is partly flattened away at that sigma, which is why the large pass is kept.
  merge       every kept large region stays; a kept small region is dropped ("overlaps_large") if it shares a pixel with one.

then S2 adds the plan's ignore-mask step, the brightness cut, and the distance to the boundary.

Brightness. A region is rejected with reason "dim" if the static background (time-mean of the ROI frames, Gaussian-smoothed at
`bg_sigma_px`) at its centroid is below `bright_min_gl`, and tagged `brightness_class` "marginal" below `reliable_min_gl` and
"bright" above. Why those two numbers: the negative control (same chain on -z, scripts/poc_s2_control.py) finds, per 1000 px,
roughly the same density of compact -z spots everywhere while +z density rises steeply with brightness: below ~110 gl +z is
below -z (noise dominates), at 110-120 gl they are about equal, above 120 gl +z is 3-5 times -z (numbers in configs/poc.yaml).
The map is static so the region does not flicker from frame to frame.
`bright_min_gl: 0` switches the cut off: nothing is "dim" and everything below `reliable_min_gl` is "marginal".

Deviations from the plan's wording: threshold_snr is 3.0 not 4.0 (M2's choice on this clip); normalization is M1's local robust one, but over a circle of radius `local_radius_px` around each pixel
(preprocess.disk_center_scale) instead of M1's 32 px block grid;
the shape filters are off: `max_area_px` and `max_elongation` are null in configs/poc.yaml, so there is no limit on how large or how long
an outline can be (M2's were area 2000 and elongation 4 with major axis 60 px; the `band` filter was the one aimed at bend contours and
thickness fringes, so expect long band-like outlines now); only the minimum area stays; the
peak-height filter equals the seed threshold; the second (small) pass and the brightness cut are additions, made because the
one-pass 4.0 version found only the largest dark features. The crop is flattened on its own, so the outer ~16 px of the ROI see
reflected pixels (measured with M1's block normalization and the 30 px background: |z difference| vs the full-frame M1 stack: median
0.28 sigma in the outer 8 px, 0.13 at 16-32 px, 0.07 beyond; not re-measured for the circle).

Reads   data/poc/<id>/S0_stabilize/stack.zarr                   (S0)
        data/poc/<id>/S1_ignore/ignore_mask.zarr, gb_dist.zarr  (S1)
Writes  data/poc/<id>/S2_outlines/labels.zarr          T×H×W uint32, kept regions of both passes, 0 = background; ids unique per frame
        data/poc/<id>/S2_outlines/detections.parquet   one row per kept region
        data/poc/<id>/S2_outlines/rejected.parquet     one row per rejected region, with `reject_reason`
        data/poc/<id>/S2_outlines/bg_mean_gl.zarr      H×W float32, the static background map in gray levels
        data/poc/<id>/S2_outlines/bright_mask.zarr     H×W uint8, 1 = bg_mean_gl >= bright_min_gl (the analysed part; the
                                                       ignore band is S1's and is separate)
        each with a .json sidecar.

detections.parquet columns: frame (ROI-stack index; source frame = frame + roi.t0), label (the id in labels.zarr[frame]),
scale ("large" / "small": the pass that found it), y, x (centroid, ROI px), area (px), depth (peak z of that pass: the two
passes' z are not on one scale), eq_diam, eccentricity, orientation (skimage convention, radians), major, minor, elongation,
mean_int, bbox_y0, bbox_x0, bbox_y1, bbox_x1 (half-open), n_seeds (candidates merged into the region), seed_sigma, bg_gl
(smooth per-frame background in gray levels at the centroid), bg_mean_gl (the static map), brightness_class, gb_dist (px to the
nearest drawn boundary, bilinear at the centroid). "ignore_mask", "dim" and "overlaps_large" are only added to regions that passed
every other test, so their counts are how many valid-looking regions each removed; the other reasons are those of
defects.filters. Later stages read only `detections.parquet` and `labels.zarr`.
"""

from __future__ import annotations

import shutil
import time

import numpy as np
import pandas as pd
import zarr
from scipy import ndimage as ndi

from .. import detect, filters, io, memory, parallel, preprocess as pp
from . import common

_STACK = _MASK = _DIST = _BGMEAN = _CFGS = _POC = None   # set before the pool forks so workers inherit them without pickling

TABLE_DROP = ["reject_reason", "kept", "in_ignore"]
EXTRA_REASONS = ("ignore_mask", "dim", "overlaps_large")


# `detect` keys of the POC config that are optional: when absent the value comes from configs/default.yaml (where it was chosen on this
# clip), so a config written before they existed still gives the same result. key -> (section of the effective config, key in it)
OPTIONAL_KEYS = {"background": ("preprocess", "background"), "poly_order": ("preprocess", "poly_order"),
                 "denoise_sigma_px": ("preprocess", "denoise_sigma_px"), "local_sigma_floor_frac": ("preprocess", "local_sigma_floor_frac"),
                 "num_sigma": ("detect", "num_sigma"), "log_overlap": ("detect", "log_overlap"),
                 "min_distance_px": ("detect", "min_distance_px"), "merge_radius_px": ("detect", "merge_radius_px"),
                 "snap_radius_px": ("detect", "snap_radius_px"), "max_len_px": ("filters", "max_len_px")}


def build_config(poc_cfg: dict, base: dict | None = None, scale: str = "large") -> dict:
    """The sections detect.detect_frame and preprocess need: configs/default.yaml (`base`) with the POC `detect` values on top.
    scale "small" swaps in the small pass's background sigma, denoise and largest LoG scale.
    `seed_depth_frac` (default 0.75) is the share of threshold_snr that a seed must reach to be segmented at all."""
    base = base or io.load_config()
    d = poc_cfg["detect"]
    thr = float(d["threshold_snr"])
    cfg = {
        "preprocess": {**base["preprocess"], "bg_sigma_px": d["bg_sigma_px"], "normalize": "disk",
                       "local_radius_px": d["local_radius_px"], "local_stride_px": d.get("local_stride_px", 4)},
        "detect": {**base["detect"], "min_sigma": d["min_sigma"], "max_sigma": d["max_sigma"], "threshold_snr": thr,
                   "min_seed_depth": d.get("seed_depth_frac", 0.75) * thr},
        "segment": {**base["segment"], "half_depth": d["half_depth"], "min_area_px": d["min_area_px"]},
        "filters": {**base["filters"], "max_area_px": d["max_area_px"], "max_elongation": d["max_elongation"], "min_snr": thr},
    }
    for key, (section, name) in OPTIONAL_KEYS.items():
        if key in d:
            cfg[section][name] = d[key]
    if scale == "small":
        s = d["small"]
        cfg["preprocess"] |= {"bg_sigma_px": s["bg_sigma_px"], "denoise_sigma_px": s["denoise_sigma_px"]}
        cfg["detect"]["max_sigma"] = s["max_sigma"]
    elif scale != "large":
        raise ValueError(f"scale must be 'large' or 'small', got {scale!r}")
    return cfg


def time_mean(stack) -> np.ndarray:
    """float32 H×W: the mean over the stack's frames, accumulated one frame at a time."""
    acc = np.zeros(stack.shape[1:], np.float64)
    for k in range(stack.shape[0]):
        acc += stack[k]
    return (acc / stack.shape[0]).astype(np.float32)


def background_map(stack, sigma_px: float) -> np.ndarray:
    """float32 gray-level map: the time-mean of the stack, Gaussian-smoothed."""
    return ndi.gaussian_filter(time_mean(stack), sigma_px, mode="reflect")


def merge_passes(large: dict, small: dict) -> dict:
    """Combine two `detect.detect_frame` results for one frame. Small-pass label ids are shifted past the large pass's so ids stay
    unique per frame; a kept small region that shares a pixel with a kept large region becomes rejected ("overlaps_large").
    Returns {"kept": uint32 labels (disjoint regions of both passes), "table": every region of both, with `scale`}."""
    lt, st = large["table"].copy(), small["table"].copy()
    offset = int(lt["label"].max()) if len(lt) else 0
    lt["scale"], st["scale"] = "large", "small"
    kept_small = np.asarray(small["kept"])
    ids = st.loc[st["kept"], "label"].to_numpy(dtype=np.int64)
    lut = np.zeros(int(kept_small.max()) + 1, np.uint32)
    if len(ids):
        hit = np.asarray(ndi.maximum((np.asarray(large["kept"]) > 0).astype(np.uint8), kept_small, index=ids)) > 0
        lut[ids[~hit]] = ids[~hit] + offset
        overlapped = st["label"].isin(ids[hit])
        st.loc[overlapped, "reject_reason"] = "overlaps_large"
        st.loc[overlapped, "kept"] = False
    st["label"] = st["label"] + offset
    return {"kept": np.where(np.asarray(large["kept"]) > 0, large["kept"], lut[kept_small]).astype(np.uint32),
            "table": pd.concat([lt, st], ignore_index=True)}


def score_maps(frame: np.ndarray, cfgs: dict, steps: bool = False) -> dict:
    """The part of `detect_one` that does not depend on any threshold: {"bg": the large pass's smooth background of the frame in gray
    levels, "z": {pass: z map}}. Split out so that an interactive preview can keep these and only redo the detection when a threshold
    moves. With `steps=True` also {"steps": {pass: {"blurred": the background blur, "diff": blurred - raw (defects positive), "smooth": diff
    after the second, small blur}}} for display; z is the same either way."""
    f = np.asarray(frame, np.float32)
    bg = pp.gaussian_background(f, cfgs["large"]["preprocess"]["bg_sigma_px"])
    zs, parts = {}, {}
    for scale, cfg in cfgs.items():
        pcfg = cfg["preprocess"]
        if steps:
            diff = pp.flatten(f, pcfg | {"denoise_sigma_px": 0})
            sigma = pcfg.get("denoise_sigma_px") or 0
            r = ndi.gaussian_filter(diff, sigma, mode="reflect") if sigma else diff
            parts[scale] = {"blurred": f + diff, "diff": diff, "smooth": r}
        else:
            r = pp.flatten(f, pcfg)
        zs[scale] = pp.normalize(r, pcfg)[0]
    return {"bg": bg, "z": zs} | ({"steps": parts} if steps else {})


def detect_scores(scores: dict, cfgs: dict, ignore_mask: np.ndarray, gb_dist: np.ndarray, bg_mean: np.ndarray,
                  bright_min_gl: float, reliable_min_gl: float, polarity: int = 1) -> dict:
    """`score_maps` output -> {"kept": uint32 labels, "rejected": uint32 labels (display only: every outline that was found and dropped,
    ids as in the table), "table": every region of both passes with kept / reject_reason}. `polarity=-1` is the mirror test: the same
    chain on -z, with the same ignore band and brightness cut."""
    outs = {scale: detect.detect_frame(scores["z"][scale], cfg, None, scores["bg"], polarity=polarity) for scale, cfg in cfgs.items()}
    out = merge_passes(outs["large"], outs["small"])
    tab, kept = out["table"], out["kept"]
    h, w = kept.shape
    iy, ix = np.round(tab["y"]).astype(int).clip(0, h - 1), np.round(tab["x"]).astype(int).clip(0, w - 1)
    tab["in_ignore"] = ignore_mask[iy, ix] > 0
    tab["bg_mean_gl"] = bg_mean[iy, ix]
    tab["brightness_class"] = np.where(tab["bg_mean_gl"] >= reliable_min_gl, "bright",
                                       np.where(tab["bg_mean_gl"] >= bright_min_gl, "marginal", "dim"))
    tab["gb_dist"] = ndi.map_coordinates(gb_dist, [tab["y"].to_numpy(), tab["x"].to_numpy()], order=1, mode="nearest")
    drop = tab["kept"] & (tab["in_ignore"] | (tab["brightness_class"] == "dim"))
    for i in tab.index[drop]:
        tab.at[i, "reject_reason"] = "|".join(r for r, hit in (("ignore_mask", tab.at[i, "in_ignore"]),
                                                                ("dim", tab.at[i, "brightness_class"] == "dim")) if hit)
    tab["kept"] = tab["reject_reason"] == ""
    keep = np.zeros(int(kept.max()) + 1, np.uint32)
    ids = tab.loc[tab["kept"], "label"].to_numpy(dtype=np.int64)
    keep[ids] = ids
    final = keep[kept]
    offset = int(outs["large"]["table"]["label"].max()) if len(outs["large"]["table"]) else 0
    lk, lr = np.asarray(outs["large"]["kept"]), np.asarray(outs["large"]["rejected"])
    sk, sr = np.asarray(outs["small"]["kept"]), np.asarray(outs["small"]["rejected"])
    shift = lambda a: np.where(a > 0, a.astype(np.int64) + offset, 0)
    shown = np.where(lk > 0, lk, np.where(lr > 0, lr, np.where(sk > 0, shift(sk), shift(sr))))
    return {"kept": final, "rejected": np.where(final > 0, 0, shown).astype(np.uint32), "table": tab}


def detect_one(frame: np.ndarray, cfgs: dict, ignore_mask: np.ndarray, gb_dist: np.ndarray, bg_mean: np.ndarray,
               bright_min_gl: float, reliable_min_gl: float) -> dict:
    """One ROI frame (gray levels) -> {"kept": uint32 labels, "table": every region of both passes with kept / reject_reason}."""
    out = detect_scores(score_maps(frame, cfgs), cfgs, ignore_mask, gb_dist, bg_mean, bright_min_gl, reliable_min_gl)
    return {"kept": out["kept"], "table": out["table"]}


def _job(i):
    out = detect_one(_STACK[i], _CFGS, _MASK, _DIST, _BGMEAN, _POC["detect"]["bright_min_gl"], _POC["detect"]["reliable_min_gl"])
    out["table"].insert(0, "frame", i)
    return i, out["kept"], out["table"]


def run(cfg: dict, workers: int | None = None) -> dict:
    global _STACK, _MASK, _DIST, _BGMEAN, _CFGS, _POC
    s0, s1 = common.stage_dir(cfg, "S0"), common.stage_dir(cfg, "S1")
    inputs = [s0 / "stack.zarr", s1 / "ignore_mask.zarr", s1 / "gb_dist.zarr"]
    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing; run `python scripts/run_poc.py --from {'S0' if p.parent == s0 else 'S1'}` first")
    stack = io.open_stack(inputs[0])
    mask = zarr.open_array(inputs[1], mode="r")[:]
    dist = zarr.open_array(inputs[2], mode="r")[:]
    if mask.shape != stack.shape[1:] or dist.shape != mask.shape:
        raise ValueError(f"ignore mask {mask.shape} / distance {dist.shape} do not match the ROI stack {stack.shape}; rerun S1")
    n = stack.shape[0]
    workers = workers or parallel.default_workers()
    d = cfg["detect"]
    cfgs = {scale: build_config(cfg, scale=scale) for scale in ("large", "small")}

    out_dir = common.stage_dir(cfg, "S2")
    out_dir.mkdir(parents=True, exist_ok=True)
    bg_mean = background_map(stack, d["bg_sigma_px"])
    bright = (bg_mean >= d["bright_min_gl"]).astype(np.uint8)
    bg_path, bright_path = out_dir / "bg_mean_gl.zarr", out_dir / "bright_mask.zarr"
    io.create_zarr(bg_path, bg_mean.shape, np.float32)[...] = bg_mean
    io.create_zarr(bright_path, bright.shape, np.uint8)[...] = bright
    analysed = bright.astype(bool) & (mask == 0)
    print(f"S2: bright part (background >= {d['bright_min_gl']} gl): {100 * bright.mean():.1f}% of the ROI, "
          f"{100 * analysed.mean():.1f}% once the ignore band is removed")

    labels_path, part = out_dir / "labels.zarr", out_dir / "labels.zarr.partial"
    if part.exists():
        shutil.rmtree(part)
    _STACK, _MASK, _DIST, _BGMEAN, _CFGS, _POC = stack, mask, dist, bg_mean, cfgs, cfg
    tables = []
    t0 = time.time()
    try:
        with memory.MemoryGuard(cfg["memory"]["min_available_gib"], label="S2") as guard:
            print(f"S2: {n} frames {stack.shape[1:]}, {workers} workers; two passes")
            for scale, c in cfgs.items():
                print(f"  {scale}: background {c['preprocess']['bg_sigma_px']} px, denoise {c['preprocess']['denoise_sigma_px']} px, "
                      f"LoG sigma {c['detect']['min_sigma']}-{c['detect']['max_sigma']}, threshold {c['detect']['threshold_snr']}")
            z_out = io.create_zarr(part, stack.shape, np.uint32)
            for i, kept, tab in parallel.pmap(_job, range(n), workers, chunksize=1, window=4 * workers):
                z_out[i] = kept
                tables.append(tab)
            del z_out
            if labels_path.exists():
                shutil.rmtree(labels_path)
            part.rename(labels_path)
    finally:
        _STACK = _MASK = _DIST = _BGMEAN = _CFGS = _POC = None
    secs = time.time() - t0

    det = pd.concat(tables, ignore_index=True)
    kept, rejected = det[det["kept"]].drop(columns=TABLE_DROP), det[~det["kept"]].drop(columns=["kept"])
    kept.to_parquet(out_dir / "detections.parquet", index=False)
    rejected.to_parquet(out_dir / "rejected.parquet", index=False)

    per_frame = kept.groupby("frame").size().reindex(range(n), fill_value=0)
    reasons = {r: int(rejected["reject_reason"].str.contains(r, regex=False).sum()) for r in (*filters.REASONS, *EXTRA_REASONS)}
    summary = {"n_frames": n, "n_kept": int(len(kept)), "n_rejected": int(len(rejected)),
               "kept_per_frame": {"min": int(per_frame.min()), "median": float(per_frame.median()), "max": int(per_frame.max())},
               "kept_by_scale": kept["scale"].value_counts().to_dict(),
               "kept_by_brightness_class": kept["brightness_class"].value_counts().to_dict(),
               "reject_reason_counts": reasons, "regions_with_merged_seeds": int((kept["n_seeds"] > 1).sum()),
               "bright_min_gl": d["bright_min_gl"], "reliable_min_gl": d["reliable_min_gl"],
               "bright_fraction_of_roi": float(bright.mean()), "analysed_fraction_of_roi": float(analysed.mean()),
               "frame_offset": cfg["roi"]["t0"], "seconds": secs, "workers": workers,
               "memory": {"min_available_gib": guard.min_available_gib, "peak_pressure_gib": guard.peak_used_gib,
                          "guard_floor_gib": guard.floor}}
    for p in (labels_path, out_dir / "detections.parquet", out_dir / "rejected.parquet", bg_path, bright_path):
        io.write_sidecar(p, {"effective": cfgs, "poc_detect": d}, inputs, extra={"s2": summary})

    print(f"\n=== S2 summary ===\n{n} frames in {secs:.1f}s; kept {len(kept)} regions "
          f"(per frame min/median/max {summary['kept_per_frame']['min']}/{summary['kept_per_frame']['median']:.0f}/{summary['kept_per_frame']['max']}), "
          f"rejected {len(rejected)}\nkept by pass {summary['kept_by_scale']}, by brightness class {summary['kept_by_brightness_class']}\n"
          f"reject reasons (a region can have several): {reasons}")
    print(f"median kept area {kept['area'].median():.0f} px (equivalent diameter {kept['eq_diam'].median():.1f} px), "
          f"{100 * (kept['area'] < 30).mean():.0f}% under 30 px; median distance to boundary {kept['gb_dist'].median():.0f} px")
    print(guard.summary())
    return summary
