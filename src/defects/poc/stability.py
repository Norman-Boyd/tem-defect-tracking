"""Which detections are unstable? Run the S2 detector at two cutoffs, compare the outlines, rank them (STABILITY_PLAN.md).

The two runs use the existing S2 code unchanged (`s2_outlines.score_maps` / `detect_scores`, so the same two passes, the same
ignore band and brightness cut) on the existing S0 stack and S1 masks. The only settings that differ are the three that
`build_config` derives from `detect.threshold_snr` (the seed cutoff, the seed floor and the final peak filter); `threshold_configs`
checks that and refuses to run otherwise. The z maps do not depend on the cutoff, so each frame is scored once and detected twice.
The brightness map is the time mean of the whole S0 stack, as in S2, so a development run on a few frames uses the same dim part
as a run on the whole video.

What "k" means (see `s2_outlines`): a peak height in z, where z = (background - frame - local median) / local MAD-sigma, over a 16 px
disk. Defects are dark in the frames and positive in z.

Measures, per detection of the lower-cutoff run (call it A; the stricter run is B), against B's detections in the same frame, with
IoU = |a & b| / |a | b|:
  missing         1 if no B outline has IoU >= iou_min with it
  pieces          how many B outlines have IoU >= iou_min with it
  outline_change  1 - best IoU over B (1 if missing)
  best_iou        the best IoU itself (0 if nothing overlaps; kept so a missing detection still shows how close it came)
  best_label      the B label with that IoU (0 if nothing overlaps)
  area_ratio      area of that B outline / its own area (NaN if missing)
  contrast        (contrast_zero_at - depth) / (contrast_zero_at - lower cutoff), clipped to [0, 1]: 1 = peak z at the lower cutoff,
                  0 = at or above contrast_zero_at. `depth` is the peak z of the pass that found it; the two passes' z are not on
                  one scale.
  score           missing * w1 + (pieces >= 2) * w2 + outline_change * w3 + contrast * w4.
Deviation from the plan's wording: the plan writes the second term as min(pieces - 1, 1), which is -1 for a missing detection
(pieces = 0) and would subtract w2 from the most unstable detections; the intended term is "one defect or several", so it is 1 when
pieces >= 2 and 0 otherwise. `pieces` keeps its raw value.

B outlines with no A outline of IoU >= iou_min ("only at the stricter cutoff") are counted, not scored.

Tracks. The S3 tracker (`s3_tracks.track`, unchanged) runs on A and on B. Per A track: mean and max score, the fraction of its
detections that are missing at B, and how often the detection switches between present and missing along the track. Each A edge
(link / gap / merge / split) and accepted event is flagged when B has no counterpart: a link or gap edge has one if both ends have
a matching B detection (best_iou >= iou_min) in the same B track; a merge or split edge if B has an edge of that type between the
matching detections; an accepted event if B has an accepted event of the same type with a matched parent among its parents and a
matched child among its children.

Review list. Detections of A are ranked by score and picked greedily, skipping one that would put more than `max_per_track`
items on its S3 track or more than `max_per_tile` on its `tile_px` square (ROI coordinates, tiles anchored at the ROI's top left)
within any `window_frames` consecutive frames. `random_fraction` of the list is drawn at random from the detections not picked
(the caps do not apply to them), and those items are put at random positions among the ranked ones, which keep their order.

Reads   data/poc/<id>/S0_stabilize/stack.zarr, S1_ignore/ignore_mask.zarr, gb_dist.zarr
Writes  <out>/labels_k<lo>.zarr, labels_k<hi>.zarr          kept labels, index 0 = first analysed ROI frame
        <out>/detections_k<lo>.parquet, detections_k<hi>.parquet   the S2 detection columns (`depth` = peak z, `mean_int` = mean z)
                                                                  plus source_frame; `frame` is the ROI-stack index, as in S2
        <out>/stability_detections.parquet   the lower-cutoff detections with the measures, score, track_id, node_id
        <out>/stability_tracks.parquet, stability_edges.parquet, stability_events.parquet   (A graph, flagged against B)
        <out>/stability_only_k<hi>.parquet   the B outlines with no A partner
        <out>/bg_mean_gl.zarr, bright_mask.zarr   the static background and the analysed (bright enough) part, as in S2
        <out>/review/review_list.csv, <out>/stability_summary.json; each with a .json sidecar.
"""

from __future__ import annotations

import copy
import json
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from .. import io, memory, parallel
from . import common, s2_outlines
from .s3_tracks import overlap_pairs, track

_STACK = _MASK = _DIST = _BGMEAN = _CFGS = _POC = None   # set before the pool forks so workers inherit them without pickling

THRESHOLD_KEYS = {"detect.threshold_snr", "detect.min_seed_depth", "filters.min_snr"}    # what `build_config` derives from the cutoff
MEASURES = ["missing", "pieces", "outline_change", "best_iou", "best_label", "area_ratio", "contrast"]
REVIEW_COLUMNS = ["item_id", "source_frame", "frame", "label", "track_id", "y_roi", "x_roi", "y_full", "x_full", "crop_y0_full", "crop_x0_full",
                  "crop_y0_roi", "crop_x0_roi", "crop_size", "score", *MEASURES, "depth", "area", "gb_dist", "score_rank", "is_random"]


def tag(k: float) -> str:
    return f"k{k:.1f}"


# ---------------------------------------------------------------- the two configurations

def _diff(a: dict, b: dict, prefix: str = "") -> list[str]:
    out = []
    for key in sorted(set(a) | set(b)):
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
            out += _diff(a[key], b[key], path)
        elif a.get(key) != b.get(key):
            out.append(path)
    return out


def threshold_configs(poc_cfg: dict, thresholds) -> tuple[dict, list[str]]:
    """({k: {"large": cfg, "small": cfg}}, the dotted keys that differ between the runs), the S2 configs for each cutoff, built from
    the same POC config. Raises if anything but the keys derived from the cutoff differs."""
    cfgs = {}
    for k in thresholds:
        c = copy.deepcopy(poc_cfg)
        c["detect"]["threshold_snr"] = float(k)
        cfgs[float(k)] = {scale: s2_outlines.build_config(c, scale=scale) for scale in ("large", "small")}
    ks = list(cfgs)
    differing = set()
    for k in ks[1:]:
        for scale in ("large", "small"):
            differing |= set(_diff(cfgs[ks[0]][scale], cfgs[k][scale]))
    if differing != THRESHOLD_KEYS:
        raise ValueError(f"the runs must differ only in {sorted(THRESHOLD_KEYS)}, but differ in {sorted(differing)}")
    return cfgs, sorted(differing)


# ---------------------------------------------------------------- step 1: detect at both cutoffs

def _job(i):
    scores = s2_outlines.score_maps(_STACK[i], _CFGS[next(iter(_CFGS))])
    d = _POC["detect"]
    out = {}
    for k, cfgs in _CFGS.items():
        res = s2_outlines.detect_scores(scores, cfgs, _MASK, _DIST, _BGMEAN, d["bright_min_gl"], d["reliable_min_gl"])
        tab = res["table"]
        tab = tab[tab["kept"]].drop(columns=s2_outlines.TABLE_DROP)
        tab.insert(0, "frame", i)
        out[k] = (res["kept"], tab)
    return i, out


def detect_frames(stack, first: int, last: int, cfgs: dict, poc_cfg: dict, mask, dist, bg_mean, workers: int):
    """Yield (ROI frame index, {k: (kept labels, kept-region table)}) for frames [first, last), in order."""
    global _STACK, _MASK, _DIST, _BGMEAN, _CFGS, _POC
    _STACK, _MASK, _DIST, _BGMEAN, _CFGS, _POC = stack, mask, dist, bg_mean, cfgs, poc_cfg
    try:
        yield from parallel.pmap(_job, range(first, last), workers, chunksize=1, window=4 * workers)
    finally:
        _STACK = _MASK = _DIST = _BGMEAN = _CFGS = _POC = None


# ---------------------------------------------------------------- step 2: compare the outlines of one frame

def compare_frame(la: np.ndarray, lb: np.ndarray, iou_min: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(A, B): one row per outline of `la` with its measures against `lb` (columns label, area, best_iou, best_label, pieces,
    missing, outline_change, area_ratio), and one row per outline of `lb` (label, area, partners = how many A outlines have
    IoU >= iou_min with it, overlaps_any = shares at least a pixel with an A outline)."""
    la, lb = np.asarray(la), np.asarray(lb)
    area_a, area_b = np.bincount(la.ravel(), minlength=1), np.bincount(lb.ravel(), minlength=1)
    area_a[0] = area_b[0] = 0
    ids_a, ids_b = np.flatnonzero(area_a), np.flatnonzero(area_b)
    ov = overlap_pairs(la, lb)
    ov["iou"] = ov["inter"] / (area_a[ov["a"].to_numpy()] + area_b[ov["b"].to_numpy()] - ov["inter"]).astype(float) if len(ov) else pd.Series(dtype=float)
    close = ov[ov["iou"] >= iou_min]
    best = ov.sort_values(["a", "iou", "b"], ascending=[True, False, True]).drop_duplicates("a").set_index("a")

    A = pd.DataFrame({"label": ids_a.astype(np.int64), "area": area_a[ids_a].astype(np.int64)})
    A["best_iou"] = A["label"].map(best["iou"]).fillna(0.0)
    A["best_label"] = A["label"].map(best["b"]).fillna(0).astype(np.int64)
    A["pieces"] = A["label"].map(close.groupby("a").size()).fillna(0).astype(np.int64)
    A["missing"] = (A["pieces"] == 0).astype(np.int64)
    A["outline_change"] = np.where(A["missing"] == 1, 1.0, 1.0 - A["best_iou"])
    a_b = np.where(A["best_label"] > 0, area_b[A["best_label"].to_numpy()], np.nan)
    A["area_ratio"] = np.where(A["missing"] == 1, np.nan, a_b / A["area"])

    B = pd.DataFrame({"label": ids_b.astype(np.int64), "area": area_b[ids_b].astype(np.int64)})
    B["partners"] = B["label"].map(close.groupby("b").size()).fillna(0).astype(np.int64)
    B["overlaps_any"] = B["label"].isin(ov["b"])
    return A, B


def contrast_measure(depth, lower: float, zero_at: float) -> np.ndarray:
    """1 at peak z = `lower` (just passes the lower cutoff), falling linearly to 0 at `zero_at` and above."""
    return np.clip((zero_at - np.asarray(depth, float)) / (zero_at - lower), 0.0, 1.0)


def score(df: pd.DataFrame, weights: dict) -> pd.Series:
    """missing * w1 + (pieces >= 2) * w2 + outline_change * w3 + contrast * w4 (the module docstring says why not min(pieces - 1, 1))."""
    return (df["missing"] * weights["missing"] + (df["pieces"] >= 2) * weights["pieces"]
            + df["outline_change"] * weights["outline_change"] + df["contrast"] * weights["contrast"]).astype(float)


def compare_runs(labels_a, labels_b, det_a: pd.DataFrame, det_b: pd.DataFrame, first: int, last: int, scfg: dict, lower: float):
    """(det_a with the measures and score, B outlines with no partner in A). `labels_*[j]` is ROI frame first + j; `det_*` carry the
    ROI-stack index in `frame`."""
    parts_a, parts_b = [], []
    for j in range(last - first):
        A, B = compare_frame(labels_a[j], labels_b[j], scfg["iou_min"])
        A.insert(0, "frame", first + j)
        B.insert(0, "frame", first + j)
        parts_a.append(A.drop(columns="area"))
        parts_b.append(B)
    A, B = pd.concat(parts_a, ignore_index=True), pd.concat(parts_b, ignore_index=True)
    out = det_a.merge(A, on=["frame", "label"], how="left", validate="one_to_one")
    if out["missing"].isna().any() or len(out) != len(det_a) or len(A) != len(det_a):
        raise ValueError("the detection table and the label images disagree about which outlines exist")
    out[["missing", "pieces", "best_label"]] = out[["missing", "pieces", "best_label"]].astype(np.int64)
    out["contrast"] = contrast_measure(out["depth"], lower, scfg["contrast_zero_at"])
    out["score"] = score(out, scfg["weights"])
    only_b = B[B["partners"] == 0].merge(det_b[["frame", "label", "y", "x", "depth", "scale"]], on=["frame", "label"], how="left")
    return out, only_b


# ---------------------------------------------------------------- step 4: tracks

def track_table(det: pd.DataFrame) -> pd.DataFrame:
    """One row per track of the lower-cutoff run. A switch is two consecutive detections of the track (in frame order) of which one
    is missing at the stricter cutoff and the other is not; `switch_rate` = switches / (detections - 1)."""
    d = det.sort_values(["track_id", "frame", "label"])
    prev = d.groupby("track_id")["missing"].shift()
    d = d.assign(_switch=((prev.notna()) & (prev != d["missing"])).astype(int))
    g = d.groupby("track_id")
    t = pd.DataFrame({"n_det": g.size(), "frame_first": g["frame"].min(), "frame_last": g["frame"].max(),
                      "mean_score": g["score"].mean(), "max_score": g["score"].max(), "frac_missing": g["missing"].mean(),
                      "n_switches": g["_switch"].sum()})
    t["span_frames"] = t["frame_last"] - t["frame_first"] + 1
    t["switch_rate"] = np.where(t["n_det"] > 1, t["n_switches"] / (t["n_det"] - 1).clip(lower=1), np.nan)
    return t.reset_index()


def node_map(nodes_a: pd.DataFrame, nodes_b: pd.DataFrame, det_a: pd.DataFrame) -> np.ndarray:
    """For each A node (by node_id), the node_id of its matching B detection (best IoU >= iou_min), or -1."""
    m = nodes_a[["node_id", "frame", "label"]].merge(det_a[["frame", "label", "best_label", "missing"]], on=["frame", "label"], how="left")
    key_b = nodes_b.set_index(["frame", "label"])["node_id"]
    idx = pd.MultiIndex.from_arrays([m["frame"], np.where(m["missing"] == 1, 0, m["best_label"])])
    nid = key_b.reindex(idx).fillna(-1).to_numpy().astype(np.int64)
    out = np.full(len(nodes_a), -1, np.int64)
    out[m["node_id"].to_numpy()] = nid
    return out


def flag_counterparts(ga: dict, gb: dict, det_a: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(A's edges, A's events), each with `counterpart_in_b`: see the module docstring. Events that were not accepted get NaN."""
    a2b = node_map(ga["nodes"], gb["nodes"], det_a)
    track_b = np.zeros(len(gb["nodes"]), np.int64)
    track_b[gb["nodes"]["node_id"].to_numpy()] = gb["nodes"]["track_id"].to_numpy()
    typed_b = {(int(s), int(t), ty) for s, t, ty in zip(gb["edges"]["source"], gb["edges"]["target"], gb["edges"]["type"])}

    edges = ga["edges"].copy()
    ok = []
    for s, t, ty in zip(edges["source"], edges["target"], edges["type"]):
        ms, mt = a2b[s], a2b[t]
        if ms < 0 or mt < 0:
            ok.append(False)
        elif ty in ("link", "gap"):
            ok.append(bool(track_b[ms] == track_b[mt]))
        else:
            ok.append((int(ms), int(mt), ty) in typed_b)
    edges["counterpart_in_b"] = pd.Series(ok, index=edges.index, dtype=bool)
    edges["track_a"] = ga["nodes"].set_index("node_id")["track_id"].reindex(edges["source"]).to_numpy()

    ev = ga["events"].copy()
    acc_b = gb["events"][gb["events"]["accepted"].astype(bool)] if len(gb["events"]) else gb["events"]
    b_sets = [(r.type, set(map(int, r.parents)), set(map(int, r.children))) for r in acc_b.itertuples()]
    flags = []
    for r in ev.itertuples():
        if not r.accepted:
            flags.append(np.nan)
            continue
        mp = {int(a2b[p]) for p in r.parents} - {-1}
        mc = {int(a2b[c]) for c in r.children} - {-1}
        flags.append(float(any(ty == r.type and mp & bp and mc & bc for ty, bp, bc in b_sets)))
    ev["counterpart_in_b"] = flags
    return edges, ev


def add_edge_counts(tracks: pd.DataFrame, edges: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Per-track counts of link / gap edges and accepted merge / split events with no counterpart at the stricter cutoff."""
    links = edges[edges["type"].isin(["link", "gap"])]
    n_links = links.groupby("track_a").size()
    n_bad = links[~links["counterpart_in_b"]].groupby("track_a").size()
    acc = events[events["accepted"].astype(bool)] if len(events) else events
    n_ev, n_ev_bad = Counter(), Counter()
    for r in acc.itertuples():
        for tr in set(r.parent_tracks) | set(r.child_tracks):
            n_ev[int(tr)] += 1
            n_ev_bad[int(tr)] += int(r.counterpart_in_b == 0.0)
    out = tracks.copy()
    out["n_links"] = out["track_id"].map(n_links).fillna(0).astype(int)
    out["n_links_no_counterpart"] = out["track_id"].map(n_bad).fillna(0).astype(int)
    out["n_events"] = out["track_id"].map(n_ev).fillna(0).astype(int)
    out["n_events_no_counterpart"] = out["track_id"].map(n_ev_bad).fillna(0).astype(int)
    return out


# ---------------------------------------------------------------- step 5: the review list

def _window_ok(frames: list[int], f: int, window: int, cap: int) -> bool:
    """Would adding an item at frame f keep every `window` consecutive frames at `cap` items or fewer?"""
    fr = sorted([*frames, f])
    return all(fr[i + cap] - fr[i] >= window for i in range(len(fr) - cap))


def select_review(det: pd.DataFrame, rcfg: dict) -> tuple[pd.DataFrame, dict]:
    """(det rows in review order with `item_id`, `is_random`, `score_rank`), and a dict of counts. See the module docstring."""
    n, tile = int(rcfg["n_items"]), int(rcfg["tile_px"])
    n_rand = int(round(rcfg["random_fraction"] * n))
    d = det.reset_index(drop=True)
    order = d.sort_values(["score", "frame", "label"], ascending=[False, True, True]).index.to_numpy()
    d["score_rank"] = 0
    d.loc[order, "score_rank"] = np.arange(1, len(d) + 1)
    tiles = list(zip((d["y"] // tile).astype(int), (d["x"] // tile).astype(int)))
    frames, tracks = d["frame"].to_numpy(), d["track_id"].to_numpy()

    picked: list[int] = []
    per_track: Counter = Counter()
    per_tile: dict = defaultdict(list)
    skipped = Counter()
    for i in order:
        if len(picked) >= n - n_rand:
            break
        if per_track[tracks[i]] >= rcfg["max_per_track"]:
            skipped["track"] += 1
        elif not _window_ok(per_tile[tiles[i]], int(frames[i]), rcfg["window_frames"], rcfg["max_per_tile"]):
            skipped["tile"] += 1
        else:
            picked.append(int(i))
            per_track[tracks[i]] += 1
            per_tile[tiles[i]].append(int(frames[i]))

    rng = np.random.default_rng(rcfg["seed"])
    rest = np.setdiff1d(np.arange(len(d)), picked)
    rand = [int(i) for i in rng.choice(rest, size=min(n_rand, len(rest)), replace=False)]
    total = len(picked) + len(rand)
    slots = set(rng.choice(total, size=len(rand), replace=False).tolist()) if rand else set()
    ranked_it, rand_it = iter(picked), iter(rand)
    seq = [next(rand_it) if pos in slots else next(ranked_it) for pos in range(total)]
    out = d.loc[seq].copy()
    rset = set(rand)
    out["is_random"] = [i in rset for i in seq]
    out.insert(0, "item_id", np.arange(1, total + 1))
    info = {"n_items": total, "n_ranked": len(picked), "n_random": len(rand), "ranked_shortfall": (n - n_rand) - len(picked),
            "skipped_by_track_cap": int(skipped["track"]), "skipped_by_tile_cap": int(skipped["tile"]),
            "tiles_used": len({tiles[i] for i in picked})}
    return out.reset_index(drop=True), info


def review_table(items: pd.DataFrame, roi: dict, shape_hw: tuple[int, int], crop_px: int) -> pd.DataFrame:
    """The review_list.csv columns: positions in ROI and full-frame pixels and the crop's top-left corner (the crop is clamped to lie
    inside the ROI, where the labels exist), so that a corrected mask in crop pixels maps back to full-frame pixels."""
    h, w = shape_hw
    size = int(min(crop_px, h, w))
    cy = np.clip(np.round(items["y"]).astype(int) - size // 2, 0, h - size)
    cx = np.clip(np.round(items["x"]).astype(int) - size // 2, 0, w - size)
    t = items.copy()
    t["y_roi"], t["x_roi"] = t["y"].round(2), t["x"].round(2)
    t["y_full"], t["x_full"] = (t["y"] + roi["y0"]).round(2), (t["x"] + roi["x0"]).round(2)
    t["crop_y0_roi"], t["crop_x0_roi"], t["crop_size"] = cy, cx, size
    t["crop_y0_full"], t["crop_x0_full"] = cy + roi["y0"], cx + roi["x0"]
    return t[REVIEW_COLUMNS].copy()


# ---------------------------------------------------------------- check against the S2 outputs that already exist

def verify_against_s2(out_dir: str | Path, s2_dirs, first: int, last: int) -> list[dict]:
    """Compare this run's label images with existing S2 outputs (folders holding labels.zarr and its sidecar) frame by frame. An S2
    folder counts for the run whose cutoff it was made with, if it covers the frames. Returns one dict per folder."""
    out_dir, res = Path(out_dir), []
    for s2 in map(Path, s2_dirs):
        side = json.loads((s2 / "labels.zarr.json").read_text())
        k = float(side["config"]["poc_detect"]["threshold_snr"])
        mine = out_dir / f"labels_{tag(k)}.zarr"
        rec = {"s2_dir": str(s2), "threshold_snr": k, "frames": [first, last]}
        if not mine.exists():
            res.append(rec | {"compared": False, "reason": f"this run has no cutoff {k}"})
            continue
        ref, new = zarr.open_array(s2 / "labels.zarr", mode="r"), zarr.open_array(mine, mode="r")
        if last > ref.shape[0]:
            res.append(rec | {"compared": False, "reason": f"that S2 run has only {ref.shape[0]} frames"})
            continue
        bad = [first + j for j in range(last - first) if not np.array_equal(ref[first + j], new[j])]
        res.append(rec | {"compared": True, "identical_frames": (last - first) - len(bad), "differing_frames": bad,
                          "s2_git": side.get("git", {}).get("commit")})
    return res


# ---------------------------------------------------------------- the run

def run(cfg: dict, frames=None, out_dir=None, workers: int | None = None) -> dict:
    scfg, roi, d = cfg["stability"], cfg["roi"], cfg["detect"]
    lo, hi = sorted(float(k) for k in scfg["thresholds"])
    f0, f1 = (frames or scfg.get("frames") or [roi["t0"], roi["t1"]])
    s0, s1 = common.stage_dir(cfg, "S0"), common.stage_dir(cfg, "S1")
    inputs = [s0 / "stack.zarr", s1 / "ignore_mask.zarr", s1 / "gb_dist.zarr"]
    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing; run `python scripts/run_poc.py --from {'S0' if p.parent == s0 else 'S1'}` first")
    side = Path(str(inputs[0]) + ".json")
    if side.exists():
        made_for = json.loads(side.read_text()).get("config", {}).get("roi", {})
        if any(made_for.get(k) != roi[k] for k in ("y0", "y1", "x0", "x1", "t0")):
            raise ValueError(f"S0's stack was made for the ROI {made_for}, not {roi}")
    stack = io.open_stack(inputs[0])
    mask, dist = zarr.open_array(inputs[1], mode="r")[:], zarr.open_array(inputs[2], mode="r")[:]
    first, last = f0 - roi["t0"], f1 - roi["t0"]
    if not 0 <= first < last <= stack.shape[0]:
        raise ValueError(f"source frames [{f0}, {f1}) are not inside the S0 stack, which holds frames {roi['t0']} to {roi['t0'] + stack.shape[0]}")
    n, (h, w) = last - first, stack.shape[1:]
    workers = workers or parallel.default_workers()
    out = Path(out_dir) if out_dir else io.data_dir(cfg, "poc", cfg["clip_id"], "stability")
    (out / "review").mkdir(parents=True, exist_ok=True)

    cfgs, differing = threshold_configs(cfg, [lo, hi])
    t_start, phase = time.time(), {}
    bg_mean = s2_outlines.background_map(stack, d["bg_sigma_px"])
    print(f"stability: source frames [{f0}, {f1}) = {n} frames of the {h}x{w} ROI, cutoffs {lo} and {hi}, {workers} workers; "
          f"the runs differ only in {differing}")

    tables = {lo: [], hi: []}
    labels = {}
    t = time.time()
    with memory.MemoryGuard(cfg["memory"]["min_available_gib"], label="stability") as guard:
        for k in (lo, hi):
            path = out / f"labels_{tag(k)}.zarr"
            if path.exists():
                shutil.rmtree(path)
            labels[k] = io.create_zarr(path, (n, h, w), np.uint32)
        for i, res in detect_frames(stack, first, last, cfgs, cfg, mask, dist, bg_mean, workers):
            for k in (lo, hi):
                labels[k][i - first] = res[k][0]
                tables[k].append(res[k][1])
    phase["detect"] = time.time() - t
    det = {}
    for k in (lo, hi):
        det[k] = pd.concat(tables[k], ignore_index=True).sort_values(["frame", "label"]).reset_index(drop=True)
        det[k].insert(1, "source_frame", det[k]["frame"] + roi["t0"])
    del labels
    labels = {k: zarr.open_array(out / f"labels_{tag(k)}.zarr", mode="r") for k in (lo, hi)}
    print(f"  detected {len(det[lo])} outlines at {lo}, {len(det[hi])} at {hi} ({phase['detect']:.1f} s)")

    t = time.time()
    sd, only_b = compare_runs(labels[lo], labels[hi], det[lo], det[hi], first, last, scfg, lo)
    graphs = {}
    for k in (lo, hi):
        local = det[k].assign(frame=det[k]["frame"] - first)
        g = track(lambda j, a=labels[k]: a[j], local, n, cfg["track"])
        g["nodes"]["frame"] += first
        g["edges"]["frame"] += first
        g["events"]["frame"] += first
        graphs[k] = g
    nodes = graphs[lo]["nodes"][["frame", "label", "node_id", "track_id"]]
    sd = sd.merge(nodes, on=["frame", "label"], how="left", validate="one_to_one")
    edges, events = flag_counterparts(graphs[lo], graphs[hi], sd)
    tracks = add_edge_counts(track_table(sd), edges, events)
    phase["compare_and_track"] = time.time() - t

    items, review_info = select_review(sd, scfg["review"])
    review = review_table(items, roi, (h, w), scfg["review"]["crop_px"])

    files = {}
    bright = (bg_mean >= d["bright_min_gl"]).astype(np.uint8)       # the dim part both runs skip, kept for the figures
    for name, arr in (("bg_mean_gl", bg_mean), ("bright_mask", bright)):
        files[name] = out / f"{name}.zarr"
        io.create_zarr(files[name], arr.shape, arr.dtype)[...] = arr
    for k in (lo, hi):
        files[f"detections_{tag(k)}"] = out / f"detections_{tag(k)}.parquet"
        det[k].to_parquet(files[f"detections_{tag(k)}"], index=False)
    for name, df in (("stability_detections", sd), ("stability_tracks", tracks), ("stability_edges", edges), ("stability_events", events),
                     (f"stability_only_{tag(hi)}", only_b)):
        files[name] = out / f"{name}.parquet"
        df.to_parquet(files[name], index=False)
    files["review_list"] = out / "review" / "review_list.csv"
    review.to_csv(files["review_list"], index=False)

    pf = lambda k: det[k].groupby("frame").size().reindex(range(first, last), fill_value=0)
    q = lambda s: {n_: float(s.quantile(p)) for n_, p in (("min", 0), ("p25", .25), ("median", .5), ("p75", .75), ("p90", .9), ("p99", .99), ("max", 1))}
    summary = {
        "source_frames": [f0, f1], "n_frames": n, "thresholds": [lo, hi], "differing_config_keys": differing, "roi_shape": [h, w],
        "n_detections": {tag(lo): int(len(det[lo])), tag(hi): int(len(det[hi]))},
        "per_frame": {tag(k): {"min": int(pf(k).min()), "median": float(pf(k).median()), "max": int(pf(k).max())} for k in (lo, hi)},
        "only_at_stricter": {"iou_min": scfg["iou_min"], "no_partner": int(len(only_b)), "no_pixel_overlap": int((~only_b["overlaps_any"]).sum())},
        "missing": {"n": int(sd["missing"].sum()), "fraction": float(sd["missing"].mean())},
        "pieces": {str(p): int((sd["pieces"] == p).sum()) for p in range(3)} | {"3+": int((sd["pieces"] >= 3).sum())},
        "outline_change": q(sd["outline_change"]), "area_ratio": q(sd["area_ratio"].dropna()), "contrast": q(sd["contrast"]), "score": q(sd["score"]),
        "tracks": {"n_tracks": int(len(tracks)), "n_ge_min_len": int((tracks["span_frames"] >= cfg["features"]["min_len"]).sum()),
                   "edges": {k: int(v) for k, v in edges["type"].value_counts().items()},
                   "links_no_counterpart": int((~edges.loc[edges["type"].isin(["link", "gap"]), "counterpart_in_b"]).sum()),
                   "events_accepted": int(events["accepted"].sum()) if len(events) else 0,
                   "events_no_counterpart": int((events["counterpart_in_b"] == 0.0).sum()) if len(events) else 0},
        "review": review_info | {"n_random_in_list": int(review["is_random"].sum())},
        "seconds": {**phase, "total": time.time() - t_start}, "workers": workers,
        "memory": {"min_available_gib": guard.min_available_gib, "peak_pressure_gib": guard.peak_used_gib, "guard_floor_gib": guard.floor},
    }
    files["stability_summary"] = out / "stability_summary.json"
    files["stability_summary"].write_text(json.dumps(summary, indent=2))
    record = {"stability": scfg, "roi": roi, "source_frames": [f0, f1], "detect": d, "track": cfg["track"],
              "effective": {tag(k): cfgs[k] for k in (lo, hi)}, "differing_config_keys": differing}
    for p in files.values():
        io.write_sidecar(p, record, inputs, extra={"stability": summary})
    for k in (lo, hi):
        io.write_sidecar(out / f"labels_{tag(k)}.zarr", record, inputs, extra={"stability": summary})

    print(f"\n=== stability summary ===\n{summary['n_detections']} outlines; per frame {summary['per_frame']}")
    print(f"missing at {hi}: {summary['missing']['n']} ({100 * summary['missing']['fraction']:.1f}%); pieces {summary['pieces']}; "
          f"{summary['only_at_stricter']['no_partner']} outlines only at {hi} ({summary['only_at_stricter']['no_pixel_overlap']} with no pixel shared)")
    print(f"score median {summary['score']['median']:.2f}, p90 {summary['score']['p90']:.2f}, max {summary['score']['max']:.2f}; "
          f"tracks {summary['tracks']['n_tracks']}, links with no counterpart {summary['tracks']['links_no_counterpart']}")
    print(f"review list: {review_info}")
    print(f"{summary['seconds']['total']:.1f} s; {guard.summary()}")
    return summary
