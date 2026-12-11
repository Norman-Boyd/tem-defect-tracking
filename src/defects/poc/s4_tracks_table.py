"""S4: one row per track, summarizing the S3 detections (the statistics file).

Reads   data/poc/<id>/S3_tracks/nodes.parquet, edges.parquet     (S3)
        data/poc/<id>/S2_outlines/labels.zarr                    (only its shape: number of frames, ROI height and width)
        data/poc/<id>/S0_stabilize/stack.zarr.json               (the noise floor, if it exists)
Writes  data/poc/<id>/S4_track_table/tracks.parquet              one row per `track_id`, columns below
        data/poc/<id>/S4_track_table/tracks.parquet.json         sidecar: settings, units, noise floor, counts

A "track" is S3's `track_id`: a chain of detections joined by link / gap edges. It ends at an accepted merge and the merged
region starts a new track, and likewise at a split (POC_PLAN.md calls these chains segments). Nothing here follows a defect through
an event; `start_reason` / `end_reason` say which tracks are joined by one, and `defect_ids` is S3's list of defect numbers.

Units. Everything is in pixels and frames of the ROI stack (`frame` = ROI-stack index; source frame = frame + roi.t0, recorded in the
sidecar). There are no nm or second columns: nm_per_px and s_per_frame are still placeholders (the sidecar records them, with
`placeholder`), so a column named nm or s would be a lie. When they are real, multiply lengths by nm_per_px and divide rates by
s_per_frame.

Columns
  track_id, defect_ids                  S3 id; sorted union of the defect numbers on the track (a list of ints)
  start_frame, end_frame                first and last frame with a detection
  n_detections                          detections on the track
  lifetime_frames                       end_frame - start_frame + 1 (counts the frames a gap edge bridged)
  n_gap_frames                          lifetime_frames - n_detections: frames bridged without a detection
  at_least_min_len                      lifetime_frames >= features.min_len (the same cut S3 reports and the spot check uses)
  start_reason, end_reason              why the track begins / ends, first match wins
        start: video_start (first frame of the stack), merge or split (an accepted event edge arrives at the first detection),
               roi_edge (the first outline touches the ROI border), appears
        end:   video_end (last frame), merge or split (an event edge leaves the last detection), roi_edge, disappears
  left_censored, right_censored         start_reason / end_reason is video_start or roi_edge / video_end or roi_edge. These are the
                                        tracks whose true start / end is not seen: use them in survival analysis, never a raw mean.
                                        A track that ends in merge or split is neither dead nor censored here; that is the analysis'
                                        call. "disappears" includes defects lost because they entered the ignore band or the dim
                                        area, which S4 cannot tell apart from a real loss.
  area_first, area_last, area_mean, area_max          px^2 (S2 `area`)
  area_slope_px2_per_frame              least-squares slope of area against frame; NaN with fewer than 3 detections
  eq_diam_mean, eq_diam_max             px
  y_start, x_start, y_end, x_end        centroid of the first and last detection (ROI pixels)
  disp_y, disp_x, net_disp_px           last minus first centroid, and its length
  path_length_px                        sum of the steps between consecutive detections. Centroid jitter adds to every step, so this
                                        overestimates the motion of a slow defect; net_disp_px underestimates the motion of one that
                                        returns. NaN for a single detection (as is everything below).
  net_speed_px_per_frame                net_disp_px / (end_frame - start_frame)
  mean_speed_px_per_frame               path_length_px / (end_frame - start_frame)
  disp_below_noise_floor                net_disp_px <= the rms residual shift to the first frame that S0 measured on the stabilized
                                        ROI (`residual.to_reference.rms_px`). True: the displacement cannot be told from leftover
                                        registration error ("below noise floor", not "immobile"). False does not prove the defect moved:
                                        the centroid's own jitter is not in that number. NA when S0's record is missing.
  gb_dist_mean, gb_dist_min, gb_dist_max, gb_dist_start, gb_dist_end     S2 `gb_dist`: distance of the outline's centroid to the nearest
                                        hand-drawn boundary, px (the first and last detection for start / end)
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .. import io
from . import common

COLUMNS = ["track_id", "defect_ids", "start_frame", "end_frame", "n_detections", "lifetime_frames", "n_gap_frames", "at_least_min_len",
           "start_reason", "end_reason", "left_censored", "right_censored",
           "area_first", "area_last", "area_mean", "area_max", "area_slope_px2_per_frame", "eq_diam_mean", "eq_diam_max",
           "y_start", "x_start", "y_end", "x_end", "disp_y", "disp_x", "net_disp_px", "path_length_px",
           "net_speed_px_per_frame", "mean_speed_px_per_frame", "disp_below_noise_floor",
           "gb_dist_mean", "gb_dist_min", "gb_dist_max", "gb_dist_start", "gb_dist_end"]


def _slope(frame: pd.Series, value: pd.Series, track: pd.Series) -> pd.Series:
    """Least-squares slope of `value` on `frame` within each track (closed form from group sums); NaN below 3 points."""
    d = pd.DataFrame({"t": track.to_numpy(), "x": (frame - frame.groupby(track).transform("min")).to_numpy(float),
                      "v": value.to_numpy(float)})
    d["xx"], d["xv"] = d["x"] ** 2, d["x"] * d["v"]
    s = d.groupby("t").agg(n=("x", "size"), sx=("x", "sum"), sv=("v", "sum"), sxx=("xx", "sum"), sxv=("xv", "sum"))
    den = s["n"] * s["sxx"] - s["sx"] ** 2
    ok = (s["n"] >= 3) & (den > 0)
    return ((s["n"] * s["sxv"] - s["sx"] * s["sv"]) / den.where(ok)).where(ok)


def track_table(nodes: pd.DataFrame, edges: pd.DataFrame, n_frames: int, roi_hw: tuple[int, int], min_len: int,
                noise_floor_px: float | None = None) -> pd.DataFrame:
    """The table described in the module docstring. `nodes` and `edges` are S3's; `n_frames` and `roi_hw` (height, width) are those of the
    ROI stack; `noise_floor_px` is the displacement below which motion is called below the noise floor (None: unknown)."""
    if len(nodes) == 0:
        return pd.DataFrame(columns=COLUMNS)
    n = nodes.sort_values(["track_id", "frame"]).reset_index(drop=True)
    h, w = roi_hw
    n["touches_edge"] = (n["bbox_y0"] <= 0) | (n["bbox_x0"] <= 0) | (n["bbox_y1"] >= h) | (n["bbox_x1"] >= w)
    g = n.groupby("track_id", sort=True)
    n["step"] = np.hypot(g["y"].diff(), g["x"].diff())                  # NaN on each track's first detection
    g = n.groupby("track_id", sort=True)
    first, last = g.head(1).set_index("track_id"), g.tail(1).set_index("track_id")

    t = pd.DataFrame(index=first.index)
    t["defect_ids"] = pd.Series({tid: sorted({int(v) for ids in s for v in ids}) for tid, s in g["defect_ids"]})
    t["start_frame"], t["end_frame"] = first["frame"].astype(int), last["frame"].astype(int)
    t["n_detections"] = g.size()
    t["lifetime_frames"] = t["end_frame"] - t["start_frame"] + 1
    t["n_gap_frames"] = t["lifetime_frames"] - t["n_detections"]
    t["at_least_min_len"] = t["lifetime_frames"] >= min_len

    def arrivals(kind):
        return set(edges.loc[edges["type"] == kind, "target"])

    def departures(kind):
        return set(edges.loc[edges["type"] == kind, "source"])

    t["start_reason"] = np.select(
        [(t["start_frame"] == 0).to_numpy(), first["node_id"].isin(arrivals("merge")).to_numpy(),
         first["node_id"].isin(arrivals("split")).to_numpy(), first["touches_edge"].to_numpy()],
        ["video_start", "merge", "split", "roi_edge"], "appears")
    t["end_reason"] = np.select(
        [(t["end_frame"] == n_frames - 1).to_numpy(), last["node_id"].isin(departures("merge")).to_numpy(),
         last["node_id"].isin(departures("split")).to_numpy(), last["touches_edge"].to_numpy()],
        ["video_end", "merge", "split", "roi_edge"], "disappears")
    t["left_censored"] = t["start_reason"].isin(["video_start", "roi_edge"])
    t["right_censored"] = t["end_reason"].isin(["video_end", "roi_edge"])

    t["area_first"], t["area_last"] = first["area"], last["area"]
    t["area_mean"], t["area_max"] = g["area"].mean(), g["area"].max()
    t["area_slope_px2_per_frame"] = _slope(n["frame"], n["area"], n["track_id"])
    t["eq_diam_mean"], t["eq_diam_max"] = g["eq_diam"].mean(), g["eq_diam"].max()

    t["y_start"], t["x_start"], t["y_end"], t["x_end"] = first["y"], first["x"], last["y"], last["x"]
    several = t["n_detections"] >= 2
    t["disp_y"], t["disp_x"] = (t["y_end"] - t["y_start"]).where(several), (t["x_end"] - t["x_start"]).where(several)
    t["net_disp_px"] = np.hypot(t["disp_y"], t["disp_x"])
    t["path_length_px"] = g["step"].sum(min_count=1).where(several)
    span = (t["end_frame"] - t["start_frame"]).where(several)
    t["net_speed_px_per_frame"] = t["net_disp_px"] / span
    t["mean_speed_px_per_frame"] = t["path_length_px"] / span
    below = pd.array([pd.NA] * len(t), dtype="boolean")
    if noise_floor_px is not None:
        below = pd.array((t["net_disp_px"] <= noise_floor_px).where(several), dtype="boolean")
    t["disp_below_noise_floor"] = below

    t["gb_dist_mean"], t["gb_dist_min"], t["gb_dist_max"] = g["gb_dist"].mean(), g["gb_dist"].min(), g["gb_dist"].max()
    t["gb_dist_start"], t["gb_dist_end"] = first["gb_dist"], last["gb_dist"]
    return t.reset_index()[COLUMNS]


def _noise_floor(cfg: dict) -> tuple[float | None, dict]:
    """The rms residual shift to the first frame from S0's sidecar, and what was read (empty if there is no record)."""
    side = common.stage_dir(cfg, "S0") / "stack.zarr.json"
    if not side.exists():
        return None, {}
    try:
        s0 = json.loads(side.read_text())["s0"]
        return float(s0["residual"]["to_reference"]["rms_px"]), {"to_reference_rms_px": float(s0["residual"]["to_reference"]["rms_px"]),
                                                               "consecutive_rms_px": float(s0["noise_floor_px"])}
    except (ValueError, KeyError, TypeError):
        return None, {}


def run(cfg: dict, workers: int | None = None) -> dict:
    s2, s3 = common.stage_dir(cfg, "S2"), common.stage_dir(cfg, "S3")
    inputs = [s3 / "nodes.parquet", s3 / "edges.parquet", s2 / "labels.zarr"]
    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing; run `python scripts/run_poc.py --from S2` first")
    t0 = time.time()
    nodes, edges = pd.read_parquet(inputs[0]), pd.read_parquet(inputs[1])
    n_frames, h, w = io.open_stack(inputs[2]).shape
    floor, floor_record = _noise_floor(cfg)
    min_len = cfg["features"]["min_len"]
    tracks = track_table(nodes, edges, n_frames, (h, w), min_len, floor)

    out_dir = common.stage_dir(cfg, "S4")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "tracks.parquet"
    tracks.to_parquet(path, index=False)

    long = tracks["at_least_min_len"]
    summary = {
        "n_tracks": int(len(tracks)), "n_at_least_min_len": int(long.sum()), "min_len": min_len,
        "left_censored": int(tracks["left_censored"].sum()), "right_censored": int(tracks["right_censored"].sum()),
        "start_reason": {k: int(v) for k, v in tracks["start_reason"].value_counts().items()},
        "end_reason": {k: int(v) for k, v in tracks["end_reason"].value_counts().items()},
        "n_with_motion": int(tracks["net_disp_px"].notna().sum()),
        "n_below_noise_floor": int(tracks["disp_below_noise_floor"].fillna(False).sum()),
        "noise_floor": floor_record, "units": common.resolve_units(cfg), "frame_offset": cfg["roi"]["t0"],
        "roi_stack": {"n_frames": int(n_frames), "height": int(h), "width": int(w)}, "seconds": time.time() - t0,
    }
    io.write_sidecar(path, {"features.min_len": min_len}, inputs + ([common.stage_dir(cfg, "S0") / "stack.zarr.json"] if floor_record else []),
                     extra={"s4": summary})

    print("\n=== S4 summary ===")
    print(f"{summary['n_tracks']} tracks -> {path}; {summary['n_at_least_min_len']} last at least {min_len} frames")
    print(f"start: {summary['start_reason']}; end: {summary['end_reason']}")
    print(f"censored: {summary['left_censored']} at the start, {summary['right_censored']} at the end (video or ROI edge)")
    if floor_record:
        print(f"{summary['n_below_noise_floor']} of {summary['n_with_motion']} tracks with 2+ detections moved no more than the S0 residual "
              f"drift ({floor:.3f} px rms); units are px and frames (placeholder: {summary['units']['placeholder']})")
    else:
        print("S0 has no noise-floor record: disp_below_noise_floor is NA")
    return summary
