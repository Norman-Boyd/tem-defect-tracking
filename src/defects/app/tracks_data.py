"""Reads the S0-S3 outputs for the track viewer and draws one frame of them. No Qt in here.

Same drawing rules as scripts/make_poc_video.py (colours from defects.poc.overlay: a track of at least `features.min_len` frames gets its
own colour, a shorter one is grey; green ring at an accepted merge, red at a split, for `EVENT_FRAMES` frames), at image resolution, with
the tails and rings left to the canvas to draw as vectors. Colour can instead follow the detection pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import io
from ..poc import common, overlay
from . import render

COLOUR_MODES = ("track", "pass")


class TrackData:
    def __init__(self, cfg: dict):
        d = {s: common.stage_dir(cfg, s) for s in ("S0", "S2", "S3")}
        for need in (d["S0"] / "stack.zarr", d["S2"] / "labels.zarr", d["S3"] / "nodes.parquet"):
            if not need.exists():
                raise FileNotFoundError(f"{need} is missing: run the stages up to S3 first")
        self.t0 = cfg["roi"]["t0"]
        self.stack = io.open_stack(d["S0"] / "stack.zarr")
        self.labels = io.open_stack(d["S2"] / "labels.zarr")
        self.nodes = pd.read_parquet(d["S3"] / "nodes.parquet").sort_values(["track_id", "frame"])
        ev = pd.read_parquet(d["S3"] / "events.parquet")
        self.events = ev[ev["accepted"]] if len(ev) else ev
        self.min_len = cfg["features"]["min_len"]
        self.colours = overlay.track_colours(self.nodes, self.min_len)
        self.by_frame = {int(f): g for f, g in self.nodes.groupby("frame")}
        self.per_track = {int(t): g[["frame", "y", "x"]].to_numpy() for t, g in self.nodes.groupby("track_id")}
        self.n_frames = self.stack.shape[0]
        self.lo, self.hi = np.percentile(np.asarray(self.stack[0]), [1, 99])

    # ------------------------------------------------------------------ drawing
    def frame_rgb(self, t: int) -> np.ndarray:
        return render.gray_rgb(np.asarray(self.stack[t], np.float32), self.lo, self.hi)

    def colour_of(self, track_id: int, scale: str, mode: str) -> tuple[int, int, int]:
        if mode == "pass":
            return render.BLUE if scale == "large" else render.ORANGE
        return self.colours[track_id]

    def outlines(self, t: int, mode: str = "track") -> np.ndarray:
        lab = np.asarray(self.labels[t])
        d = self.by_frame.get(t)
        if d is None or not lab.any():
            return np.zeros((*lab.shape, 4), np.uint8)
        lut = np.zeros((int(lab.max()) + 1, 3), np.uint8)
        for label, tid, scale in zip(d["label"], d["track_id"], d["scale"]):
            lut[int(label)] = self.colour_of(int(tid), scale, mode)
        return render.outline_rgba(lab, lut)

    def tails(self, t: int, length: int) -> list[tuple[tuple[int, int, int], np.ndarray]]:
        """(colour, N×2 array of (x, y) centroids) for each track present at frame t, over the last `length` frames."""
        out = []
        d = self.by_frame.get(t)
        if d is None:
            return out
        for tid in d["track_id"]:
            pts = self.per_track[int(tid)]
            sel = pts[(pts[:, 0] >= t - length) & (pts[:, 0] <= t)]
            if len(sel) >= 2:
                out.append((self.colours[int(tid)], sel[:, [2, 1]]))
        return out

    def rings(self, t: int) -> list[tuple[float, float, str]]:
        """(x, y, "merge" | "split") of the accepted events of the last `EVENT_FRAMES` frames."""
        if not len(self.events):
            return []
        e = self.events[(self.events["frame"] <= t) & (self.events["frame"] > t - overlay.EVENT_FRAMES)]
        return [(float(x), float(y), ty) for x, y, ty in zip(e["x"], e["y"], e["type"])]

    # ------------------------------------------------------------------ queries
    def track_at(self, t: int, x: float, y: float, radius: float = 6.0) -> int | None:
        """The track whose outline contains (x, y) at frame t, else the nearest centroid within `radius` px."""
        d = self.by_frame.get(t)
        if d is None:
            return None
        lab = int(np.asarray(self.labels[t])[int(y), int(x)])
        hit = d[d["label"] == lab] if lab else d.iloc[0:0]
        if len(hit):
            return int(hit["track_id"].iloc[0])
        dist = np.hypot(d["x"].to_numpy() - x, d["y"].to_numpy() - y)
        return int(d["track_id"].iloc[int(dist.argmin())]) if dist.min() <= radius else None

    def describe(self, track_id: int) -> str:
        pts = self.per_track[track_id]
        span = int(pts[-1, 0] - pts[0, 0] + 1)
        d = self.nodes[self.nodes["track_id"] == track_id]
        txt = (f"<b>track {track_id}</b> · frames {int(pts[0, 0])}–{int(pts[-1, 0])} ({span} long, {len(pts)} detections; "
               f"source frames {self.t0 + int(pts[0, 0])}–{self.t0 + int(pts[-1, 0])})")
        if span < self.min_len:
            txt += f" · shorter than {self.min_len}: grey"
        step = np.hypot(*np.diff(pts[:, [2, 1]], axis=0).T) / np.maximum(np.diff(pts[:, 0]), 1) if len(pts) > 1 else np.zeros(1)
        txt += f" · mean area {d['area'].mean():.0f} px² · mean step {step.mean():.2f} px/frame · {d['scale'].iloc[0]}-spot pass"
        if len(self.events):
            ev = self.events[self.events["parent_tracks"].map(lambda t: track_id in t) | self.events["child_tracks"].map(lambda t: track_id in t)]
            if len(ev):
                txt += " · " + ", ".join(f"{n} {k}{'s' if n > 1 else ''}" for k, n in ev["type"].value_counts().items())
        return txt
