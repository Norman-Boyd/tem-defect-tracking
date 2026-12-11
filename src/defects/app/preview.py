"""Live preview of the S2 detection on one frame, for the app. No Qt in here.

The preview does not need any pipeline output: it opens the stabilized stack lazily, cuts the ROI of the current settings out of it, and
calls the same functions S2 calls (`s2_outlines.score_maps`, `detect_scores`), so what it shows for a frame is what a run of S2 with
the same settings, boundary and brightness map writes for that frame (tests/test_app_preview.py checks this).

Caches, so that moving a threshold does not redo the slow part: the time-mean image of the ROI (once per ROI), the smoothed brightness
map (per blur size), the ignore mask and distance map (per boundary and band width), and the score maps of a frame (per frame and per
blur / normalization settings). A threshold change reruns only the detection from the cached score maps.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .. import io
from ..poc import s1_ignore, s2_outlines

MAX_SCORES = 8               # score-map sets kept (about 4 MB per pass per frame)


class RoiView:
    """A stack-like view of the ROI of a bigger stack: `shape`, and `view[k]` is ROI frame k as float32. Works as the `stack` argument of
    `s2_outlines.time_mean` and `s1_ignore.mean_image`."""

    def __init__(self, stack, roi: dict):
        self.stack, self.roi = stack, roi
        self.shape = (roi["t1"] - roi["t0"], roi["y1"] - roi["y0"], roi["x1"] - roi["x0"])

    def __getitem__(self, k: int) -> np.ndarray:
        r = self.roi
        return np.asarray(self.stack[r["t0"] + k, r["y0"]:r["y1"], r["x0"]:r["x1"]], np.float32)


def check_roi(roi: dict, shape_thw: tuple, valid: dict | None) -> None:
    """ValueError unless the ROI is a non-empty box inside the stack (and inside the never-padded region, when it is known)."""
    n, h, w = shape_thw
    if not (0 <= roi["t0"] < roi["t1"] <= n):
        raise ValueError(f"frames [{roi['t0']}, {roi['t1']}) are not inside the {n}-frame stack")
    if not (0 <= roi["y0"] < roi["y1"] <= h and 0 <= roi["x0"] < roi["x1"] <= w):
        raise ValueError(f"box y [{roi['y0']}, {roi['y1']}) x [{roi['x0']}, {roi['x1']}) is not inside the {h}x{w} frame")
    if valid and (roi["y0"] < valid["y0"] or roi["y1"] > valid["y1"] or roi["x0"] < valid["x0"] or roi["x1"] > valid["x1"]):
        raise ValueError(f"box y [{roi['y0']}, {roi['y1']}) x [{roi['x0']}, {roi['x1']}) reaches pixels that stabilization filled in; "
                         f"the usable part is y [{valid['y0']}, {valid['y1']}) x [{valid['x0']}, {valid['x1']})")


@dataclass
class PreviewResult:
    k: int                                   # ROI frame index
    frame: np.ndarray                        # raw ROI frame, gray levels
    scores: dict                             # s2_outlines.score_maps(steps=True) of the frame
    real: dict                               # detect_scores: kept / rejected labels and the region table
    mirror: dict | None                      # the same on -z (None when not asked for)
    ctx: dict                                # ignore_mask, gb_dist, bg_mean
    cfgs: dict                               # effective chain settings per pass
    seconds: float = 0.0                     # wall time of the request (set by the caller)

    def summary(self) -> dict:
        tab = self.real["table"]
        kept = tab[tab["kept"]]
        rej = tab[~tab["kept"]]["reject_reason"]
        out = {"kept": int(len(kept)), "by_pass": {s: int((kept["scale"] == s).sum()) for s in ("large", "small")},
               "rejected": {r: int(rej.str.contains(r, regex=False).sum()) for r in sorted(set("|".join(rej).split("|")) - {""})},
               "median_area": float(kept["area"].median()) if len(kept) else float("nan"),
               "ignored_fraction": float((self.ctx["ignore_mask"] > 0).mean())}
        if self.mirror is not None:
            m = self.mirror["table"]
            mk = m[m["kept"]]
            out["mirror_kept"] = int(len(mk))
            out["mirror_by_pass"] = {s: int((mk["scale"] == s).sum()) for s in ("large", "small")}
            out["mirror_ratio"] = out["mirror_kept"] / out["kept"] if out["kept"] else float("nan")
        return out


class Preview:
    def __init__(self, stack_path: str | Path):
        self.path = Path(stack_path)
        self.stack = io.open_stack(self.path)
        side = Path(str(self.path) + ".json")
        self.valid = json.loads(side.read_text()).get("stabilization", {}).get("valid_region") if side.exists() else None
        self._lock = threading.RLock()
        self._means: OrderedDict = OrderedDict()
        self._smooth: OrderedDict = OrderedDict()
        self._geom: OrderedDict = OrderedDict()
        self._scores: OrderedDict = OrderedDict()

    @property
    def shape(self) -> tuple:
        return tuple(self.stack.shape)

    @staticmethod
    def _remember(cache: OrderedDict, key, make, limit: int):
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        cache[key] = make()
        while len(cache) > limit:
            cache.popitem(last=False)
        return cache[key]

    def view(self, roi: dict) -> RoiView:
        check_roi(roi, self.shape, self.valid)
        return RoiView(self.stack, roi)

    def frame(self, roi: dict, k: int) -> np.ndarray:
        return self.view(roi)[k]

    def mean_first(self, roi: dict, n_frames: int) -> np.ndarray:
        """The picture the boundary is drawn on: mean of the first `n_frames` ROI frames (as scripts/draw_ignore.py shows)."""
        return s1_ignore.mean_image(self.view(roi), n_frames)

    def mean_first_full(self, roi: dict, n_frames: int) -> np.ndarray:
        """The same average over the whole stabilized frame (for choosing the box)."""
        t0 = roi["t0"]
        n = min(n_frames, self.shape[0] - t0)
        acc = np.zeros(self.shape[1:], np.float64)
        for k in range(n):
            acc += self.stack[t0 + k]
        return (acc / n).astype(np.float32)

    def context(self, cfg: dict, paths_yx: list[np.ndarray]) -> dict:
        """ignore_mask (uint8), gb_dist (float32) and bg_mean (float32, smoothed static brightness) for the ROI, boundary and settings."""
        roi, d = cfg["roi"], cfg["detect"]
        view = self.view(roi)
        h, w = view.shape[1:]
        rkey = tuple(roi[k] for k in ("t0", "t1", "y0", "y1", "x0", "x1"))
        with self._lock:
            mean = self._remember(self._means, rkey, lambda: s2_outlines.time_mean(view), 2)
            bg_mean = self._remember(self._smooth, (rkey, float(d["bg_sigma_px"])),
                                     lambda: ndi.gaussian_filter(mean, d["bg_sigma_px"], mode="reflect"), 4)
            pkey = (h, w, tuple(np.asarray(p, float).tobytes() for p in paths_yx))
            dist = self._remember(self._geom, pkey, lambda: s1_ignore.distance_to_paths((h, w), paths_yx) if paths_yx
                                  else np.full((h, w), 1e4, np.float32), 4)
        half = cfg["ignore"]["gb_width_px"] / 2
        return {"ignore_mask": (dist <= half).astype(np.uint8) if paths_yx else np.zeros((h, w), np.uint8), "gb_dist": dist, "bg_mean": bg_mean}

    def run(self, cfg: dict, k: int, paths_yx: list[np.ndarray], mirror: bool = False) -> PreviewResult:
        roi, d = cfg["roi"], cfg["detect"]
        cfgs = {s: s2_outlines.build_config(cfg, scale=s) for s in ("large", "small")}
        frame = self.frame(roi, k)
        ctx = self.context(cfg, paths_yx)
        pre = json.dumps({s: c["preprocess"] for s, c in cfgs.items()}, sort_keys=True)
        key = (tuple(roi[j] for j in ("t0", "t1", "y0", "y1", "x0", "x1")), k, pre)
        with self._lock:
            scores = self._remember(self._scores, key, lambda: s2_outlines.score_maps(frame, cfgs, steps=True), MAX_SCORES)
        args = (cfgs, ctx["ignore_mask"], ctx["gb_dist"], ctx["bg_mean"], d["bright_min_gl"], d["reliable_min_gl"])
        real = s2_outlines.detect_scores(scores, *args)
        mir = s2_outlines.detect_scores(scores, *args, polarity=-1) if mirror else None
        return PreviewResult(k, frame, scores, real, mir, ctx, cfgs)
