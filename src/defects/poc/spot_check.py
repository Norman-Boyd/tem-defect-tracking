"""POC spot check (POC_PLAN.md): a rough grade of the tracker. Sampling, clips and counting; the viewer is scripts/spot_check.py.

There is no ground truth, so 30 random track segments are played as short clips with their outlines and a person marks each
one: good (the right defect, the outline roughly right, no ID swap), outline wrong, ID swap (the track jumps to another
defect or the track follows two defects), or not a defect. The counts are the POC's only accuracy number. The tracker is
expected to be bad here; this is the baseline later work improves.

A segment is an S3 track (a chain of link / gap edges; merges and splits start new ones). Only tracks that span at least
`features.min_len` frames are sampled, because shorter ones are grey in the overlay and not what the plan calls a segment.

Files in data/poc/<id>/S3_tracks/:
    spot_check_sample.csv   the frozen sample: track_id, first_frame, last_frame, n_detections, span
    spot_check.csv          the verdicts: the sample columns plus verdict (see VERDICTS)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VERDICTS = {"1": "good", "2": "outline_wrong", "3": "id_swap", "4": "not_a_defect"}
SAMPLE_COLUMNS = ["track_id", "first_frame", "last_frame", "n_detections", "span"]


def sample_segments(nodes: pd.DataFrame, min_len: int, n: int = 30, seed: int = 0) -> pd.DataFrame:
    """`n` tracks chosen at random (fixed seed) among those spanning at least `min_len` frames, in random order. Fewer if
    there are fewer to choose from."""
    g = nodes.groupby("track_id")["frame"]
    seg = pd.DataFrame({"first_frame": g.min(), "last_frame": g.max(), "n_detections": g.size()})
    seg["span"] = seg["last_frame"] - seg["first_frame"] + 1
    seg = seg[seg["span"] >= min_len].reset_index()
    pick = np.random.default_rng(seed).permutation(len(seg))[:n]
    return seg.iloc[pick].reset_index(drop=True)[SAMPLE_COLUMNS]


def build_clip(stack, labels, nodes: pd.DataFrame, track_id: int, max_frames: int = 60, pad: int = 2, margin: int = 20,
               min_size: int = 64) -> dict:
    """The clip of one track. `stack` and `labels` are T×H×W lazy arrays (ROI gray levels, S2 label ids).

    Frames: the track's first `max_frames` frames plus `pad` frames either side (within the stack). Crop: the box around the
    track's centroids plus `margin`, at least `min_size` px each way, inside the ROI. Returns
        frames (T,), origin (y0, x0), images (T,h,w) float32, this (T,h,w) uint8 (1 where the region belongs to the track),
        others (T,h,w) uint8 (1 where any other region is), n_frames_total (frames the track spans)."""
    t_nodes = nodes[nodes["track_id"] == track_id]
    first, last = int(t_nodes["frame"].min()), int(t_nodes["frame"].max())
    n_total = stack.shape[0]
    f0, f1 = max(first - pad, 0), min(min(last, first + max_frames - 1) + pad, n_total - 1)
    frames = np.arange(f0, f1 + 1)
    shown = t_nodes[(t_nodes["frame"] >= f0) & (t_nodes["frame"] <= f1)]
    h, w = stack.shape[1:]
    y_lo, y_hi = shown["y"].min() - margin, shown["y"].max() + margin
    x_lo, x_hi = shown["x"].min() - margin, shown["x"].max() + margin
    size_y, size_x = max(int(np.ceil(y_hi - y_lo)), min_size), max(int(np.ceil(x_hi - x_lo)), min_size)
    y0 = int(np.clip(round((y_lo + y_hi) / 2 - size_y / 2), 0, max(h - size_y, 0)))
    x0 = int(np.clip(round((x_lo + x_hi) / 2 - size_x / 2), 0, max(w - size_x, 0)))
    ys, xs = slice(y0, min(y0 + size_y, h)), slice(x0, min(x0 + size_x, w))
    by_frame = {int(f): d for f, d in nodes[nodes["frame"].between(f0, f1)].groupby("frame")}
    images, this, others = [], [], []
    for f in frames:
        lab = np.asarray(labels[int(f)])[ys, xs]
        mine = by_frame[int(f)].loc[by_frame[int(f)]["track_id"] == track_id, "label"].to_numpy() if int(f) in by_frame else np.zeros(0)
        is_mine = np.isin(lab, mine) & (lab > 0)
        this.append(is_mine.astype(np.uint8))
        others.append(((lab > 0) & ~is_mine).astype(np.uint8))
        images.append(np.asarray(stack[int(f)], np.float32)[ys, xs])
    return {"frames": frames, "origin": (y0, x0), "images": np.stack(images), "this": np.stack(this), "others": np.stack(others),
            "n_frames_total": last - first + 1}


def load_verdicts(path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame(columns=[*SAMPLE_COLUMNS, "verdict"])


def record_verdict(path, row: dict, verdict: str) -> pd.DataFrame:
    """Add or replace the verdict for `row["track_id"]` and write the CSV. Returns the whole table."""
    if verdict not in VERDICTS.values():
        raise ValueError(f"verdict must be one of {sorted(VERDICTS.values())}, got {verdict!r}")
    v = load_verdicts(path)
    v = v[v["track_id"] != row["track_id"]]
    v = pd.concat([v, pd.DataFrame([{**{c: row[c] for c in SAMPLE_COLUMNS}, "verdict": verdict}])], ignore_index=True)
    v.to_csv(path, index=False)
    return v


def counts(verdicts: pd.DataFrame) -> dict:
    """Verdict counts (all four keys, zeros included) and the number marked."""
    c = verdicts["verdict"].value_counts()
    out = {k: int(c.get(k, 0)) for k in VERDICTS.values()}
    return out | {"marked": int(len(verdicts))}
