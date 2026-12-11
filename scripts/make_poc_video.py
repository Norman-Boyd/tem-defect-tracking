"""Overlay video of the POC tracks (Checkpoint A): the ROI with every outline coloured by track, tails, and the events.

    python scripts/make_poc_video.py [--config configs/poc.yaml] [--scale N] [--fps 10] [--tail 10] [--crop Y0 Y1 X0 X1]

Writes figures/poc_S3_tracks.avi (MJPG; *.avi is git-ignored) and a sidecar, and one frame (--still, default 100) as poc_S3_frame.png in the
folder of the video (--out moves both).
--crop Y0 Y1 X0 X1 makes the same video of a window (ROI pixels, half-open) instead of the whole ROI: figures/poc_S3_tracks_zoom.avi, no
still. Everything is drawn exactly as in the full video (same track colours, tails that may come from outside the window, rings for
the events whose position is in or just outside the window); the header counts the regions whose centroid is in the window. The
upscaling defaults to the integer that makes the longer side about 1000 px (2 for the full ROI). For each frame: the stabilized ROI frame with a fixed
grey range, the outline of every kept region coloured by its track (tracks that span at least features.min_len frames get a
colour of their own, shorter ones are grey), a tail of the last --tail centroids of each track, and a ring at each accepted
merge (green) and split (red) for 10 frames after it; the colour is the only marker. The header shows the ROI frame index and the source frame.
Frames are streamed one at a time from the zarr stacks.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.segmentation import find_boundaries

from defects import io
from defects.poc import common, overlay

SHORT_COLOUR = overlay.SHORT_RGB[::-1]                              # the palette is RGB (defects.poc.overlay); OpenCV wants BGR
MERGE_COLOUR, SPLIT_COLOUR = overlay.MERGE_RGB[::-1], overlay.SPLIT_RGB[::-1]
EVENT_FRAMES = overlay.EVENT_FRAMES


def track_colour(track_id: int) -> tuple[int, int, int]:
    """BGR colour for a track id: hue steps by the golden ratio so neighbouring ids look different."""
    return overlay.track_rgb(track_id)[::-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/poc.yaml")
    ap.add_argument("--scale", type=int, default=None, help="integer upscaling of the output (default: longer side about 1000 px)")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("Y0", "Y1", "X0", "X1"), default=None, help="window in ROI pixels")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--tail", type=int, default=10, help="frames of tail")
    ap.add_argument("--out", default=None)
    ap.add_argument("--still", type=int, default=100, help="ROI frame to also save as figures/poc_S3_frame.png (the report's S3 example)")
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    s0, s2, s3 = (common.stage_dir(cfg, s) for s in ("S0", "S2", "S3"))
    stack, labels = io.open_stack(s0 / "stack.zarr"), io.open_stack(s2 / "labels.zarr")
    nodes = pd.read_parquet(s3 / "nodes.parquet")
    events = pd.read_parquet(s3 / "events.parquet")
    events = events[events["accepted"]] if len(events) else events
    n, h, w = stack.shape
    t0 = cfg["roi"]["t0"]
    default = "poc_S3_tracks_zoom.avi" if args.crop else "poc_S3_tracks.avi"
    out = io.REPO_ROOT / "figures" / default if args.out is None else Path(args.out)
    still = out.parent / "poc_S3_frame.png"                               # next to the video: another run's --out never touches figures/
    out.parent.mkdir(parents=True, exist_ok=True)
    y0, y1, x0, x1 = args.crop if args.crop else (0, h, 0, w)
    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
        raise SystemExit(f"--crop {y0} {y1} {x0} {x1} is not inside the {h}x{w} ROI")
    ch, cw = y1 - y0, x1 - x0
    win = (slice(y0, y1), slice(x0, x1))
    sc = args.scale or max(1, round(1000 / max(ch, cw)))

    span = nodes.groupby("track_id")["frame"].agg(lambda f: f.max() - f.min() + 1)
    long_tracks = set(span.index[span >= cfg["features"]["min_len"]])
    colour = {int(t): (track_colour(int(t)) if t in long_tracks else SHORT_COLOUR) for t in span.index}
    nodes = nodes.sort_values(["track_id", "frame"])
    per_track = {int(t): g[["frame", "y", "x"]].to_numpy() for t, g in nodes.groupby("track_id")}
    by_frame = {int(f): g for f, g in nodes.groupby("frame")}
    lo, hi = np.percentile(np.asarray(stack[0]), [1, 99])

    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), args.fps, (cw * sc, ch * sc), isColor=True)
    if not vw.isOpened():
        raise SystemExit(f"cannot open a video writer for {out}")
    for t in range(n):
        g8 = np.clip((np.asarray(stack[t], np.float32)[win] - lo) / (hi - lo), 0, 1)
        img = cv2.cvtColor(cv2.resize((g8 * 255).astype(np.uint8), (cw * sc, ch * sc), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        lab = np.asarray(labels[t])
        d = by_frame.get(t)
        if d is not None and lab.max() > 0:
            lut = np.zeros((int(lab.max()) + 1, 3), np.uint8)
            for label, tid in zip(d["label"], d["track_id"]):
                lut[int(label)] = colour[int(tid)]
            big = lab[win].repeat(sc, 0).repeat(sc, 1)
            edge = find_boundaries(big, mode="inner")
            img[edge] = lut[big[edge]]
            for tid in d["track_id"]:                                         # tails
                pts = per_track[int(tid)]
                sel = pts[(pts[:, 0] >= t - args.tail) & (pts[:, 0] <= t)]
                if len(sel) >= 2:
                    xy = np.round((sel[:, [2, 1]] - [x0, y0]) * sc + sc / 2).astype(np.int32)
                    cv2.polylines(img, [xy.reshape(-1, 1, 2)], False, tuple(int(c) for c in colour[int(tid)]), 1, cv2.LINE_AA)
        for e in events.itertuples():
            ring = 6 + 1                                                      # ring radius in ROI px, as drawn below
            if 0 <= t - e.frame < EVENT_FRAMES and y0 - ring <= e.y < y1 + ring and x0 - ring <= e.x < x1 + ring:
                col = MERGE_COLOUR if e.type == "merge" else SPLIT_COLOUR
                centre = (int(round((e.x - x0) * sc)), int(round((e.y - y0) * sc)))
                cv2.circle(img, centre, 6 * sc + 2, col, 2, cv2.LINE_AA)
        n_here = 0 if d is None else int(((d["y"] >= y0) & (d["y"] < y1) & (d["x"] >= x0) & (d["x"] < x1)).sum())
        header = f"frame {t}  (source {t0 + t})   {n_here} regions"
        cv2.putText(img, header, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 5, cv2.LINE_AA)          # dark outline: readable on white
        cv2.putText(img, header, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(img)
        if t == args.still and not args.crop:
            cv2.imwrite(str(still), img)
    vw.release()
    io.write_sidecar(out, {"scale": sc, "fps": args.fps, "tail": args.tail, "event_frames": EVENT_FRAMES, "min_len": cfg["features"]["min_len"],
                           "crop": args.crop},
                     [s0 / "stack.zarr", s2 / "labels.zarr", s3 / "nodes.parquet", s3 / "events.parquet"],
                     extra={"n_frames": n, "n_long_tracks": len(long_tracks), "n_tracks": len(span), "n_accepted_events": int(len(events))})
    if still.exists() and not args.crop:
        io.write_sidecar(still, {"frame": args.still, "scale": sc, "tail": args.tail}, [s2 / "labels.zarr", s3 / "nodes.parquet", s3 / "events.parquet"])
    print(f"wrote {out} ({n} frames, {cw * sc}x{ch * sc}, {out.stat().st_size / 2**20:.1f} MiB); {len(long_tracks)} coloured tracks "
          f"of {len(span)}, {len(events)} accepted events")


if __name__ == "__main__":
    main()
