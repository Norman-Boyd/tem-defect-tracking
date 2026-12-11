"""Render the preprocessed stack (z, after M1) as a video, to watch the whole clip.

    python scripts/make_m1_video.py                # MJPG .avi (same codec as the source video), figures/<id>_m1_z.avi
    python scripts/make_m1_video.py --lossless     # FFV1 .avi, exact 8-bit pixels (~1.1 GB; opens in VLC, not Windows players)
    python scripts/make_m1_video.py --no-label     # without the burned-in frame counter

This is a *rendering*: z is mapped linearly from [lo, hi] sigma to 0..255 (default [-2, 6], as in the M1 montage
figures) and anything outside saturates. The data stay in data/interim/pre/<id>.zarr (float32). The default MJPG
encoder is lossy: on real z frames its mean error was 2.3 of 255 gray levels (p99 9, max 24), i.e. ~0.07 sigma
on average, up to ~0.75 sigma at sharp edges. OpenCV's built-in MJPEG quality setting is unusable (crashes or
garbles), so the quality cannot be raised; use --lossless when exact pixels matter.

Frames are streamed one at a time from the zarr; memory use is a few MiB. The playback rate defaults to the source
container's 7 fps (a playback rate, not the acquisition rate).
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np

from defects import io


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--range", nargs=2, type=float, default=[-2.0, 6.0], metavar=("LO", "HI"), help="z (sigma) mapped to black..white")
    ap.add_argument("--fps", type=float, default=7.0)
    ap.add_argument("--lossless", action="store_true")
    ap.add_argument("--no-label", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = io.load_config(args.config)
    vid = cfg["dev_clip"]["id"]
    zpath = io.data_dir(cfg, "interim", "pre", f"{vid}.zarr")
    z = io.open_stack(zpath)
    n, h, w = z.shape
    lo, hi = args.range
    out = Path(args.out) if args.out else io.REPO_ROOT / "figures" / f"{vid}_m1_z{'_lossless' if args.lossless else ''}.avi"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial" + out.suffix)     # OpenCV picks the container from the extension
    fourcc = "FFV1" if args.lossless else "MJPG"
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*fourcc), args.fps, (w, h), [cv2.VIDEOWRITER_PROP_IS_COLOR, 0])
    if not wr.isOpened():
        raise RuntimeError(f"could not open a {fourcc} writer for {tmp}")
    print(f"{n} frames of {h}x{w} -> {out} ({fourcc}, {args.fps:g} fps, z [{lo:g}, {hi:g}] -> 0..255)")
    t0, scale = time.time(), 255.0 / (hi - lo)
    try:
        for i, f in io.iter_frames(z):
            img = np.clip((f - lo) * scale + 0.5, 0, 255).astype(np.uint8)
            if not args.no_label:
                txt = f"frame {i}"
                cv2.putText(img, txt, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 5, cv2.LINE_AA)    # dark outline
                cv2.putText(img, txt, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2, cv2.LINE_AA)
            wr.write(img)
            if (i + 1) % 400 == 0 or i + 1 == n:
                print(f"  {i + 1}/{n} frames, {time.time() - t0:.0f}s", flush=True)
        wr.release()
        os.replace(tmp, out)
    except BaseException:
        wr.release()
        tmp.unlink(missing_ok=True)
        raise
    io.write_sidecar(out, {"z_range_sigma": [lo, hi], "fps": args.fps, "codec": fourcc, "frame_label": not args.no_label,
                           "preprocess": cfg["preprocess"]}, [zpath],
                     extra={"note": "rendering of z for viewing, not data; MJPG is lossy, FFV1 is exact 8-bit"})
    print(f"done: {out.stat().st_size / 2**20:.0f} MiB in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
