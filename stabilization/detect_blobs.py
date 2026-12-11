"""Detect blobs in a (stabilized) tile video with skimage.feature.blob_log,
and save a video with the detections overlaid as circles.

TEM defects in bright-field contrast are typically DARK on a lighter
background, but blob_log is built to find BRIGHT blobs on a dark background
-- so by default this inverts each frame before detection (--no-invert if
your footage is the other way around).

Usage:
    python detect_blobs.py --input "results/tiles_rigid/tile_r01_c04.mp4" --outdir results
    python detect_blobs.py --input tile.mp4 --outdir results --min-sigma 1 --max-sigma 10 --threshold 0.05
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import blob_log

from tem_stabilize import io_utils


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Path to a tile video (e.g. from make_tiles.py).")
    parser.add_argument("--outdir", required=True, help="Directory to write the overlay video into.")
    parser.add_argument("--output-name", default=None, help="Output filename. Default: <input stem>_blobs.mp4.")
    parser.add_argument("--min-sigma", type=float, default=1.5, help="Smallest blob scale to detect. Default: 1.5.")
    parser.add_argument("--max-sigma", type=float, default=8.0, help="Largest blob scale to detect. Default: 8.0.")
    parser.add_argument("--num-sigma", type=int, default=8, help="Number of scales to search between min/max. Default: 8.")
    parser.add_argument(
        "--threshold", type=float, default=0.06,
        help="Detection sensitivity -- lower finds more (and noisier) blobs. Default: 0.06.",
    )
    parser.add_argument("--overlap", type=float, default=0.5, help="Max allowed overlap between two detections before the weaker one is discarded. Default: 0.5.")
    parser.add_argument(
        "--no-invert", action="store_true",
        help="Don't invert before detection. Use this if your blobs are already brighter than the background.",
    )
    args = parser.parse_args()

    print(f"Loading {args.input} ...")
    frames, fps = io_utils.read_video(args.input)
    n, h, w = frames.shape
    print(f"Loaded {n} frames at {w}x{h}, {fps:.2f} fps.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name = args.output_name or (Path(args.input).stem + "_blobs.mp4")
    outpath = outdir / name

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(outpath), fourcc, fps, (w, h), isColor=True)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for: {outpath}")

    blob_counts = np.zeros(n, dtype=int)
    print(f"Detecting blobs (min_sigma={args.min_sigma}, max_sigma={args.max_sigma}, "
          f"num_sigma={args.num_sigma}, threshold={args.threshold})...")
    for i in range(n):
        gray01 = frames[i] / 255.0
        detect_on = (1.0 - gray01) if not args.no_invert else gray01
        blobs = blob_log(
            detect_on, min_sigma=args.min_sigma, max_sigma=args.max_sigma,
            num_sigma=args.num_sigma, threshold=args.threshold, overlap=args.overlap,
        )
        blob_counts[i] = len(blobs)

        frame_u8 = np.clip(frames[i], 0, 255).astype(np.uint8)
        canvas = cv2.cvtColor(frame_u8, cv2.COLOR_GRAY2BGR)
        for y, x, sigma in blobs:
            radius = max(int(round(sigma * np.sqrt(2))), 1)
            cv2.circle(canvas, (int(round(x)), int(round(y))), radius, (0, 0, 255), 1)
        writer.write(canvas)

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n} frames...")

    writer.release()
    print(f"Blobs per frame: mean {blob_counts.mean():.2f}, min {blob_counts.min()}, max {blob_counts.max()}")
    print(f"Wrote {outpath}")


if __name__ == "__main__":
    main()
