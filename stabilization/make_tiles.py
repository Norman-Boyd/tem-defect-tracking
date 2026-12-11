"""Split an already-stabilized video into a grid of small crop videos, one per
cell, each spanning every frame. For applying tiling to a video you already
produced with stabilize.py, without re-running registration.

Usage:
    python make_tiles.py --input results/stabilized_rigid.mp4 --outdir results/tiles_rigid --grid 10x10
"""

import argparse

from tem_stabilize import io_utils, tiling


def parse_grid(s: str) -> tuple[int, int]:
    gy, gx = (int(v) for v in s.lower().split("x"))
    return gy, gx


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Path to an already-stabilized video.")
    parser.add_argument("--outdir", required=True, help="Directory to write tile videos into.")
    parser.add_argument("--grid", type=parse_grid, required=True, help="ROWSxCOLS, e.g. 10x10 for 100 tiles.")
    args = parser.parse_args()

    print(f"Loading {args.input} ...")
    frames, fps = io_utils.read_video(args.input)
    n, h, w = frames.shape
    print(f"Loaded {n} frames at {w}x{h}, {fps:.2f} fps.")

    gy, gx = args.grid
    print(f"Writing {gy*gx} tile videos ({gy}x{gx} grid, ~{w//gx}x{h//gy}px each)...")
    written = tiling.write_tile_videos(frames, args.grid, args.outdir, fps)
    print(f"Wrote {len(written)} files to {args.outdir}/")


if __name__ == "__main__":
    main()
