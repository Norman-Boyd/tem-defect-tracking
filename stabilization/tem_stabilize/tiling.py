"""Split a video into a grid of small crops, each rendered as its own video
spanning every frame -- useful for scanning a large field of view for
residual jitter/artifacts one small region at a time, since a few tenths of a
pixel of wobble that's invisible across a 1024x1024 frame is obvious when
that same region fills a 100x100 crop."""

from pathlib import Path

import numpy as np

from . import io_utils


def tile_bounds(h: int, w: int, grid: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = grid
    ys = np.linspace(0, h, gy + 1).astype(int)
    xs = np.linspace(0, w, gx + 1).astype(int)
    return ys, xs


def write_tile_videos(
    frames: np.ndarray,
    grid: tuple[int, int],
    outdir: str,
    fps: float,
    prefix: str = "tile",
) -> list[str]:
    """Write one small video per grid cell to outdir/{prefix}_r{row}_c{col}.mp4.

    Cell boundaries are computed with linspace so every pixel is covered
    exactly once even when the frame size doesn't divide evenly by the grid.
    Returns the list of written file paths."""
    n, h, w = frames.shape
    gy, gx = grid
    ys, xs = tile_bounds(h, w, grid)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    written = []
    for r in range(gy):
        for c in range(gx):
            y0, y1 = ys[r], ys[r + 1]
            x0, x1 = xs[c], xs[c + 1]
            crop = frames[:, y0:y1, x0:x1]
            path = outdir / f"{prefix}_r{r:02d}_c{c:02d}.mp4"
            io_utils.write_video(str(path), crop, fps)
            written.append(str(path))
    return written
