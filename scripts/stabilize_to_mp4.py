"""Stabilize the January 2017 "Open release in situ" screen-capture mp4s: cut the part of the image that is in view in every frame
out of each frame, following the drift, and write that as .mp4.

    python scripts/stabilize_to_mp4.py                    # every .mp4 in the folder
    python scripts/stabilize_to_mp4.py --only "02_0-6.4K" # videos whose file name contains the text
    python scripts/stabilize_to_mp4.py --max-frames 300 --out ~/stab_pilot   # a trial on the first 300 frames

Input:  C:\\Users\\<user>\\Downloads\\Open release in situ\\converted(2)\\*.mp4   (never modified)
Output: data/processed/stabilized_mp4/<name>_stabilized.mp4  (H.264, same frame rate and frame count, smaller frames) and
        <name>_shifts.csv. That is \\\\wsl$\\Ubuntu\\home\\<user>\\defect-tracking\\data\\processed\\stabilized_mp4 from Windows. Not written
        to C: because the WSL virtual disk lives there and C: was nearly full; copy the folder over when there is room.

Every source frame is a 1464 x 1463 TEM image above a separator line and a strip of the acquisition software (date and time,
counts, fluence, temperature, sample name), with a burned-in scale bar and caption over the lower left of the image. The
specimen drifts in the field of view. The output is the window of the image that stays in view in every frame, cut from each
frame at the offset that follows the drift:
  - Only the offset moves. The pixels are the source pixels, copied: no resampling, no interpolation, no mirror fill, nothing
    drawn or pasted, so nothing is distorted. The offset is a whole number of pixels, so a feature sits within half a pixel of
    where it should (the registration itself is good to about that much, see `<name>_shifts.csv`).
  - The window is the same size and in the same place in every frame: something that does not move stays on the same pixel.
  - The window ends above the top of the scale bar in every frame, so the bar, the caption and the strip never appear in it.
    The scale is unchanged (one output pixel is one source pixel); the sidecar has the bar's length in pixels.
Registration uses the image rows above the bar (a static overlay would make it lock to zero shift) and is
defects.stabilize.sequential_checked (each frame onto the previous trusted frame; see its docstring for why the default
fixed-reference mode fails on this footage). The shifts are estimated first, for the whole video, since the window depends on
how far the specimen goes; then the frames are read again and cropped. Videos are registered in chunks of --chunk frames so the
decoded copy on disk stays small; chunks share their boundary frame, so the trajectory is continuous.
`<name>_shifts.csv` has, per frame, the shift (dy, dx), whether registration failed (the shift is then interpolated), the
correlation after the shift, and `crop_y0`, `crop_x0`: where in the source frame the output frame was cut from.
A video whose drift leaves less than --min-valid of the image in view in every frame is refused (nothing is written).
"""

import argparse
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

from defects import io, memory, stabilize

SRC = Path("/mnt/c/Users/<user>/Downloads/Open release in situ/converted(2)")      # set <user> to your Windows user name
DST = io.REPO_ROOT / "data" / "processed" / "stabilized_mp4"     # inside WSL; see the note at the end of the docstring
FRAME = (1580, 1464)            # (height, width) of every frame of these videos
EST_ROWS = 1250                 # registration reads the image rows above this (the scale bar starts at row 1258)
BAR_BOX = (1245, 1395, 60, 540)  # (y0, y1, x0, x1) where the scale bar and caption are looked for
WHITE, GROW = 225, 4            # a bar pixel is at least this bright in every sampled frame; the mask is grown by GROW px
MIN_VALID = 0.15                # refuse a video whose drift leaves less than this share of the image in view in every frame
PARAMS = {"estimator": "xcorr", "upsample_factor": 20, "min_ncc": 0.6, "snap_px": 0.1, "snap_ncc": 0.99}


def start_ffmpeg(w: int, h: int, fps: float, out: Path, crf: int):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}",
           "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-f", "mp4", str(out)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def find_bar(src: Path, n_frames: int, samples: int = 40) -> dict:
    """The burned-in scale bar and caption: the pixels of BAR_BOX that are white in all of `samples` frames spread over the
    video, grown by GROW px (anti-aliasing and codec ringing around the strokes). Returns its top row and bounding box."""
    y0, y1, x0, x1 = BAR_BOX
    lowest = np.full((y1 - y0, x1 - x0), 255, np.uint8)
    cap = cv2.VideoCapture(str(src))
    used = 0
    for i in np.linspace(0, n_frames - 1, samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:                                          # seeking to the last frames can fail; the others cover the video
            continue
        lowest = np.minimum(lowest, fr[y0:y1, x0:x1].min(axis=2))
        used += 1
    cap.release()
    if used < samples // 2:
        raise RuntimeError(f"only {used} of {samples} sample frames could be read from {src.name}")
    core = lowest >= WHITE
    if core.sum() < 300:
        raise RuntimeError(f"no scale bar found in {src.name} ({int(core.sum())} static white pixels in {BAR_BOX})")
    ys, xs = np.nonzero(core)
    return {"top": int(y0 + ys.min()) - GROW, "left": int(x0 + xs.min()), "right": int(x0 + xs.max()), "length_px": int(xs.max() - xs.min() + 1)}


def window(shifts: np.ndarray, bar_top: int) -> tuple[int, int, int, int]:
    """(r0, r1, c0, c1): rows and columns, in the coordinates of frame 0, that show source pixels in every frame and stay above
    the scale bar. Frame t is the source moved by round(shifts[t]), so output pixel (r, c) of frame t is source pixel
    (r - dy_t, c - dx_t). Sizes are made even (H.264). Zero size when the shifts leave nothing in common."""
    s = np.rint(shifts).astype(int)
    r0, r1 = int(s[:, 0].max()), bar_top + int(s[:, 0].min())
    c0, c1 = int(s[:, 1].max()), FRAME[1] + int(s[:, 1].min())
    if r1 <= r0 or c1 <= c0:
        return 0, 0, 0, 0
    return r0, r1 - (r1 - r0) % 2, c0, c1 - (c1 - c0) % 2


def share(win: tuple[int, int, int, int], bar_top: int) -> float:
    """The window as a share of the image above the bar."""
    r0, r1, c0, c1 = win
    return (r1 - r0) * (c1 - c0) / (bar_top * FRAME[1])


def register(src: Path, n_src: int, workers: int, chunk: int, work: Path, bar_top: int, min_valid: float, t0: float) -> pd.DataFrame:
    """Shifts of every frame onto frame 0 (`sequential_checked`). Chunked, so the decoded uint8 copy never exceeds `chunk` frames
    on disk. Chunk k+1 starts at the last trusted frame of chunk k (that frame is frame 0 of chunk k+1, so its shift is the
    offset that carries the trajectory across)."""
    name = src.stem
    decoded = work / f"{name.replace(' ', '_')}.npy"
    cols = {"frame": [], "dy": [], "dx": [], "was_outlier": [], "ncc_after": []}
    start, offset, n_done = 0, np.zeros(2), 0
    while n_done < n_src:
        stop = min(start + chunk, n_src)
        print(f"[{name}] frames {start}-{stop} of {n_src}: decode and register ({(time.time() - t0) / 60:.1f} min so far)", flush=True)
        io.decode_video_to_npy(src, decoded, frames=[start, stop], crop=[0, EST_ROWS, 0, FRAME[1]])
        raw = io.open_stack(decoded)
        est = stabilize.estimate_shifts(raw, reference_mode="sequential_checked", workers=workers, **PARAMS)
        g = est["shifts"] + offset
        if stop >= n_src:
            cut = len(raw)                                  # last chunk: keep everything
        else:
            good = np.flatnonzero(~est["outliers"])
            cut = int(good[-1]) if good[-1] > 0 else len(raw) - 1
        so_far = np.vstack([np.column_stack([cols["dy"], cols["dx"]]), g])
        kept = share(window(so_far, bar_top), bar_top)
        del raw
        decoded.unlink()
        Path(str(decoded) + ".json").unlink(missing_ok=True)
        if kept < min_valid:                                # one window cannot follow this video: do not write a wrong one
            raise RuntimeError(f"the drift ({np.ptp(g[:, 0]):.0f} px vertical, {np.ptp(g[:, 1]):.0f} px horizontal up to frame {stop}) leaves "
                               f"{100 * kept:.0f}% of the image in view in every frame (limit {100 * min_valid:.0f}%, --min-valid); "
                               f"no stabilized video written")
        cols["frame"] += list(range(start, start + cut))
        cols["dy"] += list(g[:cut, 0]); cols["dx"] += list(g[:cut, 1])
        cols["was_outlier"] += list(est["outliers"][:cut]); cols["ncc_after"] += list(est["ncc_after"][:cut])
        n_done += cut
        if cut < len(g):
            offset, start = g[cut], start + cut
    return pd.DataFrame(cols)


def write_crop(src: Path, shifts: np.ndarray, win: tuple[int, int, int, int], fps: float, crf: int, part: Path) -> None:
    """Read the video again and write, for each frame, the window at the source offset that follows the drift."""
    r0, r1, c0, c1 = win
    s = np.rint(shifts).astype(int)
    h, w = r1 - r0, c1 - c0
    proc = start_ffmpeg(w, h, fps, part, crf)
    cap = cv2.VideoCapture(str(src))
    for t in range(len(s)):
        ok, fr = cap.read()
        if not ok:
            proc.kill()
            raise RuntimeError(f"source ended at frame {t}")
        y, x = r0 - s[t, 0], c0 - s[t, 1]
        proc.stdin.write(cv2.cvtColor(fr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).tobytes())
    cap.release()
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def do_one(src: Path, out_dir: Path, workers: int, crf: int, chunk: int, work: Path, max_frames: int | None, min_valid: float) -> dict:
    name = src.stem
    cap = cv2.VideoCapture(str(src))
    fps, n_src = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    cap.release()
    if size != FRAME:
        raise RuntimeError(f"{name} is {size[1]}x{size[0]}, this script is for {FRAME[1]}x{FRAME[0]} frames")
    if max_frames:
        n_src = min(n_src, max_frames)
    final = out_dir / f"{name}_stabilized.mp4"
    part = Path(str(final) + ".partial")
    t0 = time.time()
    bar = find_bar(src, n_src)
    print(f"[{name}] scale bar and caption: top row {bar['top']}, bar {bar['length_px']} px long; the window stays above it", flush=True)
    df = register(src, n_src, workers, chunk, work, bar["top"], min_valid, t0)
    shifts = df[["dy", "dx"]].to_numpy()
    win = window(shifts, bar["top"])
    r0, r1, c0, c1 = win
    print(f"[{name}] window rows {r0}-{r1}, cols {c0}-{c1}: {c1 - c0} x {r1 - r0} px, {100 * share(win, bar['top']):.0f}% of the image above the bar; "
          f"writing ({(time.time() - t0) / 60:.1f} min so far)", flush=True)
    write_crop(src, shifts, win, fps, crf, part)
    cap = cv2.VideoCapture(str(part))                       # the container is mp4 even under the .partial name
    n_out = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert len(df) == n_src == n_out, (len(df), n_src, n_out)
    part.replace(final)
    s = np.rint(shifts).astype(int)
    df["crop_y0"], df["crop_x0"] = r0 - s[:, 0], c0 - s[:, 1]
    csv = out_dir / f"{name}_shifts.csv"
    df.to_csv(csv, index=False)
    io.write_sidecar(csv, {"method": "sequential_checked", "registration_rows": [0, EST_ROWS], "window_rows_cols_in_frame0": list(win),
                           "output_size_wh": [c1 - c0, r1 - r0], "shifts_rounded_to_whole_px": True, "scale_bar": bar,
                           "bar_box": BAR_BOX, "bar_white": WHITE, "bar_grow_px": GROW, "chunk": chunk, "crf": crf, **PARAMS}, [src])
    row = {"video": name, "frames": n_src, "failed_frames": int(df["was_outlier"].sum()), "fps": round(fps, 2),
           "drift_dy_px": f"{shifts[:, 0].min():.0f} .. {shifts[:, 0].max():.0f}", "drift_dx_px": f"{shifts[:, 1].min():.0f} .. {shifts[:, 1].max():.0f}",
           "output_px": f"{c1 - c0} x {r1 - r0}", "in_view_%": round(100 * share(win, bar["top"])), "size_MB": round(final.stat().st_size / 2**20),
           "minutes": round((time.time() - t0) / 60, 1)}
    print(f"[{name}] done: {row}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(SRC), help="folder with the input .mp4 files")
    ap.add_argument("--only", help="only videos whose file name contains this text")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=3000, help="frames decoded to disk at a time")
    ap.add_argument("--out", default=str(DST), help="output folder")
    ap.add_argument("--crf", type=int, default=18, help="x264 quality, lower is better (18 is visually lossless)")
    ap.add_argument("--min-valid", type=float, default=MIN_VALID, help="smallest share of the image that must stay in view in every frame")
    ap.add_argument("--max-frames", type=int, help="only the first N frames of each video (a trial run: use it with another --out)")
    args = ap.parse_args()

    work = io.data_dir(io.load_config(), "interim", "mp4_work")
    work.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.src).glob("*.mp4"), key=lambda p: p.stat().st_size)
    rows, failed = [], []
    with memory.MemoryGuard(2.0, label="stabilize_to_mp4"):
        for src in files:
            if args.only and args.only not in src.name:
                continue
            if (out_dir / f"{src.stem}_stabilized.mp4").exists():
                print(f"[{src.stem}] already done, skipping", flush=True)
                continue
            try:
                rows.append(do_one(src, out_dir, args.workers, args.crf, args.chunk, work, args.max_frames, args.min_valid))
            except Exception as e:                      # keep going with the other videos
                failed.append(src.name)
                print(f"[{src.stem}] FAILED: {e!r}", flush=True)
    print("\nfailed:", failed or "none", flush=True)
    if rows:
        print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
