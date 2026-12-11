"""Stage 0: load the dev clip, stabilize it, write the stabilized-stack contract and a residual report.

    python scripts/run_stabilize.py --probe     # file size, container header, free memory; then decode only
                                                # --probe-frames (default 5) frames and report peak memory. Stops.
    python scripts/run_stabilize.py             # full run, parameters from configs/default.yaml

Memory: nothing here holds more than a few frames. The video is decoded once, frame by frame, into a uint8
.npy (data/interim/decoded/<id>.npy, restartable); shift estimation, the stabilized-TIFF writer and the
residual check read frames from memory-mapped files. A MemoryGuard interrupts the run if system MemAvailable
falls below `memory.min_available_gib` (configs/default.yaml).

Outputs (data/interim/stabilized/):
    <id>.tif                 T×H×W float32 stabilized stack
    <id>_shifts.csv          per-frame shifts applied (dy, dx), raw measured shifts, outlier flag
    <id>_residual.csv        per-frame residual shift after stabilization (consecutive, to reference)
    each with a .json sidecar (config, git commit, inputs); the .tif sidecar also holds the summary.
"""

import argparse
import json
import os
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from defects import io, memory, stabilize


def describe(stack, label: str) -> dict:
    """Shape, dtype, intensity range, mean and std, reduced chunk by chunk (never a whole-stack temporary)."""
    info = io.stack_stats(stack)
    print(f"{label}: shape (T,H,W) = {tuple(stack.shape)}, dtype {stack.dtype}, "
          f"range [{info['min']:.4g}, {info['max']:.4g}], mean {info['mean']:.2f}, std {info['std']:.2f}")
    return info


def report_source(src: Path) -> dict:
    """Print file size, container header and free memory. Reads headers only, no pixels."""
    size = src.stat().st_size
    print(f"file:   {src}\nsize:   {size:,} bytes ({size / 2**20:.1f} MiB)")
    info = io.probe_video(src)
    print(f"format: {info['container']}, codec {info['fourcc']}, {info['width']}x{info['height']}, "
          f"{info['n_frames']} frames counted from the file (header declares {info['declared_frames']}), "
          f"container fps {info['fps']:.3g}, container bit count {info.get('container_bit_count', '?')}")
    if info.get("jpeg"):
        j = info["jpeg"]
        print(f"        JPEG header of frame 0: {j['precision_bits']}-bit samples, {j['components']} component(s)")
    n, h, w = info["n_frames"], info["height"], info["width"]
    print(f"decoded size: {n * h * w / 2**30:.2f} GiB as uint8 grayscale, {n * h * w * 4 / 2**30:.2f} GiB as float32")
    print("\n$ free -h\n" + memory.free_h() + "\n")
    return info


def probe_frames(src: Path, n: int) -> None:
    """Decode the first `n` frames both ways (iter_frames and load_stack) and report peak memory."""
    rss0, peak0 = memory.rss_mib(), memory.peak_rss_mib()
    print(f"--- loader test on {n} frames ---\nbefore: RSS {rss0:.0f} MiB (imports + headers), peak RSS so far {peak0:.0f} MiB")
    tracemalloc.start()
    t0 = time.time()
    vs = io.open_stack(src)
    first = None
    for i, fr in io.iter_frames(vs, [0, n]):
        if first is None:
            first = fr.copy()
        print(f"  frame {i}: shape {fr.shape}, dtype {fr.dtype}, min {fr.min()}, max {fr.max()}, mean {fr.mean():.2f}")
    _, peak_iter = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    block = io.load_stack(src, frames=[0, n], dtype=None)
    _, peak_load = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    dt = time.time() - t0
    assert np.array_equal(block[0], first)
    print(f"load_stack(frames=[0,{n}], dtype=None): shape {block.shape}, dtype {block.dtype} "
          f"({block.nbytes / 2**20:.1f} MiB), range [{block.min()}, {block.max()}]")
    print(f"frames whose 3 decoded channels were not identical: {vs.color_frames} "
          f"(0 means the 24-bit AVI is true grayscale and channel 0 is used exactly)")
    print(f"decode time {dt:.2f}s for 2 passes of {n} frames")
    print(f"peak memory: iter_frames {peak_iter / 2**20:.1f} MiB, load_stack {peak_load / 2**20:.1f} MiB (numpy allocations); "
          f"whole-process peak RSS {memory.peak_rss_mib():.0f} MiB (was {peak0:.0f} MiB before loading); "
          f"RSS now {memory.rss_mib():.0f} MiB")


def decoded_is_current(decoded: Path, src: Path, clip: dict) -> bool:
    side = Path(str(decoded) + ".json")
    if not (decoded.exists() and side.exists()):
        return False
    d = json.loads(side.read_text())
    return (d["inputs"][0]["size_bytes"] == src.stat().st_size and d["config"]["frames"] == clip["frames"]
            and d["config"]["crop"] == clip["crop"])


def valid_region(shifts: np.ndarray, shape) -> dict:
    """Rows/cols that are never reflect-padded in any frame. ndi.shift by (dy, dx) fills |dy| rows at
    the top (dy > 0) or bottom (dy < 0), and likewise columns, with mirrored content."""
    h, w = shape
    top, bottom = max(shifts[:, 0].max(), 0), max(-shifts[:, 0].min(), 0)
    left, right = max(shifts[:, 1].max(), 0), max(-shifts[:, 1].min(), 0)
    y0, y1, x0, x1 = int(np.ceil(top)), int(h - np.ceil(bottom)), int(np.ceil(left)), int(w - np.ceil(right))
    return {"y0": y0, "y1": y1, "x0": x0, "x1": x1, "yx_slice": [y0, y1, x0, x1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--probe", action="store_true", help="print header + memory, test-load a few frames, stop")
    ap.add_argument("--probe-frames", type=int, default=5)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = io.load_config(args.config)
    clip, scfg, mcfg = cfg["dev_clip"], cfg["stabilize"], cfg["memory"]
    vid = clip["id"]
    src = Path(clip["source_path"]).expanduser()
    is_video = clip["format"] in io.VIDEO_SUFFIXES
    workers = args.workers or stabilize.default_workers()

    probe = report_source(src) if is_video else None
    if args.probe:
        probe_frames(src, args.probe_frames)
        return
    if not is_video and (clip["frames"] != "all" or clip["crop"] != "full"):
        raise NotImplementedError("frames/crop on a non-video source: convert it with a crop first")

    with memory.MemoryGuard(mcfg["min_available_gib"], label="stage 0") as guard:
        if is_video:
            decoded = io.data_dir(cfg, "interim", "decoded", f"{vid}.npy")
            if decoded_is_current(decoded, src, clip):
                print(f"decoded uint8 stack already current: {decoded}")
            else:
                print(f"decoding {src.name} frame by frame -> {decoded}")
                with memory.timed("decode"):
                    dinfo = io.decode_video_to_npy(src, decoded, frames=clip["frames"], crop=clip["crop"])
                io.write_sidecar(decoded, {"frames": clip["frames"], "crop": clip["crop"]}, [src], extra={"decode": dinfo})
                if dinfo["frames_with_nonidentical_channels"]:
                    print(f"WARNING: {dinfo['frames_with_nonidentical_channels']} frames had non-identical channels")
            raw = io.open_stack(decoded)
            if clip["frames"] == "all" and probe["declared_frames"] != raw.shape[0]:
                print(f"WARNING: container declares {probe['declared_frames']} frames, decoded {raw.shape[0]}")
        else:
            raw = io.open_stack(src)
        n_frames = raw.shape[0]
        raw_info = describe(raw, "raw clip")

        out_dir = io.data_dir(cfg, "interim", "stabilized")
        tif = out_dir / f"{vid}.tif"
        shifts_csv = out_dir / f"{vid}_shifts.csv"
        resid_csv = out_dir / f"{vid}_residual.csv"
        ref = scfg["reference"]

        if clip["already_stabilized"]:
            est = {"shifts": np.zeros((n_frames, 2)), "raw_shifts": np.zeros((n_frames, 2)),
                   "outliers": np.zeros(n_frames, bool), "reference": ref}
            print("already_stabilized: copying frames as float32, zero shifts")
        else:
            print(f"estimating shifts ({scfg['reference_mode']} reference, frame {ref}, {workers} workers) ...")
            with memory.timed("estimate shifts"):
                est = stabilize.estimate_shifts(
                    raw, reference=ref, reference_mode=scfg["reference_mode"], smooth=scfg["smooth"],
                    smooth_window=scfg["smooth_window"], upsample_factor=scfg["upsample_factor"], workers=workers,
                    **{k: scfg[k] for k in ("estimator", "min_ncc", "snap_px", "snap_ncc") if k in scfg})
            print(f"  {int(est['outliers'].sum())}/{n_frames} frames flagged as registration failures and interpolated over")
        shifts = est["shifts"]

        print(f"writing stabilized stack -> {tif}")
        out_dir.mkdir(parents=True, exist_ok=True)
        part = tif.with_name(tif.name + ".partial")      # renamed only once complete
        with memory.timed("write stabilized stack"):
            io.save_tiff_stream(part, stabilize.corrected_frames(raw, shifts, reference=est["reference"], workers=workers))
        os.replace(part, tif)

        shifts_df = pd.DataFrame({"frame": np.arange(len(shifts)), "dy": shifts[:, 0], "dx": shifts[:, 1],
                                  "raw_dy": est["raw_shifts"][:, 0], "raw_dx": est["raw_shifts"][:, 1],
                                  "was_outlier": est["outliers"]})
        if "ncc_after" in est:      # sequential_checked: correlation with the trusted reference frame after the shift
            shifts_df["ncc_after"] = est["ncc_after"]
        shifts_df.to_csv(shifts_csv, index=False)

        # Residual: measured on the stabilized file as written, not on anything held in memory.
        stab = tifffile.memmap(tif, mode="r")
        assert stab.shape == raw.shape and stab.dtype == np.float32, (stab.shape, stab.dtype)
        stab_info = describe(stab, "stabilized")
        print("measuring residual motion (independent band-passed cross-correlation) ...")
        with memory.timed("residual report"):
            rep = stabilize.residual_report(stab, reference=est["reference"], blocks=tuple(scfg["residual_blocks"]),
                                            workers=workers)
        cons, tref = rep.pop("consecutive_shifts"), rep.pop("to_reference_shifts")
        nan = np.full((1, 2), np.nan)
        rows = np.arange(len(stab))
        cons_full = np.vstack([nan, cons])
        ref_full = np.insert(tref, est["reference"], np.nan, axis=0)
        pd.DataFrame({"frame": rows, "consec_dy": cons_full[:, 0], "consec_dx": cons_full[:, 1],
                      "to_ref_dy": ref_full[:, 0], "to_ref_dx": ref_full[:, 1]}).to_csv(resid_csv, index=False)

        summary = {"method": scfg["method"], "reference_mode": scfg["reference_mode"], "reference": est["reference"],
                   "n_frames": n_frames, "n_outliers_interpolated": int(est["outliers"].sum()),
                   "shift_range_px": {"dy": [float(shifts[:, 0].min()), float(shifts[:, 0].max())],
                                      "dx": [float(shifts[:, 1].min()), float(shifts[:, 1].max())]},
                   "max_step_px": float(np.sqrt((np.diff(shifts, axis=0) ** 2).sum(1)).max()),
                   "smoothing_change_rms_px": float(np.sqrt(((shifts - est["raw_shifts"]) ** 2).sum(1)[~est["outliers"]].mean()))
                   if scfg["reference_mode"] == "fixed" else None,
                   "valid_region": valid_region(shifts, raw.shape[1:]),
                   "residual": rep, "raw": raw_info, "stabilized": stab_info}

        if "ncc_after" in est:
            q = est["ncc_after"][~est["outliers"]][1:]
            summary["ncc_after"] = {"median": float(np.nanmedian(q)), "p10": float(np.nanpercentile(q, 10)), "min": float(np.nanmin(q)),
                                    "n_exact_zero_steps": int((np.abs(np.diff(shifts, axis=0)).max(1) == 0).sum())}
        if scfg.get("cross_check") and not clip["already_stabilized"] and scfg["reference_mode"] in ("fixed", "sequential"):
            other = "sequential" if scfg["reference_mode"] == "fixed" else "fixed"
            print(f"cross-check: estimating {other}-reference trajectory ...")
            with memory.timed("cross-check"):
                o = stabilize.estimate_shifts(raw, reference=ref, reference_mode=other, smooth=scfg["smooth"],
                                              smooth_window=scfg["smooth_window"],
                                              upsample_factor=scfg["upsample_factor"], workers=workers)
            summary["cross_check"] = {"other_mode": other, **stabilize.compare_trajectories(shifts, o["shifts"])}

    summary["memory"] = {"min_available_gib": guard.min_available_gib, "peak_pressure_gib": guard.peak_used_gib,
                         "guard_floor_gib": guard.floor, "peak_rss_main_process_mib": memory.peak_rss_mib(),
                         "workers": workers}
    io.write_sidecar(tif, scfg, [src], extra={"stabilization": summary})
    io.write_sidecar(shifts_csv, scfg, [src])
    io.write_sidecar(resid_csv, scfg, [tif])

    r = summary["residual"]
    print("\n=== Stage 0 summary ===")
    print(f"frames {summary['n_frames']}, interpolated outliers {summary['n_outliers_interpolated']}")
    print(f"drift range: dy {summary['shift_range_px']['dy']}, dx {summary['shift_range_px']['dx']} px; "
          f"largest frame-to-frame step {summary['max_step_px']:.3f} px")
    print(f"valid (never reflect-padded) region [y0,y1,x0,x1]: {summary['valid_region']['yx_slice']}")
    for k in ("consecutive", "to_reference"):
        s = r[k]
        print(f"residual {k:>12}: rms {s['rms_px']:.3f}  median {s['median_px']:.3f}  p95 {s['p95_px']:.3f}  max {s['max_px']:.3f} px")
    for lag, s in r["blocks"]["by_lag"].items():
        print(f"block spread, lag {lag:>2} ({r['blocks']['grid']} grid): median {s['spread_median_px']:.3f}  p95 {s['spread_p95_px']:.3f} px")
    if "cross_check" in summary:
        c = summary["cross_check"]
        print(f"{scfg['reference_mode']} vs {c['other_mode']} trajectory: rms diff {c['rms_px']:.3f} px, max {c['max_px']:.3f} px")
    print(guard.summary())


if __name__ == "__main__":
    main()
