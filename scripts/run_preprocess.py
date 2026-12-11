"""Stage 1a (M1): flatten, invert and normalize the stabilized stack.

    python scripts/run_preprocess.py --compare   # the two M1 decisions, on 10 sampled frames; writes no stack
    python scripts/run_preprocess.py             # full run, parameters from configs/default.yaml `preprocess`

Reads  data/interim/stabilized/<id>.tif   (T×H×W float32, memory-mapped; written by run_stabilize.py)
Writes data/interim/pre/<id>.zarr         T×H×W float32, defects bright (inverted), background ~ 0, units of noise sigma
       data/interim/pre/<id>_framestats.csv   per-frame offsets, sigmas and tail fractions
       data/interim/pre/<id>_comparison.json  (--compare only)
each with a .json sidecar. Frames are streamed: at most a few frames are in memory at once, and a MemoryGuard
interrupts the run if system MemAvailable falls below `memory.min_available_gib`.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from defects import io, memory, parallel, preprocess as pp


def stage0_inputs(cfg):
    vid = cfg["dev_clip"]["id"]
    tif = io.data_dir(cfg, "interim", "stabilized", f"{vid}.tif")
    side = json.loads(Path(str(tif) + ".json").read_text())
    return vid, tif, side["stabilization"]["valid_region"]["yx_slice"]


def compare(cfg, stack, valid_yx, out: Path, tif: Path) -> dict:
    """Decision 1: Gaussian vs robust polynomial background (flatness in gray levels).
    Decision 2: global vs local normalization (how uniform is one sigma across the frame?)."""
    pcfg = cfg["preprocess"]
    valid = pp.valid_slices(valid_yx)
    idx = np.linspace(0, stack.shape[0] - 1, 10).round().astype(int).tolist()
    print(f"frames {idx}")
    bg = pp.compare_backgrounds(stack, idx, pcfg, valid)
    print(f"\n{'background':10s} {'global MAD sigma (gl)':>22s} {'flatness RMS (gl)':>18s} {'s/frame':>8s}")
    for r in bg:
        print(f"{r['method']:10s} {r['sigma_global_gl']:22.2f} {r['flatness_rms_gl']:18.3f} {r['seconds_per_frame']:8.2f}")
    best = min(bg, key=lambda r: r["flatness_rms_gl"])["method"]
    print(f"flattest background: {best} (config has background: {pcfg['background']})")

    variants = {"global": {"normalize": "global"}, **{f"local{b}": {"normalize": "local", "local_block_px": b} for b in (32, 64, 128)}}
    hom = {k: [] for k in variants}
    pix = []
    for t in idx:
        f = np.asarray(stack[t], np.float32)
        pix.append(pp.pixel_noise_estimate(f, valid))
        r = pp.flatten(f, pcfg)
        for k, over in variants.items():
            z, _ = pp.normalize(r, {**pcfg, **over}, valid)
            hom[k].append(pp.noise_homogeneity(z, valid))
    norm = {k: float(np.mean(v)) for k, v in hom.items()}
    print(f"\napproximate pixel noise (upper bound): {np.mean(pix):.2f} gray levels")
    print("spatial uniformity of one sigma (p90/p10 of block sigma of z, shifted grid; 1.0 = uniform):")
    for k, v in norm.items():
        print(f"  {k:9s} {v:5.2f}")
    res = {"frames": idx, "background": bg, "flattest_background": best, "pixel_noise_gl": float(np.mean(pix)),
           "noise_homogeneity_p90_over_p10": norm, "valid_region": list(valid_yx)}
    out.write_text(json.dumps(res, indent=2))
    io.write_sidecar(out, pcfg, [tif])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--compare", action="store_true", help="run the background / normalization comparison and stop")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = io.load_config(args.config)
    pcfg = cfg["preprocess"]
    vid, tif, valid_yx = stage0_inputs(cfg)
    valid = pp.valid_slices(valid_yx)
    stack = io.open_stack(tif)
    n = stack.shape[0]
    print(f"input {tif.name}: shape {stack.shape}, dtype {stack.dtype}; valid region [y0,y1,x0,x1] = {valid_yx}")
    print("$ free -h\n" + memory.free_h() + "\n")
    out_dir = io.data_dir(cfg, "interim", "pre")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        compare(cfg, stack, valid_yx, out_dir / f"{vid}_comparison.json", tif)
        return

    workers = args.workers or parallel.default_workers()
    zarr_path = out_dir / f"{vid}.zarr"
    part = out_dir / f"{vid}.zarr.partial"
    if part.exists():
        shutil.rmtree(part)
    print(f"preprocess: {pcfg}\nwriting {n} frames -> {zarr_path} ({workers} workers)")
    rows = []
    with memory.MemoryGuard(cfg["memory"]["min_available_gib"], label="M1") as guard:
        z_arr = io.create_zarr(part, stack.shape, np.float32)
        t0 = time.time()
        for i, z, info in pp.preprocess_stack(stack, pcfg, valid, workers):
            z_arr[i] = z
            zv = z[valid]
            rows.append({"frame": i, **info, "frame_mean_gl": float(stack[i][valid].mean()), "z_median": float(np.median(zv)),
                         "z_mad_sigma": pp.mad_sigma(zv), "frac_z_gt4": float((zv > 4).mean()), "frac_z_lt_m4": float((zv < -4).mean())})
            if (i + 1) % 200 == 0 or i + 1 == n:
                el = time.time() - t0
                print(f"  {i + 1}/{n} frames, {el:.0f}s elapsed, ~{el / (i + 1) * (n - i - 1):.0f}s left, MemAvailable {memory.meminfo()['available']:.1f} GiB", flush=True)
        del z_arr
        os.replace(part, zarr_path)
    secs = time.time() - t0

    stats = pd.DataFrame(rows)
    csv = out_dir / f"{vid}_framestats.csv"
    stats.to_csv(csv, index=False)
    summary = {"n_frames": n, "shape": list(stack.shape), "dtype": "float32", "units": "robust z (noise sigma)",
               "valid_region_yx": valid_yx, "seconds": secs, "seconds_per_frame": secs / n, "workers": workers,
               "per_frame_median_of": {c: float(stats[c].median()) for c in stats.columns if c != "frame"},
               "memory": {"min_available_gib": guard.min_available_gib, "peak_pressure_gib": guard.peak_used_gib,
                          "guard_floor_gib": guard.floor, "peak_rss_main_process_mib": memory.peak_rss_mib()}}
    io.write_sidecar(zarr_path, pcfg, [tif], extra={"preprocess": summary})
    io.write_sidecar(csv, pcfg, [tif])
    print(f"\ndone: {secs:.0f}s ({secs / n * 1000:.0f} ms/frame)")
    print(f"per-frame medians: z median {summary['per_frame_median_of']['z_median']:+.3f}, z MAD-sigma "
          f"{summary['per_frame_median_of']['z_mad_sigma']:.3f}, frac z>4 {summary['per_frame_median_of']['frac_z_gt4']:.4f}, "
          f"frac z<-4 {summary['per_frame_median_of']['frac_z_lt_m4']:.4f}")
    print(guard.summary())


if __name__ == "__main__":
    main()
