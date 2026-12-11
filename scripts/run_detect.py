"""Stage 1b (M2): detect and segment defects in the preprocessed stack.

    python scripts/run_detect.py                    # whole clip, parameters from configs/default.yaml
    python scripts/run_detect.py --frames 0 200     # half-open frame range, written to its own folder

Reads  data/interim/pre/<id>.zarr                 z (noise sigma), defects positive          (run_preprocess.py)
       data/interim/stabilized/<id>.tif           only to sample the smooth background in gray levels (bg_gl)
Writes data/interim/detect/<id>/labels.zarr       T×H×W uint32, kept regions, 0 = background
       data/interim/detect/<id>/rejected.zarr     T×H×W uint32, regions removed by the artifact filters
       data/interim/detect/<id>/detections.parquet  one row per region (kept and rejected), see below
each with a .json sidecar. Labels are unique per frame across both arrays, so a table `label` names exactly one
region in exactly one of them. Table columns: frame, label, y, x, area, depth, eq_diam, eccentricity,
orientation, major, minor, elongation, mean_int, bbox_y0, bbox_x0, bbox_y1, bbox_x1, n_seeds, seed_sigma,
reject_reason ("" = kept), kept, bg_gl.

Frames are streamed (one z frame per worker at a time); a MemoryGuard interrupts the run if system MemAvailable
falls below `memory.min_available_gib`.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from defects import detect, filters, io, memory, parallel, preprocess as pp

_RAW = None     # stabilized stack, set before the pool forks so workers inherit the memmap
_CFG = None
_VALID = None


def _job(item):
    i, z = item
    bg = ndi.gaussian_filter(np.asarray(_RAW[i], np.float32), _CFG["preprocess"]["bg_sigma_px"])
    r = detect.detect_frame(z, _CFG, _VALID, bg)
    r["table"].insert(0, "frame", i)
    return i, r["kept"], r["rejected"], r["table"], r["n_seeds"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--frames", type=int, nargs=2, metavar=("START", "END"), default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    global _RAW, _CFG, _VALID
    cfg = io.load_config(args.config)
    vid = cfg["dev_clip"]["id"]
    zpath = io.data_dir(cfg, "interim", "pre", f"{vid}.zarr")
    tif = io.data_dir(cfg, "interim", "stabilized", f"{vid}.tif")
    valid_yx = json.loads(Path(str(tif) + ".json").read_text())["stabilization"]["valid_region"]["yx_slice"]
    z, raw = io.open_stack(zpath), io.open_stack(tif)
    n_all = z.shape[0]
    start, stop = (0, n_all) if args.frames is None else args.frames
    stop = min(stop, n_all)
    n = stop - start
    out_dir = io.data_dir(cfg, "interim", "detect", vid if args.frames is None else f"{vid}_{start}_{stop}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _RAW, _CFG, _VALID = raw, cfg, pp.valid_slices(valid_yx)
    workers = args.workers or parallel.default_workers()
    dcfg = {k: cfg[k] for k in ("detect", "segment", "filters")} | {"bg_sigma_px": cfg["preprocess"]["bg_sigma_px"]}
    print(f"z {zpath.name}: shape {z.shape}; frames [{start}, {stop}); valid region {valid_yx}\n{dcfg}")
    print("$ free -h\n" + memory.free_h() + "\n")

    paths = {"kept": out_dir / "labels.zarr", "rejected": out_dir / "rejected.zarr"}
    parts = {k: Path(str(p) + ".partial") for k, p in paths.items()}
    for p in parts.values():
        if p.exists():
            shutil.rmtree(p)
    tables, n_seeds = [], []
    t0 = time.time()
    with memory.MemoryGuard(cfg["memory"]["min_available_gib"], label="M2") as guard:
        arrays = {k: io.create_zarr(p, (n, *z.shape[1:]), np.uint32) for k, p in parts.items()}
        jobs = ((i, np.asarray(z[i], np.float32)) for i in range(start, stop))
        for i, kept, rej, tab, ns in parallel.pmap(_job, jobs, workers, chunksize=1, window=4 * workers):
            arrays["kept"][i - start], arrays["rejected"][i - start] = kept, rej
            tables.append(tab)
            n_seeds.append(ns)
            k = i - start + 1
            if k % 200 == 0 or k == n:
                el = time.time() - t0
                print(f"  {k}/{n} frames, {el:.0f}s elapsed, ~{el / k * (n - k):.0f}s left, "
                      f"MemAvailable {memory.meminfo()['available']:.1f} GiB", flush=True)
        del arrays
        for k in paths:
            os.replace(parts[k], paths[k])
    secs = time.time() - t0

    det = pd.concat(tables, ignore_index=True)
    pq = out_dir / "detections.parquet"
    det.to_parquet(pq, index=False)
    kept = det[det["kept"]]
    per_frame = kept.groupby("frame").size().reindex(range(start, stop), fill_value=0)
    summary = {
        "frames": [start, stop], "n_regions": len(det), "n_kept": int(len(kept)), "n_rejected": int(len(det) - len(kept)),
        "kept_per_frame": {"min": int(per_frame.min()), "median": float(per_frame.median()), "max": int(per_frame.max())},
        "reject_reason_counts": filters.reason_counts(det), "candidate_seeds_per_frame_median": float(np.median(n_seeds)),
        "regions_with_merged_seeds": int((det["n_seeds"] > 1).sum()),
        "seconds": secs, "seconds_per_frame": secs / n, "workers": workers,
        "memory": {"min_available_gib": guard.min_available_gib, "peak_pressure_gib": guard.peak_used_gib,
                   "guard_floor_gib": guard.floor, "peak_rss_main_process_mib": memory.peak_rss_mib()},
    }
    for p in (*paths.values(), pq):
        io.write_sidecar(p, dcfg, [zpath, tif], extra={"detect": summary})
    print(f"\ndone: {secs:.0f}s ({secs / n * 1000:.0f} ms/frame wall, {workers} workers)")
    print(f"regions {len(det)} (kept {len(kept)}, rejected {len(det) - len(kept)}); kept per frame min/median/max "
          f"{summary['kept_per_frame']['min']}/{summary['kept_per_frame']['median']:.0f}/{summary['kept_per_frame']['max']}")
    print(f"reject reasons (a region can have several): {summary['reject_reason_counts']}")
    print(guard.summary())


if __name__ == "__main__":
    main()
