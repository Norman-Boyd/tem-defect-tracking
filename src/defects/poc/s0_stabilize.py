"""S0 (POC_PLAN.md): cut the ROI out of the stabilized dev clip and measure the drift left in it.

Wraps stage 0 instead of redoing it: `scripts/run_stabilize.py` (src/defects/stabilize.py) already registered the
full 1024x1024 field, which constrains the rigid shift better than a 512 px crop would. S0 reads that stack
lazily (memory-mapped), writes only the ROI frames as a chunked float32 zarr (one frame per chunk), then runs
`stabilize.residual_report` on the zarr as written.

Reads   data/interim/stabilized/<id>.tif (+ .tif.json, _shifts.csv)             (scripts/run_stabilize.py)
Writes  data/poc/<id>/S0_stabilize/stack.zarr      T×H×W float32, ROI-local pixels; frame k = source frame t0 + k
        data/poc/<id>/S0_stabilize/drift.csv       per-frame residual shift in the ROI (px), source frame index
        each with a .json sidecar; stack.zarr.json also holds the summary, including `noise_floor_px`.

`noise_floor_px` is the rms of the consecutive-frame residual shift, the quantity POC_PLAN.md calls the motion noise
floor. It is an upper bound on registration jitter (it includes the estimator's own noise and any real motion of large
features). `to_first` in drift.csv is the shift from the ROI's first frame, which is the slow-drift version of the same
thing; displacement over many frames should be compared against that, not the consecutive number.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .. import io, memory, stabilize
from . import common

BLOCK_LAGS = (1, 25)     # lags of the block-wise non-uniform-drift check (see stabilize.residual_report)


def check_roi(roi: dict, shape_thw: tuple, valid_region: dict) -> None:
    """Raise ValueError unless the ROI is a non-empty box inside the stack and inside the never-padded region
    (rows/cols that no frame's stabilizing shift filled with reflected content)."""
    n, h, w = shape_thw
    if not (0 <= roi["t0"] < roi["t1"] <= n):
        raise ValueError(f"frames [{roi['t0']}, {roi['t1']}) are not inside the {n}-frame stack")
    if not (0 <= roi["y0"] < roi["y1"] <= h and 0 <= roi["x0"] < roi["x1"] <= w):
        raise ValueError(f"ROI y [{roi['y0']}, {roi['y1']}) x [{roi['x0']}, {roi['x1']}) is not inside the {h}x{w} frame")
    v = valid_region
    if roi["y0"] < v["y0"] or roi["y1"] > v["y1"] or roi["x0"] < v["x0"] or roi["x1"] > v["x1"]:
        raise ValueError(f"ROI y [{roi['y0']}, {roi['y1']}) x [{roi['x0']}, {roi['x1']}) reaches reflect-padded pixels; "
                         f"never-padded region is y [{v['y0']}, {v['y1']}) x [{v['x0']}, {v['x1']})")


def _with_nan_row(a: np.ndarray, at: int) -> np.ndarray:
    return np.insert(a, at, np.nan, axis=0)


def run(cfg: dict, workers: int | None = None) -> dict:
    vid, roi = cfg["clip_id"], cfg["roi"]
    src = io.data_dir(cfg, "interim", "stabilized", f"{vid}.tif")
    shifts_csv = io.data_dir(cfg, "interim", "stabilized", f"{vid}_shifts.csv")
    src_side = Path(str(src) + ".json")
    for p in (src, shifts_csv, src_side):
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing; run `python scripts/run_stabilize.py` first (about 20 min)")
    stab = json.loads(src_side.read_text())["stabilization"]

    stack = io.open_stack(src)
    if stack.dtype != np.float32:
        raise TypeError(f"expected a float32 stabilized stack, got {stack.dtype}")
    check_roi(roi, stack.shape, stab["valid_region"])
    n, h, w = roi["t1"] - roi["t0"], roi["y1"] - roi["y0"], roi["x1"] - roi["x0"]
    crop = [roi["y0"], roi["y1"], roi["x0"], roi["x1"]]
    workers = workers or stabilize.default_workers()

    out_dir = common.stage_dir(cfg, "S0")
    zpath, part = out_dir / "stack.zarr", out_dir / "stack.zarr.partial"
    drift_csv = out_dir / "drift.csv"
    if part.exists():
        shutil.rmtree(part)

    with memory.MemoryGuard(cfg["memory"]["min_available_gib"], label="S0") as guard:
        print(f"S0: source frames [{roi['t0']}, {roi['t1']}), y [{roi['y0']}, {roi['y1']}), x [{roi['x0']}, {roi['x1']}) "
              f"of {src.name} -> {zpath} ({n}, {h}, {w}) float32")
        with memory.timed("write ROI stack"):
            z = io.create_zarr(part, (n, h, w), np.float32)
            for k, (_, fr) in enumerate(io.iter_frames(stack, [roi["t0"], roi["t1"]], crop=crop)):
                z[k] = fr
            del z
            if zpath.exists():
                shutil.rmtree(zpath)
            part.rename(zpath)

        written = io.open_stack(zpath)
        for k, (_, fr) in enumerate(io.iter_frames(stack, [roi["t0"], roi["t1"]], crop=crop)):
            if not np.array_equal(written[k], fr):
                shutil.rmtree(zpath)
                raise RuntimeError(f"stack.zarr frame {k} (source frame {roi['t0'] + k}) differs from the source after writing")

        print(f"measuring residual drift on the written ROI stack ({workers} workers) ...")
        with memory.timed("residual report"):
            rep = stabilize.residual_report(written, reference=0, blocks=tuple(cfg["s0"]["residual_blocks"]),
                                            block_lags=tuple(lag for lag in BLOCK_LAGS if lag < n), workers=workers)

    cons, to_first = rep.pop("consecutive_shifts"), rep.pop("to_reference_shifts")
    cons, to_first = _with_nan_row(cons, 0), _with_nan_row(to_first, 0)
    drift = pd.DataFrame({"frame": np.arange(roi["t0"], roi["t1"]),
                          "consec_dy": cons[:, 0], "consec_dx": cons[:, 1], "consec_px": np.hypot(*cons.T),
                          "to_first_dy": to_first[:, 0], "to_first_dx": to_first[:, 1], "to_first_px": np.hypot(*to_first.T)})
    drift.to_csv(drift_csv, index=False)

    shifts = pd.read_csv(shifts_csv)
    interpolated = shifts.loc[shifts["frame"].between(roi["t0"], roi["t1"] - 1) & shifts["was_outlier"], "frame"].tolist()
    summary = {"shape": [n, h, w], "dtype": "float32",
               "frame_offset": roi["t0"], "yx_offset": [roi["y0"], roi["x0"]],
               "units": common.resolve_units(cfg),
               "stage0_valid_region": stab["valid_region"],
               "stage0_interpolated_frames_in_range": interpolated,
               "noise_floor_px": rep["consecutive"]["rms_px"],
               "residual": rep,
               "memory": {"min_available_gib": guard.min_available_gib, "peak_pressure_gib": guard.peak_used_gib,
                          "guard_floor_gib": guard.floor, "workers": workers}}
    io.write_sidecar(zpath, {"roi": roi, "s0": cfg["s0"]}, [src, shifts_csv], extra={"s0": summary})
    io.write_sidecar(drift_csv, {"roi": roi, "s0": cfg["s0"]}, [zpath])

    c, r = rep["consecutive"], rep["to_reference"]
    print("\n=== S0 summary ===")
    print(f"ROI stack {tuple(summary['shape'])} float32; stack frame k = source frame {roi['t0']} + k, "
          f"pixel (y, x) = source ({roi['y0']} + y, {roi['x0']} + x)")
    print(f"stage-0 interpolated (registration-failure) frames in range: {len(interpolated)}")
    print(f"residual drift, consecutive frames: rms {c['rms_px']:.3f}  median {c['median_px']:.3f}  p95 {c['p95_px']:.3f}  max {c['max_px']:.3f} px")
    print(f"residual drift, to first frame:     rms {r['rms_px']:.3f}  median {r['median_px']:.3f}  p95 {r['p95_px']:.3f}  max {r['max_px']:.3f} px")
    for lag, s in rep["blocks"]["by_lag"].items():
        print(f"block spread, lag {lag:>2} ({rep['blocks']['grid']} grid): median {s['spread_median_px']:.3f}  p95 {s['spread_p95_px']:.3f} px")
    print(f"motion noise floor (consecutive rms): {summary['noise_floor_px']:.3f} px")
    print(guard.summary())
    return summary
