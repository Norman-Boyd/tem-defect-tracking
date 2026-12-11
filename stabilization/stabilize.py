"""TEM video stabilizer: benchmarks rigid vs. patch-based drift correction and
reports a diagnostic comparison, per the Stage 0 recommendation in
'TEM Video Stabilization — Literature Review'.

Usage:
    python stabilize.py --input video.mp4 --outdir results
    python stabilize.py --input video.mp4 --outdir results --roi 10,10,64,64
    python stabilize.py --input video.mp4 --outdir results --method patch --grid 5x5
"""

import argparse
from pathlib import Path

import numpy as np

from tem_stabilize import io_utils, registration, diagnostics, tiling


def parse_roi(s: str) -> tuple[int, int, int, int]:
    x, y, w, h = (int(v) for v in s.split(","))
    return y, x, h, w


def parse_grid(s: str) -> tuple[int, int]:
    gy, gx = (int(v) for v in s.lower().split("x"))
    return gy, gx


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Path to input TEM video (mp4/avi/etc).")
    parser.add_argument("--outdir", required=True, help="Directory to write results into.")
    parser.add_argument(
        "--method", choices=["rigid", "patch", "both"], default="both",
        help="Which correction(s) to run. Default: both, with a comparison report.",
    )
    parser.add_argument(
        "--reference", type=int, default=0,
        help="Index of the reference frame every other frame is registered against "
             "(only used by --reference-mode fixed, and always for the patch method). Default: 0.",
    )
    parser.add_argument(
        "--reference-mode", choices=["fixed", "sequential"], default="fixed",
        help="How the rigid method registers frames. 'fixed' (default): every frame "
             "vs. one reference frame -- correlation quality degrades as a frame's "
             "content drifts away from that reference, which can fail outright (snaps "
             "to ~(0,0)) for a stretch of frames on a long video; clean_outliers "
             "specifically detects and interpolates over this. 'sequential': each "
             "frame vs. the previous frame, shifts accumulated -- avoids reference "
             "decorrelation entirely, but for slow/gradual drift the true per-step "
             "shift can be near the correlation's measurement noise floor, and small "
             "biases can accumulate into an underestimate of total drift over a long "
             "video. Compare both if unsure: the true total displacement (e.g. via "
             "phase_cross_correlation directly between the first and last frame) should "
             "roughly match whichever mode you trust.",
    )
    parser.add_argument(
        "--no-smooth", action="store_true",
        help="Disable the Savitzky-Golay smoothing pass applied to the rigid shift "
             "trajectory by default. The trajectory represents bulk specimen/stage "
             "drift, which is physically smooth -- any remaining frame-to-frame "
             "wobble after outlier cleanup is correlation noise, not real motion, "
             "but at defect scale that noise can still look like visible jitter.",
    )
    parser.add_argument(
        "--smooth-window", type=int, default=31,
        help="Window length (frames, odd) for the smoothing pass. Larger = smoother "
             "but slower to react to genuine drift-rate changes. Default: 31.",
    )
    parser.add_argument(
        "--grid", type=parse_grid, default=(4, 4),
        help="Patch grid as ROWSxCOLS for the patch-based method. Default: 4x4.",
    )
    parser.add_argument(
        "--poly-degree", type=int, choices=[1, 2], default=2,
        help="Degree of the polynomial fit to the bulk drift/bend field. "
             "1 = plane (drift + linear tilt only, no bending). "
             "2 = adds curvature, needed to represent actual foil bending. Default: 2.",
    )
    parser.add_argument(
        "--roi", type=parse_roi, default=None,
        help="x,y,w,h of a region with NO real motion (vacuum/support film), "
             "used to measure residual registration error. Strongly recommended.",
    )
    parser.add_argument(
        "--tile-grid", type=parse_grid, default=None,
        help="ROWSxCOLS (e.g. 10x10 for 100 tiles) to additionally split each "
             "stabilized output into a grid of small crop videos, one per cell, "
             "each spanning every frame. Written to <outdir>/tiles_<method>/. "
             "Useful for scanning a large field of view for residual jitter one "
             "small region at a time -- wobble invisible across the full frame "
             "can be obvious once that region fills the crop.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.input} ...")
    frames, fps = io_utils.read_video(args.input)
    n, h, w = frames.shape
    print(f"Loaded {n} frames at {w}x{h}, {fps:.2f} fps.")

    shifts_by_method = {}
    residuals_by_method = {}
    corrected_by_method = {}

    if args.method in ("rigid", "both"):
        print(f"Running rigid subpixel registration (Guizar-Sicairos, {args.reference_mode} reference)...")
        if args.reference_mode == "sequential":
            rigid = registration.rigid_register_sequential(frames)
        else:
            rigid = registration.rigid_register(
                frames, reference_index=args.reference,
                smooth=not args.no_smooth, smooth_window=args.smooth_window,
            )
        corrected_by_method["rigid"] = rigid.corrected
        shifts_by_method["rigid"] = rigid.shifts
        io_utils.write_video(str(outdir / "stabilized_rigid.mp4"), rigid.corrected, fps)
        np.savetxt(
            outdir / "shifts_rigid.csv",
            np.column_stack([rigid.shifts, rigid.raw_shifts, rigid.outliers]),
            delimiter=",", header="row_shift,col_shift,raw_row_shift,raw_col_shift,was_outlier", comments="",
        )
        n_outliers = int(rigid.outliers.sum())
        print(f"  cleaned {n_outliers}/{len(rigid.outliers)} single-frame registration failures")
        print(f"  -> {outdir / 'stabilized_rigid.mp4'}")
        if args.tile_grid is not None:
            gy, gx = args.tile_grid
            print(f"  writing {gy*gx} tile videos ({gy}x{gx} grid)...")
            tiling.write_tile_videos(
                rigid.corrected, args.tile_grid, str(outdir / "tiles_rigid"), fps
            )
            print(f"  -> {outdir / 'tiles_rigid'}/")

    if args.method in ("patch", "both"):
        print(f"Running patch-based bulk-field registration (grid={args.grid}, degree={args.poly_degree})...")
        patch = registration.patch_register(
            frames, reference_index=args.reference, grid=args.grid, poly_degree=args.poly_degree
        )
        corrected_by_method["patch"] = patch.corrected
        # mean bulk shift per frame, for the drift plot alongside the rigid trace
        shifts_by_method["patch"] = patch.bulk_fields.mean(axis=(1, 2))
        io_utils.write_video(str(outdir / "stabilized_patch.mp4"), patch.corrected, fps)
        np.save(outdir / "patch_residuals.npy", patch.residuals)
        np.save(outdir / "patch_shifts.npy", patch.patch_shifts)
        print(f"  -> {outdir / 'stabilized_patch.mp4'}")
        if args.tile_grid is not None:
            gy, gx = args.tile_grid
            print(f"  writing {gy*gx} tile videos ({gy}x{gx} grid)...")
            tiling.write_tile_videos(
                patch.corrected, args.tile_grid, str(outdir / "tiles_patch"), fps
            )
            print(f"  -> {outdir / 'tiles_patch'}/")

    diagnostics.plot_drift(shifts_by_method, str(outdir / "drift_comparison.png"))
    print(f"Wrote {outdir / 'drift_comparison.png'}")

    if args.roi is not None:
        for name, corrected in corrected_by_method.items():
            residuals_by_method[name] = diagnostics.static_roi_residual(
                corrected, args.roi, reference_index=args.reference
            )
        diagnostics.plot_residual_comparison(residuals_by_method, str(outdir / "residual_comparison.png"))
        print(f"Wrote {outdir / 'residual_comparison.png'}")
    else:
        print("No --roi given: skipping residual error measurement (recommended once you know a static region).")

    diagnostics.write_report(str(outdir / "report.txt"), residuals_by_method, args.roi)
    print(f"Wrote {outdir / 'report.txt'}")
    print("Done.")


if __name__ == "__main__":
    main()
