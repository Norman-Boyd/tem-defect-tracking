"""Figure: the S2 detection run straight on the original frame, with no blurred background subtracted.

    python scripts/make_poc_nosubtract_figure.py [--config configs/poc.yaml] [--frame 0] [--crop Y0 Y1 X0 X1] [--out PATH]

The same layout as make_poc_filter_figure.py (one row per pass, no text, outlines in the pass's colour), with the blur step left out:

  1  the frame as stage 0 wrote it
  2  what the detector works on: the frame flipped (dark spots bright) and smoothed lightly (1.0 px wide pass, 0.7 px narrow pass),
     with only a constant subtracted, so the slow brightness changes are still in it
  3  the outlines the detector draws on it, with exactly S2's settings (cutoff, blob scales, outline rule, filters, ignore band,
     brightness cut, and the overlap rule between the passes)

Nothing else changes, in particular the score: each dot is still compared with the middle value and the bumpiness of its own
16-dot circle (preprocess.disk_center_scale). That local centring is the only background removal left, and it is what gives the
threshold its meaning (a score is a number of bumpinesses), so this is "no blur subtraction", not "no background handling at all".
The brightness cut still reads a blurred time average (the static background map from S2).

The comparison with the real S2 result for the same frame (how many outlines each finds and how many touch one of the other's) is
printed and stored in the sidecar, not drawn.

A second figure is the combined result, drawn like make_poc_filter_figure.py's by-pass figure: the original frame with every outline
found without the subtraction, blue for the wide pass and orange for the narrow pass, and the two-entry legend under it.

--crop zooms into a window (ROI pixels) after everything has been computed on the whole frame.

Reads   data/poc/<id>/S0_stabilize/stack.zarr, S1_ignore/ignore_mask.zarr, gb_dist.zarr, S2_outlines/bg_mean_gl.zarr, labels.zarr
Writes  figures/poc_S2_nosubtract.png and poc_S2_nosubtract_passes.png (with --crop: ..._zoom.png and poc_S2_nosubtract_passes_zoom.png;
        --out names the first, the second gets "_passes" added to its name), each with a .json sidecar
"""

import argparse
from pathlib import Path

import numpy as np
import zarr

import make_poc_filter_figure as base
from defects import io, preprocess as pp
from defects.poc import common, s2_outlines

plt = base.plt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/poc.yaml")
    ap.add_argument("--frame", type=int, default=0, help="ROI frame index (0 = the first frame of the ROI stack)")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("Y0", "Y1", "X0", "X1"), default=None, help="zoom window in ROI pixels")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    s0, s1, s2 = (common.stage_dir(cfg, s) for s in ("S0", "S1", "S2"))
    inputs = [s0 / "stack.zarr", s1 / "ignore_mask.zarr", s1 / "gb_dist.zarr", s2 / "bg_mean_gl.zarr", s2 / "labels.zarr"]
    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing; run `python scripts/run_poc.py --from S0` first")

    k = args.frame
    frame = np.asarray(io.open_stack(inputs[0])[k], np.float32)
    mask, dist, bg_mean = (zarr.open_array(p, mode="r")[:] for p in inputs[1:4])
    real = np.asarray(io.open_stack(inputs[4])[k])
    d = cfg["detect"]

    cfgs = {}
    for scale, _ in base.PASSES:
        c = s2_outlines.build_config(cfg, scale=scale)
        c["preprocess"] = {**c["preprocess"], "background": "none"}
        cfgs[scale] = c
    out = s2_outlines.detect_one(frame, cfgs, mask, dist, bg_mean, d["bright_min_gl"], d["reliable_min_gl"])
    labels, tab = out["kept"], out["table"]
    tab = tab[tab["kept"]]

    h, w = frame.shape
    crop = tuple(args.crop) if args.crop else (0, h, 0, w)
    y0, y1, x0, x1 = crop
    win = (slice(y0, y1), slice(x0, x1))
    extent = (x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5)

    lo, hi = np.percentile(frame, [0.5, 99.5])
    cell = 5.0
    fig, axes = plt.subplots(2, 3, figsize=(3 * cell, 2 * cell * (y1 - y0) / (x1 - x0)),
                             gridspec_kw={"left": 0, "right": 1, "top": 1, "bottom": 0, "wspace": 0.01, "hspace": 0.01})
    counts = {}
    for row, (scale, _) in enumerate(base.PASSES):
        r = pp.flatten(frame, cfgs[scale]["preprocess"])
        rlo, rhi = np.percentile(r, [0.5, 99.5])
        ids = tab.loc[tab["scale"] == scale, "label"].to_numpy(dtype=np.int64)
        counts[scale] = len(ids)
        mine = np.where(np.isin(labels, ids), labels, 0)
        ax = axes[row]
        base.grey(ax[0], frame[win], lo, hi, extent)
        base.grey(ax[1], r[win], rlo, rhi, extent)
        base.grey(ax[2], r[win], rlo, rhi, extent)
        base.outlines(ax[2], mine[win], extent, args.crop is None, base.PASS_COLOUR[scale])
    for a in axes.ravel():
        base.bare(a, crop)

    tag = "_zoom" if args.crop else ""
    path = Path(args.out) if args.out else io.REPO_ROOT / "figures" / f"poc_S2_nosubtract{tag}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)

    out_passes = path.with_name(f"poc_S2_nosubtract_passes{tag}{path.suffix}") if not args.out else path.with_name(path.stem + "_passes" + path.suffix)
    base.passes_figure(frame, labels, tab, win, extent, crop, out_passes)

    here, n_here = base.touching(labels, real)
    there, n_there = base.touching(real, labels)
    stats = {"frame": k, "regions_without_subtraction": n_here, "regions_with_subtraction": n_there, "per_pass_without_subtraction": counts,
             "without_that_touch_a_with": here, "with_that_touch_a_without": there}
    for f in (path, out_passes):
        io.write_sidecar(f, {"poc_config": args.config, "frame": k, "crop": args.crop, "background": "none"}, inputs, extra=stats)
    print(f"wrote {path}\nwrote {out_passes}\n  frame {k}: {n_here} outlines without the subtraction ({counts['large']} wide pass, {counts['small']} narrow pass), "
          f"{n_there} with it\n  {here} of the {n_here} (without) touch an outline of the real result; {there} of the {n_there} (with) touch one without")


if __name__ == "__main__":
    main()
