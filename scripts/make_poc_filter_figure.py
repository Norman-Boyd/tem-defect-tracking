"""Figures: what the two S2 filter passes do to one frame, step by step, and the result coloured by pass.

    python scripts/make_poc_filter_figure.py [--config configs/poc.yaml] [--frame 0] [--crop Y0 Y1 X0 X1] [--no-denoise] [--no-titles] [--out PATH] [--out-passes PATH]

The figures carry almost no text (no axes or ticks): the filter-steps figure has one short title over each panel (--no-titles leaves
them off), and the by-pass figure only the two-entry legend, because its colours cannot be read off the image. What the panels
show is written here as well.

Filter-steps figure: two rows, one per pass (the wide one with a 30 px blur for big features, the narrow one with an 8 px blur for
small defects), four columns, all computed with the functions S2 runs (defects.preprocess.gaussian_background and flatten):

  1  the frame as stage 0 wrote it (ROI crop of the stabilized video; ROI frame 0 is source frame roi.t0). Title "raw frame"
  2  the filter: the frame blurred with a Gaussian of `bg_sigma_px`, which is S2's estimate of the smooth background. Title
     "30-dot gaussian blur" or "8-dot gaussian blur" (the sigma is read from the config)
  3  the background minus the frame, then lightly smoothed (`denoise_sigma_px`): the smooth part is gone and dark spots
     are bright. This is the picture the score and the blob finder work on (before the division by the local bumpiness).
     Title "blurred - raw" (blurred minus raw, which is why dark spots come out bright)
  4  the same picture with the outline of every kept S2 region of that pass, in the pass's colour (blue wide, orange narrow).
     Title "thresholded". Rows 1 and 2 together are the S2 result: a
     narrow-pass region that touches a wide-pass one is dropped, and regions in the ignore band or the dim part are dropped

By-pass figure: the original frame with every kept region outlined, blue where the wide pass found it and orange where the narrow
pass did (the two sets do not overlap, see column 4). Blue and orange are slots 1 and 2 of the reference categorical palette,
validated there as an adjacent pair (colour-blind separation 9.1 against a target of 8).

--crop zooms into a window (ROI pixels) after everything has been computed on the whole frame, so a zoom shows exactly what the
full figure shows, bigger. Grey ranges are set from the whole frame in both cases. The full-frame filter-steps figure draws the
outlines three pixels wide so they stay visible when the figure is shrunk; a zoom draws them one pixel wide. The window and the
frame are recorded in the sidecar, not on the figure.

--no-denoise leaves out the light smoothing (column 3's second step: 1.0 px wide pass, 0.7 px narrow pass), so each pass is the
background blur and subtraction (30 px, 8 px) and then the detection, nothing in between. The detection is run here on the frame with
S2's settings otherwise unchanged (cutoff, blob scales, outline rule, filters, ignore band, brightness cut and the overlap rule between
the passes), because S2's stored result has the smoothing in it. The blob finder's own Gaussian scales (LoG sigma 1-6 and 1-4) are part
of the detection and stay. The figures are then named poc_S2_nodenoise*.png, so the ones that show S2's real result are not overwritten,
and the sidecar records how many outlines the frame has with and without the smoothing and how many touch one of the other's.

Reads   data/poc/<id>/S0_stabilize/stack.zarr, S2_outlines/labels.zarr, S2_outlines/detections.parquet
        (--no-denoise also S1_ignore/ignore_mask.zarr, gb_dist.zarr and S2_outlines/bg_mean_gl.zarr)
Writes  figures/poc_S2_filters.png and figures/poc_S2_passes.png (with --crop: poc_S2_filters_zoom.png and poc_S2_passes_zoom.png;
        --out / --out-passes name them yourself), each with a .json sidecar; with --no-denoise poc_S2_nodenoise.png and
        poc_S2_nodenoise_passes.png (_zoom: poc_S2_nodenoise_zoom.png and poc_S2_nodenoise_passes_zoom.png)
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr
from matplotlib.lines import Line2D
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from defects import io, preprocess as pp
from defects.poc import common, s2_outlines

INK, SURFACE = "#0b0b0b", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
PASS_COLOUR = {"large": BLUE, "small": ORANGE}
PASSES = (("large", "wide pass"), ("small", "narrow pass"))
FONT_PT = 20                                                      # the panel titles and the legend

plt.rcParams.update({"figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "font.size": 13})


def touching(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """(regions of label image `a` that share at least one pixel with a region of `b`, regions of `a`)."""
    ids = np.unique(a[a > 0])
    hit = np.unique(a[(a > 0) & (b > 0)])
    return int(len(hit)), int(len(ids))


def grey(ax, img, lo, hi, extent):
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest", extent=extent)


def outlines(ax, labels, extent, thick, colour=ORANGE):
    """The outline of every region in `labels` (0 = none), one pixel wide, or three pixels wide if `thick` (a full-frame view,
    where one pixel is smaller than a screen pixel and the line would fade)."""
    edge = find_boundaries(labels, mode="outer")
    rgba = np.zeros(labels.shape + (4,), np.float32)
    rgba[ndi.binary_dilation(edge) if thick else edge] = matplotlib.colors.to_rgba(colour)
    ax.imshow(rgba, interpolation="nearest", extent=extent)


def bare(ax, crop):
    """Show only the image: no axes, ticks or frame, limited to the window."""
    y0, y1, x0, x1 = crop
    ax.set_xlim(x0 - 0.5, x1 - 0.5)
    ax.set_ylim(y1 - 0.5, y0 - 0.5)
    ax.axis("off")


def passes_figure(frame, labels, det, win, extent, crop, out):
    """The original frame with every kept region outlined (one pixel wide: the figure is about twice the ROI's size), coloured by the
    pass that found it, with a two-entry legend under the image."""
    lo, hi = np.percentile(frame, [0.5, 99.5])
    y0, y1, x0, x1 = crop
    width, legend_h = 11.0, 0.65                                      # inches
    height = width * (y1 - y0) / (x1 - x0) + legend_h
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, legend_h / height, 1, 1 - legend_h / height])
    grey(ax, frame[win], lo, hi, extent)
    handles = []
    for scale, name in PASSES:
        ids = det.loc[det["scale"] == scale, "label"].to_numpy(dtype=np.int64)
        outlines(ax, np.where(np.isin(labels, ids), labels, 0)[win], extent, False, PASS_COLOUR[scale])
        handles.append(Line2D([], [], color=PASS_COLOUR[scale], lw=4, label=name))
    bare(ax, crop)
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=FONT_PT)
    fig.savefig(out, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/poc.yaml")
    ap.add_argument("--frame", type=int, default=0, help="ROI frame index (0 = the first frame of the ROI stack)")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("Y0", "Y1", "X0", "X1"), default=None, help="zoom window in ROI pixels")
    ap.add_argument("--no-titles", action="store_true", help="leave the titles off the filter-steps figure")
    ap.add_argument("--no-denoise", action="store_true", help="skip the light smoothing after the subtraction and rerun the detection on it")
    ap.add_argument("--out", default=None, help="the filter-steps figure (default figures/poc_S2_filters[_zoom].png)")
    ap.add_argument("--out-passes", default=None, help="the by-pass figure (default figures/poc_S2_passes[_zoom].png)")
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    s0, s1, s2 = (common.stage_dir(cfg, s) for s in ("S0", "S1", "S2"))
    inputs = [s0 / "stack.zarr", s2 / "labels.zarr", s2 / "detections.parquet"]
    if args.no_denoise:
        inputs += [s1 / "ignore_mask.zarr", s1 / "gb_dist.zarr", s2 / "bg_mean_gl.zarr"]
    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing; run `python scripts/run_poc.py --from S0` first")

    k = args.frame
    frame = np.asarray(io.open_stack(inputs[0])[k], np.float32)
    labels = np.asarray(io.open_stack(inputs[1])[k])
    det = pd.read_parquet(inputs[2])
    det = det[det["frame"] == k]
    cfgs = {scale: s2_outlines.build_config(cfg, scale=scale) for scale, _ in PASSES}
    stats = {}
    if args.no_denoise:
        for c in cfgs.values():
            c["preprocess"] = {**c["preprocess"], "denoise_sigma_px": 0}
        mask, dist, bg_mean = (zarr.open_array(p, mode="r")[:] for p in inputs[3:6])
        d = cfg["detect"]
        new = s2_outlines.detect_one(frame, cfgs, mask, dist, bg_mean, d["bright_min_gl"], d["reliable_min_gl"])
        here, n_here = touching(new["kept"], labels)
        there, n_there = touching(labels, new["kept"])
        tab = new["table"][new["table"]["kept"]]
        stats = {"frame": k, "regions_without_smoothing": n_here, "regions_with_smoothing": n_there,
                 "per_pass_without_smoothing": {s: int((tab["scale"] == s).sum()) for s, _ in PASSES},
                 "without_that_touch_a_with": here, "with_that_touch_a_without": there}
        labels, det = new["kept"], tab
    h, w = frame.shape
    crop = tuple(args.crop) if args.crop else (0, h, 0, w)
    y0, y1, x0, x1 = crop
    win = (slice(y0, y1), slice(x0, x1))
    extent = (x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5)

    lo, hi = np.percentile(frame, [0.5, 99.5])                       # one grey range for the frame and its blurred copy
    cell = 5.0                                                       # inches per panel: 500 px at 100 dpi
    panel_h = cell * (y1 - y0) / (x1 - x0)
    title_h = 0 if args.no_titles else 0.5                          # inches reserved over each row of panels
    height = 2 * (panel_h + title_h)
    fig, axes = plt.subplots(2, 4, figsize=(4 * cell, height),
                             gridspec_kw={"left": 0, "right": 1, "top": 1 - title_h / height, "bottom": 0, "wspace": 0.01,
                                          "hspace": title_h / panel_h if title_h else 0.01})
    for row, (scale, _) in enumerate(PASSES):
        pcfg = cfgs[scale]["preprocess"]
        blurred = pp.gaussian_background(frame, pcfg["bg_sigma_px"])
        flat = pp.flatten(frame, pcfg)                                # background - frame, smoothed: dark spots positive
        flo, fhi = np.percentile(flat, [0.5, 99.5])
        ids = det.loc[det["scale"] == scale, "label"].to_numpy(dtype=np.int64)
        mine = np.where(np.isin(labels, ids), labels, 0)

        ax = axes[row]
        grey(ax[0], frame[win], lo, hi, extent)
        grey(ax[1], blurred[win], lo, hi, extent)
        grey(ax[2], flat[win], flo, fhi, extent)
        grey(ax[3], flat[win], flo, fhi, extent)
        outlines(ax[3], mine[win], extent, args.crop is None, PASS_COLOUR[scale])      # the pass's colour, as in the by-pass figure
        if not args.no_titles:
            for a, text in zip(ax, ("raw frame", f"{pcfg['bg_sigma_px']:g}-dot gaussian blur", "blurred - raw", "thresholded")):
                a.set_title(text, fontsize=FONT_PT, color=INK, pad=6)
    for a in axes.ravel():
        bare(a, crop)

    tag = "_zoom" if args.crop else ""
    name, name_passes = ("poc_S2_nodenoise", "poc_S2_nodenoise_passes") if args.no_denoise else ("poc_S2_filters", "poc_S2_passes")
    out = Path(args.out) if args.out else io.REPO_ROOT / "figures" / f"{name}{tag}.png"
    if args.out_passes:
        out_passes = Path(args.out_passes)
    elif args.out:
        out_passes = out.with_name(out.stem.replace("filters", "passes") + out.suffix) if "filters" in out.stem else out.with_name(out.stem + "_passes" + out.suffix)
    else:
        out_passes = io.REPO_ROOT / "figures" / f"{name_passes}{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    passes_figure(frame, labels, det, win, extent, crop, out_passes)
    for path in (out, out_passes):
        io.write_sidecar(path, {"poc_config": args.config, "frame": k, "crop": args.crop, "denoise_sigma_px": 0 if args.no_denoise else "as S2",
                                       "titles": not args.no_titles}, inputs,
                         extra=stats or None)
        print(f"wrote {path}")
    if stats:
        c = stats["per_pass_without_smoothing"]
        print(f"  frame {k}: {stats['regions_without_smoothing']} outlines without the smoothing ({c['large']} wide pass, {c['small']} narrow pass), "
              f"{stats['regions_with_smoothing']} with it\n  {stats['without_that_touch_a_with']} of the {stats['regions_without_smoothing']} (without) touch an outline "
              f"of the real result; {stats['with_that_touch_a_without']} of the {stats['regions_with_smoothing']} (with) touch one without")


if __name__ == "__main__":
    main()
