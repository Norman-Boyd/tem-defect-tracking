"""POC figures, rebuilt from the files the stages wrote (never from in-memory state).

    python scripts/make_poc_figures.py --config configs/poc.yaml [--out-dir figures/<folder>] [S0|S1|S2|S3 ...]

figures/poc_S0_roi.png   the ROI on the full stabilized frame, the ROI at its first and last frame, and the
                         residual drift per frame (consecutive frames, and from the first frame)
figures/poc_S1_ignore.png the drawn boundaries (numbered, in drawing order) on the mean of the first ROI frames; the
                         ignore band from ignore_mask.zarr on the same image; the distance map from gb_dist.zarr
figures/poc_S2_outlines.png kept outlines on two full ROI frames, the densest crop on three consecutive frames, and the
                         kept count per frame; rejected regions (ignore band, band-like) are circles at their centroids;
                         the dim part of the ROI, which S2 does not analyse, is shaded
figures/poc_S3_tracks.png detections per frame split by track length, the track-length histogram, merge / split candidates vs
                         accepted events, and where tracks start and end
--out-dir writes the four files into that folder instead of figures/.
Only a few frames are read (memory-mapped / zarr). Stage names on the command line pick which figures to draw.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from skimage.segmentation import find_boundaries

from defects import io
from defects.poc import common, s1_ignore

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#008300"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})


def s0_roi(cfg: dict, out: Path) -> None:
    roi = cfg["roi"]
    sdir = common.stage_dir(cfg, "S0")
    src = io.open_stack(io.data_dir(cfg, "interim", "stabilized", f"{cfg['clip_id']}.tif"))
    z = io.open_stack(sdir / "stack.zarr")
    drift = pd.read_csv(sdir / "drift.csv")
    n = z.shape[0]
    full, first, last = src[roi["t0"]], z[0], z[n - 1]
    lo, hi = np.percentile(full, [1, 99])
    show = dict(cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")

    fig = plt.figure(figsize=(13, 9), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[3, 1.4])
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(full, **show)
    ax.add_patch(Rectangle((roi["x0"] - 0.5, roi["y0"] - 0.5), roi["x1"] - roi["x0"], roi["y1"] - roi["y0"],
                           fill=False, ec=ORANGE, lw=1.5))
    ax.set_title(f"stabilized frame {roi['t0']}, ROI in orange")
    for col, (img, k) in enumerate([(first, 0), (last, n - 1)], start=1):
        a = fig.add_subplot(gs[0, col])
        a.imshow(img, **show, extent=(roi["x0"] - 0.5, roi["x1"] - 0.5, roi["y1"] - 0.5, roi["y0"] - 0.5))
        a.set_title(f"ROI, frame {roi['t0'] + k}")
    for a in fig.axes:
        a.set_xlabel("x (px, source)")
    fig.axes[0].set_ylabel("y (px, source)")

    a = fig.add_subplot(gs[1, :])
    a.plot(drift["frame"], drift["to_first_px"], color=ORANGE, lw=1.2, label="from the first frame (slow drift)")
    a.plot(drift["frame"], drift["consec_px"], color=BLUE, lw=1.2, label="from the previous frame")
    a.set_xlabel("frame")
    a.set_ylabel("residual shift (px)")
    a.set_title("residual drift after stabilization, measured on the ROI")
    a.grid(color=GRID, lw=0.6)
    a.legend(frameon=False, loc="upper right")
    fig.savefig(out, dpi=110)
    plt.close(fig)


def s1_ignore_fig(cfg: dict, out: Path) -> None:
    import zarr

    s1 = common.stage_dir(cfg, "S1")
    mean = s1_ignore.mean_image(io.open_stack(common.stage_dir(cfg, "S0") / "stack.zarr"), cfg["ignore"]["mean_frames"])
    paths = s1_ignore.read_geojson(s1 / "gb_line.geojson")
    mask = zarr.open_array(s1 / "ignore_mask.zarr", mode="r")[:]
    dist = zarr.open_array(s1 / "gb_dist.zarr", mode="r")[:]
    h, w = mean.shape
    lo, hi = np.percentile(mean, [1, 99])
    show = dict(cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    halo = [pe.withStroke(linewidth=2.5, foreground=SURFACE)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), layout="constrained")
    ax = axes[0]
    ax.imshow(mean, **show)
    for i, p in enumerate(paths, 1):
        ax.plot(p[:, 1], p[:, 0], color=ORANGE, lw=1.4)
        inside = p[(p[:, 0] >= 0) & (p[:, 0] < h) & (p[:, 1] >= 0) & (p[:, 1] < w)]
        y, x = (inside[len(inside) // 2] if len(inside) else np.clip(p[len(p) // 2], 0, [h - 1, w - 1]))
        ax.text(x, y, str(i), color=INK, fontsize=9, fontweight="bold", ha="center", va="center", path_effects=halo)
    ax.set_title(f"{len(paths)} drawn boundaries, numbered in drawing order")

    ax = axes[1]
    ax.imshow(mean, **show)
    ax.imshow(np.ma.masked_where(mask == 0, mask), cmap=matplotlib.colors.ListedColormap([ORANGE]), alpha=0.55, interpolation="nearest")
    ax.set_title(f"ignore band, gb_width_px {cfg['ignore']['gb_width_px']}: {100 * mask.mean():.1f}% of the ROI")

    ax = axes[2]
    im = ax.imshow(dist, cmap="Blues", vmin=0, interpolation="nearest")
    levels = [l for l in (10, 25, 50) if l < dist.max()]
    cs = ax.contour(dist, levels=levels, colors=INK, linewidths=0.8)
    ax.clabel(cs, fmt="%d px", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85, label="distance to the nearest boundary (px)")
    ax.set_title(f"gb_dist: median {np.median(dist):.0f} px, max {dist.max():.0f} px")

    for ax in axes:
        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(h - 0.5, -0.5)
        ax.set_xlabel("x (px, ROI)")
    axes[0].set_ylabel("y (px, ROI)")
    fig.savefig(out, dpi=100)
    plt.close(fig)


def _outlined(ax, frame, layers, rej, dim=None, extent=None, lw=1.0):
    """Gray frame (shaded where `dim`, the part that is not analysed) with the outline of every kept region, one colour per
    entry of `layers` = [(labels, colour), ...], and a circle at each rejected centroid (blue)."""
    lo, hi = np.percentile(frame, [1, 99])
    ax.imshow(frame, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest", extent=extent)
    if dim is not None:
        shade = np.zeros(frame.shape + (4,), np.float32)
        shade[dim] = (0.1, 0.25, 0.55, 0.42)
        ax.imshow(shade, interpolation="nearest", extent=extent)
    rgba = np.zeros(frame.shape + (4,), np.float32)
    for labels, colour in layers:
        rgba[find_boundaries(labels, mode="outer")] = matplotlib.colors.to_rgba(colour)
    ax.imshow(rgba, interpolation="nearest", extent=extent)
    for r in rej.itertuples():
        ax.add_patch(plt.Circle((r.x, r.y), max(r.eq_diam / 2 + 3, 4), fill=False, ec=BLUE, lw=lw))


def s2_outlines_fig(cfg: dict, out: Path) -> None:
    import zarr
    from scipy import ndimage as ndi

    s2 = common.stage_dir(cfg, "S2")
    stack = io.open_stack(common.stage_dir(cfg, "S0") / "stack.zarr")
    labels = io.open_stack(s2 / "labels.zarr")
    det = pd.read_parquet(s2 / "detections.parquet")
    rej = pd.read_parquet(s2 / "rejected.parquet")
    rej = rej[rej["reject_reason"].str.contains("ignore_mask|band") & ~rej["reject_reason"].str.contains("dim")]   # the rest are too many to draw
    dim = zarr.open_array(s2 / "bright_mask.zarr", mode="r")[:] == 0
    n, h, w = stack.shape
    t0 = cfg["roi"]["t0"]

    def by_class(k, sub=(slice(None), slice(None))):
        """Kept label images of frame k split into the two brightness classes, as [(labels, colour)]."""
        lab, d = np.asarray(labels[k]), det[det["frame"] == k]
        out_layers = []
        for cls, colour in (("bright", ORANGE), ("marginal", GREEN)):
            lut = np.zeros(int(lab.max()) + 1, np.uint32)
            ids = d.loc[d["brightness_class"] == cls, "label"].to_numpy()
            lut[ids] = ids
            out_layers.append((lut[lab][sub], colour))
        return out_layers

    # densest 160 px crop of kept centroids over the whole range
    heat = np.zeros((h, w))
    np.add.at(heat, (det["y"].round().astype(int).clip(0, h - 1), det["x"].round().astype(int).clip(0, w - 1)), 1)
    c = np.unravel_index(np.argmax(ndi.uniform_filter(heat, 160, mode="constant")), heat.shape)
    y0, x0 = int(np.clip(c[0] - 80, 0, h - 160)), int(np.clip(c[1] - 80, 0, w - 160))
    sub = (slice(y0, y0 + 160), slice(x0, x0 + 160))

    fig, axes = plt.subplots(2, 3, figsize=(18, 12.2), layout="constrained")
    for ax, k in zip(axes[0, :2], (0, n - 1)):
        _outlined(ax, np.asarray(stack[k]), by_class(k), rej[rej["frame"] == k], dim, lw=0.9)
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), 160, 160, fill=False, ec=INK2, lw=1, ls="--"))
        ax.set_title(f"frame {k} (source {t0 + k}): {int((det['frame'] == k).sum())} kept regions")
    ax = axes[0, 2]
    for sel, colour, name in ((det, INK2, "all kept"), (det[det["brightness_class"] == "bright"], ORANGE, "bright (>= %d gl)" % cfg["detect"]["reliable_min_gl"]),
                              (det[det["brightness_class"] == "marginal"], GREEN, "marginal")):
        per = sel.groupby("frame").size().reindex(range(n), fill_value=0)
        ax.plot(per.index, per.values, color=colour, lw=1.3, label=name)
    ax.set_xlabel("frame")
    ax.set_ylabel("kept regions")
    ax.set_ylim(0, None)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="center right")
    tot = det.groupby("frame").size().reindex(range(n), fill_value=0)
    ax.set_title(f"kept per frame: median {tot.median():.0f}, range {tot.min()}-{tot.max()}")
    for ax, k in zip(axes[1], (0, 1, 2)):
        r = rej[(rej["frame"] == k) & rej["y"].between(y0, y0 + 160) & rej["x"].between(x0, x0 + 160)]
        _outlined(ax, np.asarray(stack[k])[sub], by_class(k, sub), r.assign(x=r["x"] - x0, y=r["y"] - y0), dim[sub], lw=1.4)
        ax.set_title(f"crop y {y0}-{y0 + 160}, x {x0}-{x0 + 160}, frame {k}")
    for ax in (*axes[0, :2], *axes[1]):
        ax.set_xlim(-0.5, (w if ax in axes[0] else 160) - 0.5)
        ax.set_ylim((h if ax in axes[0] else 160) - 0.5, -0.5)
    lo, hi = cfg["detect"]["bright_min_gl"], cfg["detect"]["reliable_min_gl"]
    dim_note = f"blue shade: dim, not analysed (< {lo} gl)" if lo > 0 else "no brightness cut: every part of the ROI is analysed"
    fig.suptitle(f"outline: kept region, orange = background >= {hi} gl, green = {f'{lo}-{hi}' if lo > 0 else f'below {hi}'} gl (marginal)    "
                 f"blue circle: rejected ({'ignore band, or band-like' if cfg['detect']['max_elongation'] is not None else 'ignore band'})    {dim_note}", color=INK2)
    fig.savefig(out, dpi=100)
    plt.close(fig)


def s3_tracks_fig(cfg: dict, out: Path) -> None:
    s3 = common.stage_dir(cfg, "S3")
    nodes = pd.read_parquet(s3 / "nodes.parquet")
    events = pd.read_parquet(s3 / "events.parquet")
    n = int(nodes["frame"].max()) + 1
    min_len = cfg["features"]["min_len"]
    g = nodes.groupby("track_id")["frame"]
    span = g.max() - g.min() + 1
    nodes = nodes.assign(long=nodes["track_id"].map(span >= min_len))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    ax = axes[0, 0]
    per = nodes.groupby(["frame", "long"]).size().unstack(fill_value=0).reindex(range(n), fill_value=0)
    ax.stackplot(per.index, per.get(True, 0), per.get(False, 0), colors=[ORANGE, GRID], labels=[f"track spans >= {min_len} frames", "shorter track"])
    ax.set_xlabel("frame")
    ax.set_ylabel("detections")
    ax.legend(frameon=True, facecolor=SURFACE, edgecolor=AXIS, loc="lower right")
    ax.set_title(f"detections per frame: median {per.sum(axis=1).median():.0f}, {100 * nodes['long'].mean():.0f}% in tracks of {min_len}+ frames")

    ax = axes[0, 1]
    bins = np.unique(np.round(np.geomspace(1, max(span.max(), 2), 24)).astype(int))
    ax.hist(span, bins=bins, color=BLUE)
    ax.axvline(min_len, color=INK2, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("track span (frames)")
    ax.set_ylabel("tracks")
    ax.set_title(f"{len(span)} tracks; {int((span >= min_len).sum())} span >= {min_len} frames, {int((span >= n).sum())} the whole ROI range")

    ax = axes[1, 0]
    kinds = ["merge", "split"]
    cand = [int((events["type"] == k).sum()) if len(events) else 0 for k in kinds]
    acc = [int(((events["type"] == k) & events["accepted"]).sum()) if len(events) else 0 for k in kinds]
    xs = np.arange(2)
    ax.bar(xs - 0.2, cand, 0.4, color=GRID, label="candidates (overlap graph)")
    ax.bar(xs + 0.2, acc, 0.4, color=ORANGE, label=f"accepted (each side lasts >= {cfg['track']['k_persist']} detections)")
    for x, c, a in zip(xs, cand, acc):
        ax.text(x - 0.2, c, str(c), ha="center", va="bottom", color=INK2)
        ax.text(x + 0.2, a, str(a), ha="center", va="bottom", color=INK2)
    ax.set_xticks(xs, kinds)
    ax.set_ylabel("events")
    ax.legend(frameon=False)
    ax.set_title("merge and split events")

    ax = axes[1, 1]
    first, last = g.min(), g.max()
    ax.plot(range(n), first.value_counts().reindex(range(n), fill_value=0), color=GREEN, lw=1.2, label="tracks starting")
    ax.plot(range(n), last.value_counts().reindex(range(n), fill_value=0), color=ORANGE, lw=1.2, label="tracks ending")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("frame")
    ax.set_ylabel("tracks (symlog)")
    ax.legend(frameon=False)
    ax.set_title("track starts and ends per frame (spikes: the ROI's first and last frame)")
    for ax in axes.ravel():
        ax.grid(color=GRID, lw=0.6)
    fig.savefig(out, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/poc.yaml")
    ap.add_argument("--out-dir", default=None, help="folder for the figures (default figures/), so another run's figures do not overwrite these")
    ap.add_argument("stages", nargs="*", choices=["S0", "S1", "S2", "S3"], help="figures to draw (default: all)")
    args = ap.parse_args()
    stages = args.stages or ["S0", "S1", "S2", "S3"]
    cfg = common.load_config(args.config)
    fig_dir = Path(args.out_dir) if args.out_dir else io.REPO_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if "S0" in stages:
        out = fig_dir / "poc_S0_roi.png"
        s0_roi(cfg, out)
        sdir = common.stage_dir(cfg, "S0")
        io.write_sidecar(out, {"roi": cfg["roi"]}, [sdir / "stack.zarr", sdir / "drift.csv"])
        print(f"wrote {out}")
    if "S1" in stages:
        out = fig_dir / "poc_S1_ignore.png"
        s1_ignore_fig(cfg, out)
        sdir = common.stage_dir(cfg, "S1")
        io.write_sidecar(out, {"ignore": cfg["ignore"], "roi": cfg["roi"]},
                         [sdir / "gb_line.geojson", sdir / "ignore_mask.zarr", sdir / "gb_dist.zarr"])
        print(f"wrote {out}")
    if "S2" in stages:
        out = fig_dir / "poc_S2_outlines.png"
        s2_outlines_fig(cfg, out)
        sdir = common.stage_dir(cfg, "S2")
        io.write_sidecar(out, {"detect": cfg["detect"], "roi": cfg["roi"]},
                         [sdir / "labels.zarr", sdir / "detections.parquet", sdir / "rejected.parquet", sdir / "bright_mask.zarr"])
        print(f"wrote {out}")
    if "S3" in stages:
        out = fig_dir / "poc_S3_tracks.png"
        s3_tracks_fig(cfg, out)
        sdir = common.stage_dir(cfg, "S3")
        io.write_sidecar(out, {"track": cfg["track"]}, [sdir / "nodes.parquet", sdir / "events.parquet"])
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
