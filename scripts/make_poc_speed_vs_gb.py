"""POC figure: speed of tracks against their distance from the grain boundary, long tracks only.

    python scripts/make_poc_speed_vs_gb.py [--config configs/poc.yaml] [--min-len 10]

Reads   data/poc/<id>/S4_track_table/tracks.parquet     (S4; <id> and the data root come from --config)
Writes  figures/poc_S4_speed_vs_gb.png                   (--out)
        figures/poc_S4_speed_vs_gb_bins.csv              the numbers behind the lines: one row per distance bin and speed measure
        each with a .json sidecar (settings, input, git commit, counts)

One point per track whose lifetime is at least --min-len frames (lifetime_frames, counting frames a gap edge bridged). Two panels, because
"speed" has two readings and they disagree in size:
  net speed   displacement between the first and last detection / frames between them. Little affected by centroid jitter over 10+
              frames, but a defect that wanders and comes back reads as slow.
  path speed  path length / frames. Every step carries the centroid's own jitter, so it cannot fall below that jitter: for slow
              defects it measures the detector, not the defect.
Distance is `gb_dist_mean`, the mean over the track of the outline centroid's distance to the nearest hand-drawn boundary (px). S2 drops
outlines in the ignore band (gb_width_px / 2 each side of the line), so no track is nearer than about 5 px.

Hexagons are tracks per cell (log scale); the line is the median of equal-width distance bins and the dashed lines are the 25th and 75th
percentiles. Bins with fewer than --min-bin-n tracks get no line. Under each panel, the number of tracks per bin: how many tracks
survive 10 frames also depends on distance (detection is harder near a boundary, and S2's ignore band removes the nearest part), so the
counts, not just the medians, belong in the reading. A track here is S3's chain, which ends at an accepted merge or split: a defect that
merges is two or more tracks. Units are px and frames; nm_per_px and s_per_frame are placeholders, so there are no nm or s axes.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from defects import io
from defects.poc import common

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
DENSITY = LinearSegmentedColormap.from_list("density", ["#e9f1fb", "#9dc1ee", "#2a78d6", "#14407a"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})

PANELS = [("net_speed_px_per_frame", "Net speed", "displacement / time"),
          ("mean_speed_px_per_frame", "Path speed", "path length / time, includes centroid jitter")]


def run_info(cfg: dict, tracks_path: Path) -> dict:
    """The detection cutoff S2 ran with and the frame range of the stack, from the stages' sidecars (empty if they are not there)."""
    info = {}
    try:
        side = json.loads((common.stage_dir(cfg, "S2") / "labels.zarr.json").read_text())
        info["threshold_snr"] = side["config"]["effective"]["large"]["detect"]["threshold_snr"]
        info["bright_min_gl"], info["bright_fraction"] = side["s2"]["bright_min_gl"], side["s2"]["bright_fraction_of_roi"]
    except (OSError, KeyError, ValueError):
        pass
    try:
        s4 = json.loads(Path(str(tracks_path) + ".json").read_text())["s4"]
        info["n_frames"], info["frame_offset"] = s4["roi_stack"]["n_frames"], s4["frame_offset"]
        info["height"], info["width"] = s4["roi_stack"]["height"], s4["roi_stack"]["width"]
    except (OSError, KeyError, ValueError):
        pass
    return info


def binned(dist: pd.Series, speed: pd.Series, width: float) -> pd.DataFrame:
    """Per equal-width distance bin [lo, lo + width): tracks, mean distance, median and quartiles of speed."""
    lo = (np.floor(dist / width) * width).rename("lo")
    g = pd.DataFrame({"lo": lo, "dist": dist, "v": speed}).groupby("lo")
    out = g.agg(n=("v", "size"), dist_mean=("dist", "mean"), median=("v", "median"))
    out["q25"], out["q75"] = g["v"].quantile(0.25), g["v"].quantile(0.75)
    out.insert(0, "hi", out.index + width)
    return out.reset_index()


def draw_panel(ax, ax_n, d, v, name, how, args):
    top = float(np.quantile(v, 0.995))
    keep = (v <= top) & (d <= args.x_max)
    hb = ax.hexbin(d[keep], v[keep], gridsize=(round(34 * args.x_max / 110), 22), extent=(0, args.x_max, 0, top), bins="log", mincnt=1,
                   cmap=DENSITY, linewidths=0.1, edgecolors=SURFACE)
    b = binned(d, v, args.bin_px)
    ok = b[b["n"] >= args.min_bin_n]
    ax.plot(ok["dist_mean"], ok["median"], color=ORANGE, lw=2.2, solid_capstyle="round", zorder=3)
    for col in ("q25", "q75"):
        ax.plot(ok["dist_mean"], ok[col], color=ORANGE, lw=1.1, ls=(0, (4, 3)), zorder=3)
    last = ok.iloc[-1]
    halo = [pe.withStroke(linewidth=3, foreground=SURFACE)]
    for col, label in (("median", "median"), ("q75", "75%"), ("q25", "25%")):
        ax.annotate(label, (last["dist_mean"], last[col]), xytext=(6, 0), textcoords="offset points", color="#b8400f", va="center", fontsize=9,
                    fontweight="bold" if col == "median" else "normal", path_effects=halo)
    rho = float(pd.concat([d, v], axis=1).corr(method="spearman").iloc[0, 1])
    ax.set_ylim(0, top)
    ax.set_xlim(0, args.x_max)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel("speed (px / frame)")
    ax.set_title(name, loc="left", fontsize=12, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.015, f"{how}   |   Spearman ρ = {round(rho, 2) + 0.0:+.2f}", transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    cax = ax.inset_axes([0.64, 0.93, 0.33, 0.028])
    cb = plt.colorbar(hb, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=2)
    cb.set_label("tracks per hexagon (log)", fontsize=8, color=INK2, labelpad=2)
    n_out, n_far = int((v > top).sum()), int((d > args.x_max).sum())
    note = f"{n_out} faster tracks (above {top:.2f})" + (f"\nand {n_far} farther than {args.x_max:g} px" if n_far else "")
    ax.text(0.01, 0.985, f"{note} are not shown", transform=ax.transAxes, ha="left", va="top", fontsize=8, color=MUTED)

    ax_n.bar(b["lo"] + args.bin_px / 2, b["n"], width=args.bin_px * 0.86, color=[BLUE if n >= args.min_bin_n else AXIS for n in b["n"]])
    ax_n.set_xlim(0, args.x_max)
    ax_n.set_ylabel("tracks")
    ax_n.set_xlabel("mean distance to the grain boundary over the track (px)")
    ax_n.grid(axis="y", color=GRID, lw=0.6)
    ax_n.set_axisbelow(True)
    ax.tick_params(labelbottom=False)
    return b, rho, n_out, top


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/poc.yaml", help="only for the clip id and data root")
    ap.add_argument("--tracks", default=None, help="a tracks.parquet to read instead of the S4 one of --config")
    ap.add_argument("--min-len", type=int, default=10, help="keep tracks with at least this many frames of lifetime")
    ap.add_argument("--bin-px", type=float, default=10.0, help="width of a distance bin")
    ap.add_argument("--min-bin-n", type=int, default=200, help="fewest tracks in a bin that still gets a median line")
    ap.add_argument("--x-max", type=float, default=110.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    path = Path(args.tracks) if args.tracks else common.stage_dir(cfg, "S4") / "tracks.parquet"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run `python scripts/run_poc.py --from S4` first")
    out = Path(args.out) if args.out else io.REPO_ROOT / "figures" / "poc_S4_speed_vs_gb.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    t = pd.read_parquet(path)
    long = t[(t["lifetime_frames"] >= args.min_len) & t["net_speed_px_per_frame"].notna() & t["gb_dist_mean"].notna()]
    n_all, n_long = len(t), len(long)
    if n_long == 0:
        raise SystemExit(f"no track lasts {args.min_len} frames with two or more detections")
    d = long["gb_dist_mean"]

    fig = plt.figure(figsize=(12.6, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[5, 1.15], hspace=0.07, wspace=0.17, left=0.065, right=0.985, top=0.83, bottom=0.25)
    fig.suptitle(f"Defect speed vs distance from the grain boundary: {n_long:,} tracks lasting at least {args.min_len} frames",
                 x=0.065, ha="left", y=0.975, fontsize=14, fontweight="bold", color=INK)
    rows, summary = [], {}
    for i, (col, name, how) in enumerate(PANELS):
        ax, ax_n = fig.add_subplot(gs[0, i]), fig.add_subplot(gs[1, i], sharex=None)
        b, rho, n_out, top = draw_panel(ax, ax_n, d, long[col], name, how, args)
        rows.append(b.assign(measure=col))
        summary[col] = {"spearman_rho": rho, "n_above_axis": n_out, "n_beyond_x_max": int((d > args.x_max).sum()), "axis_max": top, "median_all": float(long[col].median())}
    info = run_info(cfg, path)
    head = ""
    if "threshold_snr" in info:
        head += f"Detection cutoff (threshold_snr) {info['threshold_snr']:.1f}; "
    if "n_frames" in info:
        head += f"{info['n_frames']:,} frames, source frames {info['frame_offset']} to {info['frame_offset'] + info['n_frames'] - 1}. "
    if "height" in info:
        head += f"Region {info['height']} x {info['width']} px"
        head += (f"; only where the background is at least {info['bright_min_gl']:g} gl ({100 * info['bright_fraction']:.0f}% of it) is analysed.\n"
                 if "bright_min_gl" in info else ".\n")
    elif head:
        head = head.rstrip() + "\n"
    fig.text(0.065, 0.03, head +
             "A track is S3's chain of detections and ends at an accepted merge or split. Distance: outline centroid to the nearest drawn boundary;\n"
             "the ignore band (about 5 px each side) is excluded. Units are px and frames (nm per px and s per frame are not known yet).\n"
             f"Lines: median and quartiles of {args.bin_px:g} px bins with at least {args.min_bin_n} tracks (grey bars: fewer). "
             "How many tracks last 10 frames also depends on distance: see the bars.",
             fontsize=8.5, color=INK2, va="bottom", linespacing=1.5)
    fig.savefig(out, dpi=110)
    plt.close(fig)

    bins = pd.concat(rows, ignore_index=True)[["measure", "lo", "hi", "n", "dist_mean", "median", "q25", "q75"]]
    csv = out.with_name(out.stem + "_bins.csv")
    bins.to_csv(csv, index=False)
    params = {"min_len": args.min_len, "bin_px": args.bin_px, "min_bin_n": args.min_bin_n, "x_max": args.x_max, "distance_column": "gb_dist_mean"}
    extra = {"poc_speed_vs_gb": {"n_tracks_total": n_all, "n_tracks_plotted": n_long, "panels": summary,
                                 "gb_dist_mean_range_px": [float(d.min()), float(d.max())], "run": info}}
    io.write_sidecar(out, params, [path], extra=extra)
    io.write_sidecar(csv, params, [path], extra=extra)
    print(f"{n_long} of {n_all} tracks last at least {args.min_len} frames")
    for col, s in summary.items():
        print(f"{col}: median {s['median_all']:.3f} px/frame, Spearman rho {s['spearman_rho']:+.3f}, {s['n_above_axis']} above the axis ({s['axis_max']:.2f})")
    print(f"wrote {out}\n      {csv}")


if __name__ == "__main__":
    main()
