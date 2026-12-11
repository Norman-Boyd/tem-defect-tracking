"""Figures for the stability analysis (STABILITY_PLAN.md steps 1 and 6), rebuilt from the files scripts/run_stability.py wrote.

    python scripts/make_stability_figures.py [--config configs/poc.yaml] [--stability DIR] [--out-dir figures/stability]

stability_detections_per_frame.png  outlines per frame at the two cutoffs (step 1)
stability_measures.png              histograms of the five measures and the score, and the count of outlines only at the stricter cutoff
stability_heatmap.png               where the mean score is high over the ROI, next to the image with the boundary and the dim part, and the
                                    score against distance to the boundary, against local density and by brightness class
stability_gallery_top20.png         the 20 highest-scoring items of the review list: the lower-cutoff outline of the item (orange, thick),
                                    other lower-cutoff outlines (orange, thin) and the stricter cutoff's outlines (blue), at the item's frame
stability_gallery_random_low10.png  10 detections drawn at random (seeded) from those scoring below the median, drawn the same way
Every figure gets a .json sidecar. Reads a handful of frames; nothing is loaded whole.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

from defects import io
from defects.poc import common, s1_ignore, stability

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
DENSITY = LinearSegmentedColormap.from_list("density", ["#e9f1fb", "#9dc1ee", "#2a78d6", "#14407a"])
HEAT = LinearSegmentedColormap.from_list("heat", ["#fdf0e8", "#f7b999", "#eb6834", "#8a2d0a"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load(cfg: dict, sdir: Path) -> dict:
    lo, hi = sorted(float(k) for k in cfg["stability"]["thresholds"])
    s0 = io.open_stack(common.stage_dir(cfg, "S0") / "stack.zarr")
    return {
        "lo": lo, "hi": hi, "sdir": sdir, "summary": json.loads((sdir / "stability_summary.json").read_text()),
        "sd": pd.read_parquet(sdir / "stability_detections.parquet"),
        "det": {k: pd.read_parquet(sdir / f"detections_{stability.tag(k)}.parquet") for k in (lo, hi)},
        "only": pd.read_parquet(sdir / f"stability_only_{stability.tag(hi)}.parquet"),
        "labels": {k: zarr.open_array(sdir / f"labels_{stability.tag(k)}.zarr", mode="r") for k in (lo, hi)},
        "review": pd.read_csv(sdir / "review" / "review_list.csv"),
        "bright": zarr.open_array(sdir / "bright_mask.zarr", mode="r")[:], "s0": s0,
    }


def footer(fig, text: str) -> None:
    """A note under the figure; the constrained layout is told to leave room for it."""
    fig.get_layout_engine().set(rect=(0, 0.04, 1, 0.96))
    fig.text(0.01, 0.008, text, fontsize=8, color=MUTED, ha="left", va="bottom")


# ---------------------------------------------------------------- step 1

def fig_per_frame(D: dict, cfg: dict, out: Path) -> None:
    lo, hi, t0 = D["lo"], D["hi"], cfg["roi"]["t0"]
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for k, col in ((lo, ORANGE), (hi, BLUE)):
        n = D["det"][k].groupby("source_frame").size()
        n = n.reindex(range(*D["summary"]["source_frames"]), fill_value=0)
        ax.plot(n.index, n.values, color=col, lw=1.8)
        ax.text(n.index[-1] + 0.5, n.values[-1], f"{k:.1f}×: {n.median():.0f} per frame", color=col, va="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, None)
    ax.set_xlim(D["summary"]["source_frames"][0], D["summary"]["source_frames"][1] + 17)
    ax.set_xlabel("source frame")
    ax.set_ylabel("outlines kept")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_title(f"Outlines per frame at the two cutoffs: {D['summary']['n_detections'][stability.tag(lo)]} at {lo:.1f}, "
                 f"{D['summary']['n_detections'][stability.tag(hi)]} at {hi:.1f} over {D['summary']['n_frames']} frames", loc="left", fontsize=11)
    footer(fig, "Same S2 detector, ROI, ignore band and brightness cut; only the cutoff differs (detect.threshold_snr, in local noise sigmas of z).")
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- step 6

def fig_measures(D: dict, out: Path) -> None:
    sd, s = D["sd"], D["summary"]
    lo, hi = D["lo"], D["hi"]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    n = len(sd)

    def bars(ax, labels, counts, title):
        ax.bar(range(len(counts)), counts, color=ORANGE, width=0.65)
        ax.set_xticks(range(len(counts)), labels)
        for i, c in enumerate(counts):
            ax.text(i, c, f"{c}\n{100 * c / n:.1f}%", ha="center", va="bottom", fontsize=9, color=INK2)
        ax.set_ylim(0, max(counts) * 1.25)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylabel("outlines")

    bars(axs[0, 0], ["present", "missing"], [int((sd["missing"] == 0).sum()), int(sd["missing"].sum())], f"missing: no {hi:.1f}× outline with IoU ≥ {s['only_at_stricter']['iou_min']}")
    bars(axs[0, 1], ["0", "1", "2", "3+"], [s["pieces"][k] for k in ("0", "1", "2", "3+")], f"pieces: {hi:.1f}× outlines it overlaps")

    def hist(ax, v, bins, title, xlabel, **kw):
        ax.hist(v, bins=bins, color=ORANGE, edgecolor=SURFACE, linewidth=0.4, **kw)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("outlines")
        ax.grid(axis="y", color=GRID, lw=0.7)

    hist(axs[0, 2], sd["outline_change"], np.linspace(0, 1, 26), "outline change", "1 − best IoU (1 if missing)")
    present = sd[sd["missing"] == 0]
    hist(axs[1, 0], present["area_ratio"].clip(upper=1.5), np.linspace(0, 1.5, 31), f"area ratio (outlines that have a {hi:.1f}× match)", f"{hi:.1f}× area / {lo:.1f}× area (clipped at 1.5)")
    hist(axs[1, 1], sd["contrast"], np.linspace(0, 1, 26), "contrast", f"1 = peak z at {lo:.1f}, 0 = at {D['sd'].attrs.get('zero_at', 4.0):.1f} or more")
    hist(axs[1, 2], sd["score"], np.linspace(0, sd["score"].max() + 0.05, 40), "instability score", "score")
    axs[1, 2].axvline(sd["score"].median(), color=INK2, lw=1, ls="--")
    axs[1, 2].text(sd["score"].median(), axs[1, 2].get_ylim()[1] * 0.92, f" median {sd['score'].median():.2f}", color=INK2, fontsize=9)
    for ax in (axs[0, 0], axs[0, 1]):
        ax.grid(axis="y", color=GRID, lw=0.7)
    fig.suptitle(f"{n} outlines at {lo:.1f}× over {s['n_frames']} frames. Outlines only at {hi:.1f}× (no {lo:.1f}× partner): {len(D['only'])}, "
                 f"{int((~D['only']['overlaps_any']).sum())} of them share no pixel with any {lo:.1f}× outline (not scored)", x=0.01, ha="left", fontsize=11)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_heatmap(D: dict, cfg: dict, out: Path, bin_px: int = 25, min_n: int = 10) -> None:
    sd, s = D["sd"], D["summary"]
    h, w = s["roi_shape"]
    n_frames = s["n_frames"]
    mean_img = np.mean([D["s0"][i] for i in range(0, n_frames, max(1, n_frames // 8))], axis=0)
    paths = s1_ignore.read_geojson(s1_ignore.line_path(cfg))

    by, bx = (sd["y"] // bin_px).astype(int), (sd["x"] // bin_px).astype(int)
    ny, nx = -(-h // bin_px), -(-w // bin_px)
    cnt = np.zeros((ny, nx))
    tot = np.zeros((ny, nx))
    np.add.at(cnt, (by, bx), 1)
    np.add.at(tot, (by, bx), sd["score"].to_numpy())
    mean = np.where(cnt >= min_n, tot / np.maximum(cnt, 1), np.nan)
    ext = (-0.5, nx * bin_px - 0.5, ny * bin_px - 0.5, -0.5)

    fig, axs = plt.subplots(2, 3, figsize=(14.5, 9.2), layout="constrained")
    ax = axs[0, 0]
    lo_, hi_ = np.percentile(mean_img, [1, 99])
    ax.imshow(mean_img, cmap="gray", vmin=lo_, vmax=hi_, interpolation="nearest")
    dim = np.ma.masked_where(D["bright"] > 0, np.ones_like(D["bright"]))
    ax.imshow(dim, cmap=LinearSegmentedColormap.from_list("dim", ["#2a78d6", "#2a78d6"]), alpha=0.35, interpolation="nearest")
    for p in paths:
        ax.plot(p[:, 1], p[:, 0], color=ORANGE, lw=1.6)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_title("ROI: boundary (orange), dim part not analysed (blue)", loc="left", fontsize=10.5)

    ax = axs[0, 1]
    im = ax.imshow(mean, cmap=HEAT, extent=ext, interpolation="nearest", vmin=0)
    ax.imshow(dim, cmap=LinearSegmentedColormap.from_list("dim", ["#898781", "#898781"]), alpha=0.25, interpolation="nearest")
    for p in paths:
        ax.plot(p[:, 1], p[:, 0], color=INK, lw=0.9, alpha=0.8)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label="mean score")
    ax.set_title(f"mean score per {bin_px} px square (blank: fewer than {min_n} outlines)", loc="left", fontsize=10.5)

    ax = axs[0, 2]
    dens = cnt / n_frames
    im = ax.imshow(np.where(cnt > 0, dens, np.nan), cmap=DENSITY, extent=ext, interpolation="nearest", vmin=0)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label=f"outlines per frame per {bin_px} px square")
    ax.set_title(f"outline density at {D['lo']:.1f}×", loc="left", fontsize=10.5)

    ax = axs[1, 0]
    ok = sd["gb_dist"].notna()
    edges_ = np.arange(0, np.ceil(sd["gb_dist"].max() / 20) * 20 + 20, 20)
    cat = pd.cut(sd.loc[ok, "gb_dist"], edges_, right=False)
    g = sd.loc[ok].groupby(cat, observed=True)["score"]
    m, c = g.mean(), g.size()
    x = np.array([iv.left + 10 for iv in m.index])
    keep = c.to_numpy() >= 100
    ax.plot(x[keep], m.to_numpy()[keep], color=ORANGE, lw=1.8, marker="o", ms=5)
    for xi, ci in zip(x, c.to_numpy()):
        ax.text(xi, 0.03, f"n = {ci:,}", ha="center", fontsize=8, color=MUTED, transform=ax.get_xaxis_transform())
    ax.set_xlabel("distance to the nearest drawn boundary (px, 20 px bins)")
    ax.set_ylabel("mean score")
    ax.set_ylim(0, None)
    ax.grid(axis="y", color=GRID, lw=0.7)
    rho = spearmanr(sd.loc[ok, "gb_dist"], sd.loc[ok, "score"])[0]
    ax.text(0.98, 0.97, f"Spearman ρ {rho:+.2f}\n(line: bins with ≥ 100 outlines)", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK2)
    ax.set_title("score by distance to the boundary", loc="left", fontsize=10.5)

    ax = axs[1, 1]
    sel = cnt >= min_n
    ax.scatter(dens[sel], (tot / np.maximum(cnt, 1))[sel], s=22, color=ORANGE, alpha=0.8, linewidths=0)
    rho2 = spearmanr(dens[sel], (tot / np.maximum(cnt, 1))[sel])[0]
    ax.set_xlabel(f"outlines per frame in the {bin_px} px square")
    ax.set_ylabel("mean score in the square")
    ax.grid(color=GRID, lw=0.7)
    ax.text(0.98, 0.97, f"{int(sel.sum())} squares\nSpearman ρ {rho2:+.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK2)
    ax.set_title("score by local density (one point per square)", loc="left", fontsize=10.5)

    ax = axs[1, 2]
    classes = [c for c in ("marginal", "bright") if (sd["brightness_class"] == c).any()]
    vals = [sd.loc[sd["brightness_class"] == c, "score"].mean() for c in classes]
    ns = [int((sd["brightness_class"] == c).sum()) for c in classes]
    ax.bar(range(len(classes)), vals, color=ORANGE, width=0.5)
    ax.set_xticks(range(len(classes)), [f"{c}\n(n = {n_})" for c, n_ in zip(classes, ns)])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_ylabel("mean score")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_xlabel("marginal: background 100-120 gl; bright: above 120 gl")
    ax.set_title("score by background brightness", loc="left", fontsize=10.5)

    footer(fig, f"{len(sd)} outlines at {D['lo']:.1f}×, source frames {s['source_frames'][0]}-{s['source_frames'][1] - 1}. Descriptive only: "
                "the score mixes faint detections (low peak z) with outlines that change shape, and detection rate itself changes with brightness.")
    fig.savefig(out, dpi=120)
    plt.close(fig)


def crop_panel(ax, D: dict, row, size: int) -> None:
    fr = int(row["frame"])
    h, w = D["summary"]["roi_shape"]
    y0 = int(np.clip(round(row["y"]) - size // 2, 0, h - size))
    x0 = int(np.clip(round(row["x"]) - size // 2, 0, w - size))
    sl = (slice(y0, y0 + size), slice(x0, x0 + size))
    img = np.asarray(D["s0"][fr])[sl]
    lo_, hi_ = np.percentile(img, [1, 99])
    ax.imshow(img, cmap="gray", vmin=lo_, vmax=hi_, interpolation="nearest")
    first = D["summary"]["source_frames"][0] - D["cfg_t0"]
    la, lb = (np.asarray(D["labels"][k][fr - first])[sl] for k in (D["lo"], D["hi"]))
    focal = la == int(row["label"])
    if (lb > 0).any():
        ax.contour(lb > 0, levels=[0.5], colors=BLUE, linewidths=1.0)
    if ((la > 0) & ~focal).any():
        ax.contour((la > 0) & ~focal, levels=[0.5], colors=ORANGE, linewidths=0.6, alpha=0.7)
    if focal.any():
        ax.contour(focal, levels=[0.5], colors=ORANGE, linewidths=1.8)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def gallery(D: dict, rows: pd.DataFrame, titles: list[str], out: Path, ncols: int, title: str, size: int = 64) -> None:
    nrows = -(-len(rows) // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(2.55 * ncols, 2.95 * nrows + 0.5), layout="constrained")
    for ax in np.atleast_1d(axs).ravel():
        ax.axis("off")
    for ax, (_, r), t in zip(np.atleast_1d(axs).ravel(), rows.iterrows(), titles):
        ax.axis("on")
        crop_panel(ax, D, r, size)
        ax.set_title(t, fontsize=8, loc="left", color=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    footer(fig, f"Orange: outline at {D['lo']:.1f}× (thick: this item); blue: outlines at {D['hi']:.1f}×. Crops are {size} px, contrast stretched per crop.")
    fig.savefig(out, dpi=120)
    plt.close(fig)


def fig_galleries(D: dict, cfg: dict, out_dir: Path) -> list[Path]:
    sd, review = D["sd"], D["review"]
    D = D | {"cfg_t0": cfg["roi"]["t0"]}
    top = review[~review["is_random"]].sort_values("score", ascending=False).head(20)
    top = top.merge(sd[["frame", "label", "y", "x"]], on=["frame", "label"], suffixes=("_r", ""))
    titles = [f"#{i + 1}  frame {int(r.source_frame)}  score {r.score:.2f}\nmissing {int(r.missing)} · pieces {int(r.pieces)} · Δout {r.outline_change:.2f} · c {r.contrast:.2f}"
              for i, r in enumerate(top.itertuples())]
    p1 = out_dir / "stability_gallery_top20.png"
    gallery(D, top, titles, p1, 5, "The 20 highest-scoring items of the review list (ranked picks, after the per-tile and per-track caps)")

    low = sd[sd["score"] < sd["score"].median()]
    rng = np.random.default_rng(cfg["stability"]["review"]["seed"])
    pick = low.iloc[np.sort(rng.choice(len(low), size=10, replace=False))]
    titles = [f"frame {int(r.source_frame)}  score {r.score:.2f}\nmissing {int(r.missing)} · pieces {int(r.pieces)} · Δout {r.outline_change:.2f} · c {r.contrast:.2f}"
              for r in pick.itertuples()]
    p2 = out_dir / "stability_gallery_random_low10.png"
    gallery(D, pick, titles, p2, 5, f"10 random detections scoring below the median ({sd['score'].median():.2f}), for comparison")
    return [p1, p2]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(io.REPO_ROOT / "configs" / "poc.yaml"))
    ap.add_argument("--stability")
    ap.add_argument("--out-dir", default=str(io.REPO_ROOT / "figures" / "stability"))
    args = ap.parse_args(argv)
    cfg = common.load_config(args.config)
    sdir = Path(args.stability) if args.stability else io.data_dir(cfg, "poc", cfg["clip_id"], "stability")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    D = load(cfg, sdir)
    D["sd"].attrs["zero_at"] = cfg["stability"]["contrast_zero_at"]

    made = {out_dir / "stability_detections_per_frame.png": lambda p: fig_per_frame(D, cfg, p),
            out_dir / "stability_measures.png": lambda p: fig_measures(D, p),
            out_dir / "stability_heatmap.png": lambda p: fig_heatmap(D, cfg, p)}
    for p, fn in made.items():
        fn(p)
    paths = [*made, *fig_galleries(D, cfg, out_dir)]
    inputs = [sdir / "stability_detections.parquet", sdir / "stability_summary.json", sdir / "review" / "review_list.csv"]
    for p in paths:
        io.write_sidecar(p, {"stability": cfg["stability"], "roi": cfg["roi"]}, inputs)
        print(p)


if __name__ == "__main__":
    main()
