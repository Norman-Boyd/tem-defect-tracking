"""M2 checkpoint figures, rebuilt from the files run_detect.py and detect_control.py wrote.

    python scripts/make_m2_figures.py [--frame 2000]

figures/<id>_m2_overview.png   full frame with every detection (kept: cyan, rejected: orange)
figures/<id>_m2_zoom.png       four 160 px regions at 4x, image alone above and with contours below. The regions are
                               picked by rule from the detection table (see `pick_tiles`), not by eye
figures/<id>_m2_counts.png     detections per frame (kept / rejected), kept per frame by background brightness,
                               size and peak-height histograms of the kept regions
figures/<id>_m2_control.png    negative control: kept detections on +z vs -z, by threshold and background brightness

Reads one frame of the stabilized stack and its labels; everything else comes from detections.parquet and
<id>_control.json. No stack is loaded.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from defects import io

# Same validated palette as the M1 figures (categorical slots 1-2; the blue ramp as an ordinal ramp).
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
RAMP = ["#86b6ef", "#3987e5", "#184f95"]          # dark -> mid -> bright background (ordinal: light = dark region)
KEPT_RGB, REJ_RGB = (0.0, 0.9, 1.0), (1.0, 0.5, 0.0)   # contour colors on the gray image (need to be visible on both bright and dark regions)
TILE, UP = 160, 4

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
})


def _bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def _paint(rgb, kept, rej, up=1, mode="inner"):
    """Draw one-pixel contours of the kept and rejected label images onto an RGB float image (in place)."""
    for lab, col in ((rej, REJ_RGB), (kept, KEPT_RGB)):
        if up > 1:
            lab = np.kron(lab, np.ones((up, up), dtype=lab.dtype))
        rgb[find_boundaries(lab, mode=mode)] = col
    return rgb


def _gray(img, lo, hi):
    return np.dstack([np.clip((img - lo) / (hi - lo), 0, 1)] * 3)


def overview(raw, kept, rej, frame, tab, out: Path, cfg):
    img = np.asarray(raw[frame], np.float32)
    lo, hi = np.percentile(img, [1, 99.5])
    rgb = _paint(_gray(img, lo, hi), np.asarray(kept[frame]), np.asarray(rej[frame]), mode="outer")
    fig = plt.figure(figsize=(10.24, 10.24), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb, interpolation="nearest")
    _bare(ax)
    t = tab[tab["frame"] == frame]
    nk, nr = int(t["kept"].sum()), int((~t["kept"]).sum())
    ax.text(8, 22, f"frame {frame}: {nk} kept (cyan), {nr} rejected (orange)", color="white", fontsize=11, va="top",
            bbox=dict(facecolor="black", alpha=0.6, pad=4, edgecolor="none"))
    fig.savefig(out, dpi=100)
    plt.close(fig)
    io.write_sidecar(out, {"frame": frame, "kept": nk, "rejected": nr}, [])


def pick_tiles(tab_frame: pd.DataFrame, bg_mean_of_tile, valid_yx, tile=TILE):
    """Four non-overlapping tile origins chosen from the detection table of one frame, by rule:
       bright   most kept detections among tiles whose mean background is in the top third of tiles
       dense    most kept detections among the remaining tiles
       dark     most kept detections among tiles whose mean background is in the bottom third of tiles
       artifact most rejected (non-low_snr) regions among the remaining tiles
    Tiles come from a regular grid inside the stage-0 valid region."""
    y0, y1, x0, x1 = valid_yx
    ys = np.arange(y0, y1 - tile + 1, tile)
    xs = np.arange(x0, x1 - tile + 1, tile)
    rows = []
    for ty in ys:
        for tx in xs:
            inside = (tab_frame["y"] >= ty) & (tab_frame["y"] < ty + tile) & (tab_frame["x"] >= tx) & (tab_frame["x"] < tx + tile)
            t = tab_frame[inside]
            rows.append({"y0": ty, "x0": tx, "bg": bg_mean_of_tile(ty, tx), "kept": int(t["kept"].sum()),
                         "artifact": int(((~t["kept"]) & (t["reject_reason"] != "low_snr")).sum()),
                         "low_snr": int((t["reject_reason"] == "low_snr").sum())})
    g = pd.DataFrame(rows)
    q1, q2 = g["bg"].quantile([1 / 3, 2 / 3])
    chosen, names = [], []

    def take(name, mask, key):
        c = g[mask & ~g.index.isin(chosen)]
        if len(c):
            chosen.append(c.sort_values(key, ascending=False, kind="stable").index[0])
            names.append(name)

    take("bright background, most kept", g["bg"] >= q2, "kept")
    take("most kept elsewhere", g["bg"] >= 0, "kept")
    take("dark background, most kept", g["bg"] <= q1, "kept")
    take("most artifact rejections", g["bg"] >= 0, "artifact")
    return [(names[i], int(g.loc[c, "y0"]), int(g.loc[c, "x0"]), {k: (float(v) if k == "bg" else int(v)) for k, v in g.loc[c].items()})
            for i, c in enumerate(chosen)]


def zoom(raw, kept, rej, frame, tiles, out: Path):
    img = np.asarray(raw[frame], np.float32)
    kf, rf = np.asarray(kept[frame]), np.asarray(rej[frame])
    fig, ax = plt.subplots(2, len(tiles), figsize=(5.2 * len(tiles), 10.9), squeeze=False)
    for c, (name, ty, tx, info) in enumerate(tiles):
        sl = (slice(ty, ty + TILE), slice(tx, tx + TILE))
        lo, hi = np.percentile(img[sl], [1, 99.5])
        big = np.kron(img[sl], np.ones((UP, UP), np.float32))
        ax[0, c].imshow(_gray(big, lo, hi), interpolation="nearest")
        ax[1, c].imshow(_paint(_gray(big, lo, hi), kf[sl], rf[sl], up=UP), interpolation="nearest")
        ax[0, c].set_title(f"{name}\ny{ty}:{ty + TILE} x{tx}:{tx + TILE}, mean bg {info['bg']:.0f} gl", loc="left", fontsize=10)
        ax[1, c].set_title(f"{info['kept']} kept (cyan); rejected (orange): {info['artifact']} by artifact filters,\n{info['low_snr']} low_snr only",
                           loc="left", fontsize=10, color=INK2)
        _bare(ax[0, c])
        _bare(ax[1, c])
    ax[0, 0].set_ylabel("image", labelpad=6)
    fig.tight_layout(h_pad=3.0, rect=(0, 0, 1, 0.97))
    fig.suptitle(f"frame {frame}; display range is per tile (1st-99.5th percentile)", x=0.01, y=0.995, ha="left", va="top", fontsize=10, color=INK2)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    io.write_sidecar(out, {"frame": frame, "tile_px": TILE, "upsample": UP, "tiles": [(n, y, x) for n, y, x, _ in tiles]}, [])


def counts(tab, edges, n_frames, out: Path, cfg, fs_mean):
    kept = tab[tab["kept"]]
    rej = tab[~tab["kept"]]
    idx = np.arange(n_frames)
    per = lambda t: t.groupby("frame").size().reindex(idx, fill_value=0)   # noqa: E731
    roll = lambda s: s.rolling(31, center=True, min_periods=1).median()    # noqa: E731
    low = rej[rej["reject_reason"] == "low_snr"]
    art = rej[rej["reject_reason"] != "low_snr"]

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    a = ax[0, 0]
    for s, col, lab in ((per(kept), BLUE, "kept"), (per(art), ORANGE, "rejected: artifact filters"), (per(low), MUTED, "rejected: low_snr only")):
        a.plot(idx, s.to_numpy(), color=col, lw=0.5, alpha=0.35)
        a.plot(idx, roll(s).to_numpy(), color=col, lw=2.0, label=lab)
    a.set_title("Regions per frame (thin: every frame; thick: 31-frame rolling median)", loc="left", fontsize=11)
    a.set_xlabel("frame")
    a.set_ylabel("regions per frame")
    a.legend(frameon=False, loc="center left")

    a = ax[0, 1]
    names = ("dark third", "middle third", "bright third")
    terc = np.digitize(kept["bg_gl"], edges)
    for j in range(3):
        s = per(kept[terc == j])
        rng = f"< {edges[0]:.0f} gl" if j == 0 else f">= {edges[1]:.0f} gl" if j == 2 else f"{edges[0]:.0f}-{edges[1]:.0f} gl"
        a.plot(idx, roll(s).to_numpy(), color=RAMP[j], lw=2.0, label=f"{names[j]}: background {rng}")
    a.set_title("Kept per frame by local background brightness (31-frame rolling median)", loc="left", fontsize=11)
    a.set_xlabel("frame")
    a.set_ylabel("kept regions per frame")
    a.legend(frameon=False, loc="upper right")
    a.text(0.01, 0.02, f"Caution: the frame's mean brightness falls from {fs_mean[0]:.0f} gl (first 300 frames) to {fs_mean[1]:.0f} gl (last 300),\n"
                       "so image area moves between the fixed thirds; these trends are not defect counts.", transform=a.transAxes,
           fontsize=8.5, color=INK2, va="bottom")

    a = ax[1, 0]
    bins = np.arange(0, 30.5, 1.0)
    a.axvspan(4, 6, color=GRID, alpha=0.8, lw=0)
    a.hist(kept["eq_diam"].clip(upper=29.9), bins=bins, color=BLUE, edgecolor=SURFACE, lw=0.8)
    a.axvline(kept["eq_diam"].median(), color=INK2, lw=1.2, ls="--")
    a.text(kept["eq_diam"].median() + 0.4, a.get_ylim()[1] * 0.92, f"median {kept['eq_diam'].median():.1f} px", color=INK2, fontsize=10)
    a.text(0.97, 0.55, "grey band: 4-6 px, the defect size\nnoted in the config (from M1)", transform=a.transAxes, ha="right", color=INK2, fontsize=9)
    a.set_title("Equivalent diameter of the half-depth mask, kept regions", loc="left", fontsize=11)
    a.set_xlabel("equivalent diameter (px)   [last bin includes everything larger]")
    a.set_ylabel("regions (all frames)")

    a = ax[1, 1]
    bins = np.arange(cfg["filters"]["min_snr"], 8.01, 0.25)
    a.hist(kept["depth"], bins=bins, color=BLUE, edgecolor=SURFACE, lw=0.6)
    a.set_yscale("log")
    a.axvline(cfg["detect"]["threshold_snr"], color=INK2, lw=1.2, ls="--")
    a.text(cfg["detect"]["threshold_snr"] + 0.1, a.get_ylim()[1] * 0.5, f"threshold_snr {cfg['detect']['threshold_snr']}", color=INK2, fontsize=10)
    a.set_xlim(cfg["filters"]["min_snr"] - 0.2, 8.5)
    a.set_title("Peak height (z) of kept regions", loc="left", fontsize=11)
    a.set_xlabel("peak z (noise sigmas)")
    a.set_ylabel("regions (all frames, log)")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    io.write_sidecar(out, {"n_frames": n_frames, "brightness_tercile_edges_gl": list(edges), "detect": cfg["detect"], "filters": cfg["filters"]}, [])


def control(ctrl, out: Path):
    thr = list(ctrl["kept_per_frame"])
    names = list(ctrl["kept_per_frame"][thr[0]])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.9), sharey=True)
    w = 0.38
    for j, nm in enumerate(names):
        a = ax[j]
        x = np.arange(len(thr))
        pos = [ctrl["kept_per_frame"][t][nm]["pos"] for t in thr]
        neg = [ctrl["kept_per_frame"][t][nm]["neg"] for t in thr]
        b1 = a.bar(x - w / 2 - 0.01, pos, w - 0.02, color=BLUE, label="+z: detections (defects bright)")
        b2 = a.bar(x + w / 2 + 0.01, neg, w - 0.02, color=ORANGE, label="-z: negative control (cannot be defects)")
        for rect, v in list(zip(b1, pos)) + list(zip(b2, neg)):
            a.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=INK2)
        a.set_xticks(x, [f"{float(t):g}" for t in thr])
        a.set_xlabel("threshold_snr")
        lo, hi = ctrl["brightness_tercile_edges_gl"]
        rng = f"background < {lo:.0f} gl" if j == 0 else f">= {hi:.0f} gl" if j == 2 else f"{lo:.0f}-{hi:.0f} gl"
        a.set_title(f"{nm}: {rng}", loc="left", fontsize=11)
        a.grid(False, axis="x")
    ax[0].set_ylabel("kept regions per frame (mean of 8 frames)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=100)
    plt.close(fig)
    io.write_sidecar(out, {"frames": ctrl["frames"], "thresholds": thr}, [])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--frame", type=int, default=2000)
    args = ap.parse_args()
    cfg = io.load_config(args.config)
    vid = cfg["dev_clip"]["id"]
    ddir = io.data_dir(cfg, "interim", "detect", vid)
    fig_dir = io.REPO_ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    tif = io.data_dir(cfg, "interim", "stabilized", f"{vid}.tif")
    valid_yx = json.loads(Path(str(tif) + ".json").read_text())["stabilization"]["valid_region"]["yx_slice"]
    tab = pd.read_parquet(ddir / "detections.parquet")
    kept, rej, raw = io.open_stack(ddir / "labels.zarr"), io.open_stack(ddir / "rejected.zarr"), io.open_stack(tif)
    ctrl = json.loads((io.data_dir(cfg, "interim", "detect") / f"{vid}_control.json").read_text())
    edges = ctrl["brightness_tercile_edges_gl"]

    f = args.frame
    bg = ndi.gaussian_filter(np.asarray(raw[f], np.float32), cfg["preprocess"]["bg_sigma_px"])
    overview(raw, kept, rej, f, tab, fig_dir / f"{vid}_m2_overview.png", cfg)
    tiles = pick_tiles(tab[tab["frame"] == f], lambda y, x: float(bg[y:y + TILE, x:x + TILE].mean()), valid_yx)
    zoom(raw, kept, rej, f, tiles, fig_dir / f"{vid}_m2_zoom.png")
    fs = pd.read_csv(io.data_dir(cfg, "interim", "pre", f"{vid}_framestats.csv"))
    fs_mean = (float(fs["frame_mean_gl"].iloc[:300].mean()), float(fs["frame_mean_gl"].iloc[-300:].mean()))
    counts(tab, edges, kept.shape[0], fig_dir / f"{vid}_m2_counts.png", cfg, fs_mean)
    control(ctrl, fig_dir / f"{vid}_m2_control.png")
    print("wrote", ", ".join(f"{vid}_m2_{n}.png" for n in ("overview", "zoom", "counts", "control")), "to figures/")
    for name, y, x, info in tiles:
        print(f"  tile {name}: y{y} x{x}, bg {info['bg']:.0f} gl, kept {info['kept']}, artifact rejections {info['artifact']}")


if __name__ == "__main__":
    main()
