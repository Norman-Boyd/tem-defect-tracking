"""M1 checkpoint figures, rebuilt from the files run_preprocess.py wrote.

    python scripts/make_m1_figures.py

figures/<id>_m1_montage.png     before (stabilized) vs after (preprocessed z), full frames
figures/<id>_m1_zoom.png        the same at native resolution on two regions x two frames
figures/<id>_m1_histogram.png   z histogram vs N(0,1), and the same split by local background brightness
figures/<id>_m1_framestats.png  per-frame centre/scale of z, and the noise scales in gray levels over time

Only a few dozen frames are read (memory-mapped / zarr); no stack is loaded.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from defects import io
from defects import preprocess as pp

# Validated with the dataviz skill's validate_palette.py (light mode): categorical slots 1-2 pass; the three-step
# blue ramp passes as an ordinal ramp.
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, GREEN, VIOLET = "#2a78d6", "#eb6834", "#008300", "#4a3aa7"
RAMP = ["#86b6ef", "#3987e5", "#184f95"]          # dark -> mid -> bright background (ordinal: light = dark region)
Z_RANGE = (-2.0, 6.0)                            # display range of z, in sigma

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})


def _bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def montage(cfg, before, after, out: Path) -> None:
    mc = cfg["montage"]
    n = before.shape[0]
    idx = np.unique(np.linspace(0, n - 1, mc["n_frames"]).round().astype(int))
    fig, ax = plt.subplots(2, len(idx), figsize=(5 * len(idx), 10.9), squeeze=False)
    raw = [np.asarray(before[i]) for i in idx]
    lo, hi = np.percentile(np.concatenate([f[::4, ::4].ravel() for f in raw]), mc["percentile"])
    for c, (i, f) in enumerate(zip(idx, raw)):
        ax[0, c].imshow(f, cmap="gray", vmin=lo, vmax=hi, interpolation="antialiased")
        ax[1, c].imshow(np.asarray(after[i]), cmap="gray", vmin=Z_RANGE[0], vmax=Z_RANGE[1], interpolation="antialiased")
        ax[0, c].set_title(f"frame {i}", loc="left", fontsize=12)
        _bare(ax[0, c])
        _bare(ax[1, c])
    ax[0, 0].set_ylabel("before: stabilized", fontsize=12, color=INK)
    ax[1, 0].set_ylabel("after: z (defects bright)", fontsize=12, color=INK)
    p = cfg["preprocess"]
    fig.suptitle(f"{cfg['dev_clip']['id']}: background {p['background']} (sigma {p['bg_sigma_px']} px), denoise {p['denoise_sigma_px']} px, "
                 f"normalize {p['normalize']} ({p['local_block_px']} px blocks). Top grey range [{lo:.0f}, {hi:.0f}] gray levels; "
                 f"bottom [{Z_RANGE[0]:g}, {Z_RANGE[1]:g}] sigma.", color=INK2, fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def zoom(cfg, before, after, out: Path) -> None:
    crops = [("bright band", 0, (150, 342, 300, 492)), ("dark dense", 0, (30, 222, 650, 842)),
             ("bright band", 2000, (150, 342, 300, 492)), ("dark dense", 2000, (30, 222, 650, 842))]
    fig, ax = plt.subplots(2, 4, figsize=(20, 10.4))
    for c, (name, t, (y0, y1, x0, x1)) in enumerate(crops):
        b = np.asarray(before[t])[y0:y1, x0:x1]
        lo, hi = np.percentile(b, [0.5, 99.5])
        ax[0, c].imshow(b, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax[1, c].imshow(np.asarray(after[t])[y0:y1, x0:x1], cmap="gray", vmin=Z_RANGE[0], vmax=Z_RANGE[1], interpolation="nearest")
        ax[0, c].set_title(f"{name}, frame {t}, y{y0}:{y1} x{x0}:{x1}", loc="left", fontsize=11)
        _bare(ax[0, c])
        _bare(ax[1, c])
    ax[0, 0].set_ylabel("before (own grey range)", fontsize=12, color=INK)
    ax[1, 0].set_ylabel(f"after: z, same range [{Z_RANGE[0]:g}, {Z_RANGE[1]:g}] sigma everywhere", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def histogram(cfg, before, after, valid, out: Path, n_frames=24) -> dict:
    n = before.shape[0]
    idx = np.linspace(0, n - 1, n_frames).round().astype(int)
    zs, tercile = [], []
    for t in idx:
        f = np.asarray(before[t], np.float32)
        bg = ndi.gaussian_filter(f, cfg["preprocess"]["bg_sigma_px"])[valid][::3, ::3]
        zs.append(np.asarray(after[t])[valid][::3, ::3].ravel())
        tercile.append(bg.ravel())
    z, bgv = np.concatenate(zs), np.concatenate(tercile)
    q = np.percentile(bgv, [33.3, 66.7])
    grp = np.digitize(bgv, q)
    bins = np.linspace(-8, 8, 161)
    centers = 0.5 * (bins[1:] + bins[:-1])
    gauss = np.exp(-centers**2 / 2) / np.sqrt(2 * np.pi)

    def dens(x):
        return np.histogram(x, bins=bins, density=True)[0]

    st = {"n_pixels": int(z.size), "median": float(np.median(z)), "mad_sigma": pp.mad_sigma(z),
          "frac_gt3": float((z > 3).mean()), "frac_gt4": float((z > 4).mean()), "frac_gt5": float((z > 5).mean()),
          "frac_lt_m3": float((z < -3).mean()), "frac_lt_m4": float((z < -4).mean()), "frac_lt_m5": float((z < -5).mean()),
          "gauss_frac_gt3": 0.00135, "gauss_frac_gt4": 3.17e-5, "gauss_frac_gt5": 2.87e-7}

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.8), constrained_layout=True)
    ax[0].plot(centers, gauss, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    ax[0].plot(centers, dens(z), color=BLUE, linewidth=1.6)
    ax[0].annotate("N(0, 1)", (-4.2, 0.0012), color=INK2, fontsize=9)
    ax[0].annotate("all pixels", (3.4, 0.006), color=INK2, fontsize=9)
    ax[0].set_title(f"z over {n_frames} frames x valid region ({z.size / 1e6:.1f} M pixels)", loc="left", fontsize=11)
    ax[0].set_xlabel("z (noise sigma)")
    ax[0].set_ylabel("density")
    txt = (f"median {st['median']:+.3f}   MAD-sigma {st['mad_sigma']:.3f}\n"
           f"z > 4: {st['frac_gt4']:.2%}   (Gaussian: {st['gauss_frac_gt4']:.4%})\n"
           f"z < -4: {st['frac_lt_m4']:.2%}   (Gaussian: {st['gauss_frac_gt4']:.4%})")
    ax[0].text(0.02, 0.97, txt, transform=ax[0].transAxes, ha="left", va="top", color=INK2, fontsize=9.5, family="monospace")

    names = ["dark third", "middle third", "bright third"]
    ax[1].plot(centers, gauss, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), label="N(0, 1)")
    split = {}
    for g, (nm, col) in enumerate(zip(names, RAMP)):
        zg = z[grp == g]
        split[nm] = {"median": float(np.median(zg)), "mad_sigma": pp.mad_sigma(zg), "frac_gt4": float((zg > 4).mean())}
        ax[1].plot(centers, dens(zg), color=col, linewidth=1.6,
                   label=f"{nm} of background brightness: MAD-sigma {pp.mad_sigma(zg):.2f}, z>4 {np.mean(zg > 4):.2%}")
    ax[1].set_title("Same z, split by local background brightness (Gaussian sigma 30 px of the frame)", loc="left", fontsize=11)
    ax[1].set_xlabel("z (noise sigma)")
    h, lab = ax[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK2)
    for a in ax:
        a.set_yscale("log")
        a.set_ylim(1e-6, 1.0)
        a.set_xlim(-8, 8)
        a.grid(axis="y", color=GRID, linewidth=0.6)
        a.set_axisbelow(True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return {**st, "split_by_brightness": split}


def framestats(fs: pd.DataFrame, out: Path) -> None:
    f = fs["frame"].to_numpy()
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    ax[0].set_title("Normalized z, per frame (valid region): centre and scale should sit at 0 and 1", loc="left", fontsize=11)
    ax[0].plot(f, fs["z_median"], color=BLUE, linewidth=1.2)
    ax[0].plot(f, fs["z_mad_sigma"] - 1, color=ORANGE, linewidth=1.2)
    ax[0].annotate("median of z", (f[-1], fs["z_median"].iloc[-1]), xytext=(6, 0), textcoords="offset points", color=INK2, va="center", fontsize=9)
    ax[0].annotate("MAD-sigma of z, minus 1", (f[-1], fs["z_mad_sigma"].iloc[-1] - 1), xytext=(6, 0), textcoords="offset points", color=INK2, va="center", fontsize=9)
    ax[0].axhline(0, color=AXIS, linewidth=0.8)
    ax[0].set_ylabel("sigma")
    ax[0].legend(["median of z", "MAD-sigma of z, minus 1"], frameon=False, fontsize=9, labelcolor=INK2, loc="center left")
    ax[1].set_title("The noise scales behind the normalization, in gray levels", loc="left", fontsize=11)
    ax[1].fill_between(f, fs["sigma_local_p10"], fs["sigma_local_p90"], color=BLUE, alpha=0.18, linewidth=0)
    ax[1].plot(f, fs["sigma_local_p50"], color=BLUE, linewidth=1.4, label="local sigma, median (band: 10th-90th percentile over the frame)")
    ax[1].plot(f, fs["sigma_global"], color=ORANGE, linewidth=1.4, label="one global MAD sigma per frame (the plan's literal choice)")
    ax[1].set_ylabel("gray levels")
    ax[1].set_xlabel("frame")
    ax[1].set_ylim(bottom=0)
    ax[1].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
    for a in ax:
        a.grid(axis="y", color=GRID, linewidth=0.6)
        a.set_axisbelow(True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = io.load_config(args.config)
    vid = cfg["dev_clip"]["id"]
    figs = io.REPO_ROOT / "figures"
    figs.mkdir(exist_ok=True)
    tif = io.data_dir(cfg, "interim", "stabilized", f"{vid}.tif")
    zarr_path = io.data_dir(cfg, "interim", "pre", f"{vid}.zarr")
    csv = io.data_dir(cfg, "interim", "pre", f"{vid}_framestats.csv")
    import json

    valid = pp.valid_slices(json.loads(Path(str(tif) + ".json").read_text())["stabilization"]["valid_region"]["yx_slice"])
    before, after = io.open_stack(tif), io.open_stack(zarr_path)

    for name, fn in (("montage", lambda o: montage(cfg, before, after, o)), ("zoom", lambda o: zoom(cfg, before, after, o)),
                     ("framestats", lambda o: framestats(pd.read_csv(csv), o))):
        out = figs / f"{vid}_m1_{name}.png"
        fn(out)
        io.write_sidecar(out, cfg["preprocess"], [zarr_path, csv])
        print(f"wrote {out}")
    out = figs / f"{vid}_m1_histogram.png"
    st = histogram(cfg, before, after, valid, out)
    io.write_sidecar(out, cfg["preprocess"], [tif, zarr_path], extra={"histogram_stats": st})
    print(f"wrote {out}")
    print(json.dumps(st, indent=2))


if __name__ == "__main__":
    main()
