"""P0 checkpoint figures, rebuilt from the tables p0_prepare.py wrote.

    python scripts/make_p0_figures.py

figures/p0_fecral_instances.png   six published-test images, one per group, with every labeled defect outline (colored by the
                                  original class); below each, a 160 px window at 5x on the densest spot
figures/p0_shen_boxes.png         four of the six Shen test frames (spread over the dose range) with their expert boxes
figures/p0_size_hist.png          defect size: FeCrAl equivalent diameter in px and in nm by class, and bounding-box size in nm
                                  for FeCrAl vs Shen (the domain gap in scale)

Reads data/interim/p0/{fecral,shen}/*.parquet, images from the zip / the Shen folders. Images are read one at a time.
"""

import json
import zipfile

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle

from defects import io

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, GREEN, VIOLET = "#2a78d6", "#eb6834", "#008300", "#4a3aa7"
CLS_COLOR = {"loop100": BLUE, "loop111": ORANGE, "black_dot": GREEN}           # histograms
CLS_LINE = {"loop100": "#00e5ff", "loop111": "#ff8000", "black_dot": "#ff3df0"}  # outlines on gray images need bright colors
CLS_LABEL = {"loop100": "<100> loop", "loop111": "<111> loop", "black_dot": "black dot"}
ZOOM, UP = 160, 5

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


def _pick_images(images: pd.DataFrame) -> list[str]:
    """Rule: the test groups with the most test images (ties by name), in each the image with the median instance count."""
    t = images[images.split == "test"]
    groups = t.group.value_counts().rename_axis("g").reset_index(name="n").sort_values(["n", "g"], ascending=[False, True]).g[:6]
    out = []
    for g in groups:
        a = t[t.group == g].sort_values(["n_instances", "image"])
        out.append(a.image.iloc[(len(a) - 1) // 2])
    return out


def _densest_window(cx, cy, shape, size=ZOOM, step=16):
    h, w = shape
    best, at = -1, (0, 0)
    for y in range(0, max(h - size, 0) + 1, step):
        for x in range(0, max(w - size, 0) + 1, step):
            n = int(((cx >= x) & (cx < x + size) & (cy >= y) & (cy < y + size)).sum())
            if n > best:
                best, at = n, (x, y)
    return at


def fecral_instances(cfg, z, variant):
    d = io.data_dir(cfg, "interim", "p0", "fecral")
    images, inst = pd.read_parquet(d / "images.parquet"), pd.read_parquet(d / "instances.parquet")
    names = _pick_images(images)
    fig, axs = plt.subplots(2, 6, figsize=(24, 8.6), gridspec_kw={"hspace": 0.04, "wspace": 0.03})
    for k, fn in enumerate(names):
        row = images[images.image == fn].iloc[0]
        pub = "train" if row.published_split == "train" else "val"
        gray = cv2.imdecode(np.frombuffer(z.read(f"datasets/{variant}/{pub}/{fn}"), np.uint8), cv2.IMREAD_GRAYSCALE)
        a = inst[inst.image == fn]
        h, w = gray.shape
        x0, y0 = _densest_window(a.cx.to_numpy(), a.cy.to_numpy(), gray.shape)
        for r, ax in enumerate(axs[:, k]):
            ax.imshow(gray, cmap="gray", extent=(0, w, h, 0), interpolation="nearest" if r else "bilinear")
            for p in a.itertuples():
                ax.add_patch(Polygon(np.array(json.loads(p.polygon)), closed=True, fill=False, ec=CLS_LINE[p.cls], lw=0.5 if r == 0 else 1.1))
            _bare(ax)
        axs[0, k].add_patch(Rectangle((x0, y0), ZOOM, ZOOM, fill=False, ec="white", lw=1.2, ls="--"))
        axs[1, k].set_xlim(x0, x0 + ZOOM)
        axs[1, k].set_ylim(y0 + ZOOM, y0)
        c = a.cls.value_counts()
        axs[0, k].set_title(f"{fn}\n{row.group} · {row.nm_per_px:.3f} nm/px\n{len(a)} defects (<100>/<111>/dot: "
                            f"{c.get('loop100', 0)}/{c.get('loop111', 0)}/{c.get('black_dot', 0)})", fontsize=8.5, color=INK2, linespacing=1.35)
    handles = [plt.Line2D([], [], color=CLS_LINE[c], lw=2, label=CLS_LABEL[c]) for c in CLS_LINE]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.suptitle("FeCrAl STEM, published test split: expert outlines per defect (top: whole image; bottom: 160 px window at 5x, marked by the dashed box)",
                 fontsize=12, y=0.97)
    out = io.REPO_ROOT / "figures" / "p0_fecral_instances.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    io.write_sidecar(out, {"images": names, "rule": "six test groups with the most test images, median-count image in each",
                           "variant": variant}, [d / "images.parquet", d / "instances.parquet"])
    return out


def shen_boxes(cfg):
    d = io.data_dir(cfg, "interim", "p0", "shen")
    fr, bx = pd.read_parquet(d / "frames.parquet"), pd.read_parquet(d / "boxes.parquet")
    frames = [120, 472, 824, 1175]                 # four of the six test frames, spread over dose (821 sits next to 824, 999 is the sixth)
    root = io.REPO_ROOT / "data/external/shen_insitu/Training_and_Testing_Dataset/TEST"
    fig, axs = plt.subplots(2, 2, figsize=(15, 10.8), gridspec_kw={"hspace": 0.06, "wspace": 0.02})
    for ax, f in zip(axs.ravel(), frames):
        im = cv2.imread(str(root / f"Frame{f}.jpg"), cv2.IMREAD_GRAYSCALE)
        h, w = im.shape
        ax.imshow(im, cmap="gray", extent=(0, w, h, 0))
        b = bx[(bx.frame == f) & (bx.split == "test")]
        for r in b.itertuples():
            ax.add_patch(Rectangle((r.x0, r.y0), r.w_px, r.h_px, fill=False, ec="#00e5ff", lw=0.8))
        row = fr[(fr.frame == f) & (fr.split == "test")].iloc[0]
        ax.set_title(f"frame {f} · {row.dpa:.2f} dpa · {len(b)} boxes", fontsize=11, color=INK2)
        _bare(ax)
    fig.suptitle("Shen et al. in-situ FeCrAl video, test frames: expert bounding boxes (single class), 1344 x 962 px at 0.372 nm/px", fontsize=12, y=0.93)
    out = io.REPO_ROOT / "figures" / "p0_shen_boxes.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    io.write_sidecar(out, {"frames": frames}, [d / "frames.parquet", d / "boxes.parquet", root])
    return out


def size_hist(cfg):
    df = io.data_dir(cfg, "interim", "p0", "fecral")
    ds = io.data_dir(cfg, "interim", "p0", "shen")
    inst, bx = pd.read_parquet(df / "instances.parquet"), pd.read_parquet(ds / "boxes.parquet")
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"wspace": 0.28})
    bins_px = np.logspace(np.log10(2), np.log10(200), 50)
    bins_nm = np.logspace(np.log10(0.5), np.log10(120), 50)
    for c in CLS_COLOR:
        a = inst[inst.cls == c]
        axs[0].hist(a.eq_diam_px, bins=bins_px, histtype="step", lw=1.8, color=CLS_COLOR[c], label=f"{CLS_LABEL[c]} (n={len(a)}, median {a.eq_diam_px.median():.1f} px)")
        axs[1].hist(a.eq_diam_nm, bins=bins_nm, histtype="step", lw=1.8, color=CLS_COLOR[c], label=f"{CLS_LABEL[c]} (median {a.eq_diam_nm.median():.1f} nm)")
    axs[0].set_xlabel("equivalent diameter (px), polygon area")
    axs[1].set_xlabel("equivalent diameter (nm), px x nm/px of the image")
    for ax in axs[:2]:
        ax.set_xscale("log")
        ax.set_ylabel("defects")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.3)                     # headroom so the legend sits above the data
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    # bounding-box size, comparable between the two datasets
    sh = bx.size_nm
    fe = inst.bbox_size_nm
    bins = np.logspace(np.log10(0.5), np.log10(120), 50)
    axs[2].hist(fe, bins=bins, histtype="step", lw=1.8, color=BLUE, weights=np.full(len(fe), 1 / len(fe)), label=f"FeCrAl STEM polygons (n={len(fe)}, median {fe.median():.1f} nm)")
    axs[2].hist(sh, bins=bins, histtype="step", lw=1.8, color=ORANGE, weights=np.full(len(sh), 1 / len(sh)), label=f"Shen video boxes (n={len(sh)}, median {sh.median():.1f} nm)")
    axs[2].set_xscale("log")
    axs[2].set_xlabel("bounding-box size sqrt(w x h) (nm)")
    axs[2].set_ylabel("fraction of defects")
    axs[2].set_ylim(top=axs[2].get_ylim()[1] * 1.3)
    axs[2].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Defect size: FeCrAl STEM stills (px depend on magnification: 0.14 to 0.88 nm/px) and the Shen video (0.372 nm/px)", fontsize=12, y=1.02)
    out = io.REPO_ROOT / "figures" / "p0_size_hist.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    io.write_sidecar(out, {"bins": 50}, [df / "instances.parquet", ds / "boxes.parquet"])
    return out


if __name__ == "__main__":
    cfg = io.load_config()
    variant = json.loads((io.REPO_ROOT / "data/processed/p0/splits.json").read_text())["variant"]
    z = zipfile.ZipFile(io.REPO_ROOT / "data/external/fecral_stem/datasets.zip")
    for f in (fecral_instances(cfg, z, variant), shen_boxes(cfg), size_hist(cfg)):
        print(f)
