"""Stage 0 checkpoint figures, rebuilt from the files run_stabilize.py wrote (never from in-memory state).

    python scripts/make_stage0_figures.py

figures/<id>_stage0_montage.png        raw vs stabilized, `montage.n_frames` evenly spaced frames, one shared grey range
figures/<id>_stage0_drift_residual.png applied drift, then residual motion after stabilization (px)

Only a handful of frames are ever read (memory-mapped); the stack is not loaded.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from defects import io

# Validated with the dataviz skill's validate_palette (light mode, adjacent pairs: all checks pass).
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, GREEN, VIOLET = "#2a78d6", "#eb6834", "#008300", "#4a3aa7"   # categorical slots 1, 2, 6, 7

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})


def montage(cfg, raw, stab, out: Path, summary: dict) -> None:
    mc = cfg["montage"]
    n = raw.shape[0]
    idx = np.unique(np.linspace(0, n - 1, mc["n_frames"]).round().astype(int))
    rows = [("raw (decoded)", [raw[i] for i in idx]), ("stabilized", [stab[i] for i in idx])]
    sample = np.concatenate([f[::4, ::4].ravel() for _, fr in rows for f in fr])
    lo, hi = np.percentile(sample, mc["percentile"])
    h, w = raw.shape[1:]
    fig, axes = plt.subplots(len(rows), len(idx), figsize=(5 * len(idx), 5 * len(rows) + 0.9), squeeze=False)
    for r, (name, frames) in enumerate(rows):
        for c, (i, f) in enumerate(zip(idx, frames)):
            ax = axes[r, c]
            ax.imshow(f, cmap="gray", vmin=lo, vmax=hi, interpolation="antialiased")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(f"frame {i}", color=INK, fontsize=12, loc="left")
        axes[r, 0].set_ylabel(name, color=INK, fontsize=12)
    v = summary["valid_region"]["yx_slice"]
    fig.suptitle(f"{cfg['dev_clip']['id']}: {len(idx)} of {n} frames, {h}x{w} px, grey range [{lo:.0f}, {hi:.0f}] "
                 f"(percentiles {mc['percentile']}) shared by every tile", color=INK2, fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.005, f"Stabilized frames are reflect-padded outside rows/cols [y0:y1, x0:x1] = {v}; "
             "scale unknown (nm_per_px not set), so no scale bar.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def _panel(ax, title, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def drift_residual(shifts: pd.DataFrame, resid: pd.DataFrame, out: Path) -> None:
    f = shifts["frame"].to_numpy()
    cm, tm = np.hypot(resid["consec_dy"], resid["consec_dx"]), np.hypot(resid["to_ref_dy"], resid["to_ref_dx"])
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True, constrained_layout=True)

    _panel(ax[0], "Drift applied by the stabilizer (shift that registers each frame onto frame 0)", "shift (px)")
    for col, color, name in (("dy", BLUE, "dy (rows)"), ("dx", ORANGE, "dx (cols)")):
        ax[0].plot(f, shifts[col], color=color, linewidth=1.5, label=name)
        ax[0].annotate(name, (f[-1], shifts[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                       color=INK2, va="center", fontsize=9)
    out_f = f[shifts["was_outlier"].to_numpy()]
    if len(out_f):
        ax[0].plot(out_f, np.full(len(out_f), ax[0].get_ylim()[0]), "|", color=INK2, markersize=8,
                   label="frames where registration failed (interpolated)")
    ax[0].legend(frameon=False, loc="best", fontsize=9, labelcolor=INK2)

    _panel(ax[1], "Residual frame-to-frame motion after stabilization: the noise floor for per-frame motion", "|shift| (px)")
    ax[1].plot(f, cm, color=GREEN, linewidth=1.0)
    med = float(np.nanmedian(cm))
    ax[1].axhline(med, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax[1].annotate(f"median {med:.3f} px", (f[0], med), xytext=(4, 4), textcoords="offset points", color=INK2, fontsize=9)

    _panel(ax[2], "Residual motion relative to frame 0 after stabilization (slow drift left over)", "|shift| (px)")
    ax[2].plot(f, tm, color=VIOLET, linewidth=1.0)
    med = float(np.nanmedian(tm))
    ax[2].axhline(med, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax[2].annotate(f"median {med:.3f} px", (f[0], med), xytext=(4, 4), textcoords="offset points", color=INK2, fontsize=9)
    ax[2].set_xlabel("frame")
    for a in ax[1:]:
        a.set_ylim(bottom=0)
    ax[0].margins(x=0.02)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = io.load_config(args.config)
    vid = cfg["dev_clip"]["id"]
    figs = io.REPO_ROOT / "figures"
    figs.mkdir(exist_ok=True)

    decoded = io.data_dir(cfg, "interim", "decoded", f"{vid}.npy")
    sdir = io.data_dir(cfg, "interim", "stabilized")
    tif = sdir / f"{vid}.tif"
    summary = json.loads(Path(str(tif) + ".json").read_text())["stabilization"]
    raw, stab = io.open_stack(decoded), io.open_stack(tif)

    out = figs / f"{vid}_stage0_montage.png"
    montage(cfg, raw, stab, out, summary)
    io.write_sidecar(out, cfg["montage"], [decoded, tif])
    print(f"wrote {out}")

    shifts, resid = pd.read_csv(sdir / f"{vid}_shifts.csv"), pd.read_csv(sdir / f"{vid}_residual.csv")
    out = figs / f"{vid}_stage0_drift_residual.png"
    drift_residual(shifts, resid, out)
    io.write_sidecar(out, {}, [sdir / f"{vid}_shifts.csv", sdir / f"{vid}_residual.csv"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
