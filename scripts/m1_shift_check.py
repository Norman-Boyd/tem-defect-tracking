"""Absolute shift (px) measured on the video after M1, compared with the stack before M1 and with the raw drift.

    python scripts/m1_shift_check.py             # measure (if not already done), write the table, draw the figure
    python scripts/m1_shift_check.py --remeasure

Measures, on data/interim/pre/<id>.zarr (z, after M1), with the same independent estimator stage 0 used for its
residual (band-passed, Tukey-windowed cross-correlation, 0.01 px resolution; stabilize.residual_report):
    to reference   shift between frame 0 (the stage-0 reference) and frame t   -> slow residual drift left in the video
    consecutive    shift between frame t-1 and frame t                          -> frame-to-frame jitter
and puts them next to (a) the same two quantities measured on the stabilized stack *before* M1 (stage-0 residual
CSV), to show whether M1 moved or hid anything, and (b) the magnitude of the shift stage 0 had to apply to the raw
video. All values are |shift| = sqrt(dy^2 + dx^2) in pixels; the signed dy/dx are kept in the table.

Writes data/interim/pre/<id>_m1_shift_check.csv (+ sidecar) and figures/<id>_m1_shift.png (+ sidecar).
"""

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from defects import io, memory, parallel, stabilize

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"      # categorical slots 1, 2 (validated pair); blue = after M1, orange = before M1

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})
UPSAMPLE = 100   # 0.01 px resolution


def mag(dy, dx):
    return np.hypot(dy, dx)


def measure(cfg, zpath, ref: int, workers: int) -> pd.DataFrame:
    z = io.open_stack(zpath)
    n = z.shape[0]
    kw = dict(upsample_factor=UPSAMPLE, workers=workers, method="xcorr")
    print(f"measuring {n - 1} consecutive and {n - 1} to-reference shifts on {zpath.name} ({workers} workers) ...", flush=True)
    t0 = time.time()
    cons = stabilize.pair_shifts(z, [(i - 1, i) for i in range(1, n)], **kw)
    print(f"  consecutive done, {time.time() - t0:.0f}s", flush=True)
    tref = stabilize.pair_shifts(z, [(ref, i) for i in range(n) if i != ref], **kw)
    print(f"  to-reference done, {time.time() - t0:.0f}s", flush=True)
    nan = np.full((1, 2), np.nan)
    cons, tref = np.vstack([nan, cons]), np.insert(tref, ref, np.nan, axis=0)
    return pd.DataFrame({"frame": np.arange(n), "m1_consec_dy": cons[:, 0], "m1_consec_dx": cons[:, 1],
                         "m1_toref_dy": tref[:, 0], "m1_toref_dx": tref[:, 1]})


def table(cfg, zpath, ref, workers, remeasure) -> pd.DataFrame:
    vid = cfg["dev_clip"]["id"]
    sdir = io.data_dir(cfg, "interim", "stabilized")
    out = io.data_dir(cfg, "interim", "pre", f"{vid}_m1_shift_check.csv")
    pre = pd.read_csv(sdir / f"{vid}_residual.csv").rename(columns={
        "consec_dy": "pre_consec_dy", "consec_dx": "pre_consec_dx", "to_ref_dy": "pre_toref_dy", "to_ref_dx": "pre_toref_dx"})
    sh = pd.read_csv(sdir / f"{vid}_shifts.csv")[["frame", "dy", "dx", "was_outlier"]].rename(columns={"dy": "applied_dy", "dx": "applied_dx"})
    if out.exists() and not remeasure:
        print(f"using existing measurement {out.name} (--remeasure to redo)")
        return pd.read_csv(out)
    with memory.MemoryGuard(cfg["memory"]["min_available_gib"], label="M1 shift check") as guard:
        m1 = measure(cfg, zpath, ref, workers)
    df = m1.merge(pre, on="frame").merge(sh, on="frame")
    df.to_csv(out, index=False)
    io.write_sidecar(out, {"estimator": "band-passed windowed cross-correlation", "upsample_factor": UPSAMPLE, "reference": ref},
                     [zpath, sdir / f"{vid}_residual.csv", sdir / f"{vid}_shifts.csv"],
                     extra={"memory": {"min_available_gib": guard.min_available_gib, "peak_pressure_gib": guard.peak_used_gib}})
    return df


def stats(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": int(x.size), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max()),
            "rms": float(np.sqrt((x**2).mean()))}


def summarize(df: pd.DataFrame) -> dict:
    m = {"applied drift (raw video, removed by stage 0)": mag(df.applied_dy, df.applied_dx),
         "to frame 0, after M1": mag(df.m1_toref_dy, df.m1_toref_dx), "to frame 0, before M1": mag(df.pre_toref_dy, df.pre_toref_dx),
         "frame-to-frame, after M1": mag(df.m1_consec_dy, df.m1_consec_dx), "frame-to-frame, before M1": mag(df.pre_consec_dy, df.pre_consec_dx)}
    res = {k: stats(v) for k, v in m.items()}
    for kind, a, b in (("to frame 0", "m1_toref", "pre_toref"), ("frame-to-frame", "m1_consec", "pre_consec")):
        d = np.hypot(df[f"{a}_dy"] - df[f"{b}_dy"], df[f"{a}_dx"] - df[f"{b}_dx"])
        res[f"|after M1 - before M1|, {kind}"] = stats(d)
    return res


def figure(df: pd.DataFrame, out) -> None:
    f = df["frame"].to_numpy()
    applied = mag(df.applied_dy, df.applied_dx)
    m1_ref, pre_ref = mag(df.m1_toref_dy, df.m1_toref_dx), mag(df.pre_toref_dy, df.pre_toref_dx)
    m1_con, pre_con = mag(df.m1_consec_dy, df.m1_consec_dx), mag(df.pre_consec_dy, df.pre_consec_dx)
    roll = lambda x, w=31: pd.Series(x).rolling(w, center=True, min_periods=1).median().to_numpy()  # noqa: E731

    fig, ax = plt.subplots(3, 1, figsize=(11, 11), sharex=True, constrained_layout=True)
    for a in ax:
        a.grid(axis="y", color=GRID, linewidth=0.6)
        a.set_axisbelow(True)
        a.set_ylabel("|shift| (px)")

    # (a) the drift the raw video had
    ax[0].set_title("(a) Absolute shift the raw video had relative to frame 0: what stage 0 removed", loc="left", fontsize=11)
    ax[0].plot(f, applied, color=INK2, linewidth=1.5)
    k = int(np.nanargmax(applied))
    ax[0].annotate(f"max {applied.iloc[k]:.1f} px at frame {k}", (k, applied.iloc[k]), xytext=(0, 8), textcoords="offset points",
                   color=INK2, fontsize=9, ha="center")
    ax[0].set_ylim(0, applied.max() * 1.12)

    # (b) residual relative to frame 0, clipped so the 0.1-1 px structure is visible
    top = 1.5
    ax[1].set_title("(b) Residual absolute shift relative to frame 0, measured on the video (slow drift left over)", loc="left", fontsize=11)
    ax[1].plot(f, pre_ref, color=ORANGE, linewidth=1.8, alpha=0.9, label="before M1 (stabilized stack)")
    ax[1].plot(f, m1_ref, color=BLUE, linewidth=1.0, label="after M1 (the z video)")
    ax[1].axhline(np.nanmedian(m1_ref), color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), label=f"median after M1: {np.nanmedian(m1_ref):.2f} px")
    ax[1].set_ylim(0, top)
    for t in np.nonzero(np.nan_to_num(m1_ref) > top)[0][:1]:
        ax[1].annotate(f"off scale: {np.nanmax(m1_ref):.1f} px at frame {int(np.nanargmax(m1_ref))}", (t, top), xytext=(14, -14),
                       textcoords="offset points", color=INK2, fontsize=9, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    fl = f[df["was_outlier"].to_numpy(bool)]
    ax[1].plot(fl, np.zeros(len(fl)), "|", color=INK2, markersize=7, clip_on=False, label="stage-0 registration failed (interpolated)")
    ax[1].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")

    # (c) frame-to-frame, log scale: raw values faint, 31-frame rolling median bold
    ax[2].set_title("(c) Residual absolute shift between consecutive frames, measured on the video (log scale)", loc="left", fontsize=11)
    ax[2].plot(f, m1_con, color=BLUE, linewidth=0.6, alpha=0.3, label="after M1, every frame")
    ax[2].plot(f, roll(pre_con), color=ORANGE, linewidth=2.2, alpha=0.9, label="before M1, 31-frame rolling median")
    ax[2].plot(f, roll(m1_con), color=BLUE, linewidth=1.2, label="after M1, 31-frame rolling median")
    ax[2].axhline(np.nanmedian(m1_con), color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), label=f"median after M1: {np.nanmedian(m1_con):.3f} px")
    ax[2].axhline(0.01, color=AXIS, linewidth=1.0, label="estimator resolution: 0.01 px")
    ax[2].set_yscale("log")
    ax[2].set_ylim(0.005, 8)
    ax[2].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left", ncol=2)
    ax[2].set_xlabel("frame")
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--remeasure", action="store_true")
    args = ap.parse_args()
    cfg = io.load_config(args.config)
    vid = cfg["dev_clip"]["id"]
    zpath = io.data_dir(cfg, "interim", "pre", f"{vid}.zarr")
    df = table(cfg, zpath, cfg["stabilize"]["reference"], args.workers or parallel.default_workers(), args.remeasure)

    res = summarize(df)
    print(f"\n{'|shift| in px':58s} {'median':>8s} {'p95':>8s} {'max':>8s} {'rms':>8s}")
    for k, v in res.items():
        print(f"{k:58s} {v['median']:8.3f} {v['p95']:8.3f} {v['max']:8.3f} {v['rms']:8.3f}")
    figs = io.REPO_ROOT / "figures"
    figs.mkdir(exist_ok=True)
    out = figs / f"{vid}_m1_shift.png"
    figure(df, out)
    io.write_sidecar(out, {"estimator": "band-passed windowed cross-correlation", "upsample_factor": UPSAMPLE},
                     [io.data_dir(cfg, "interim", "pre", f"{vid}_m1_shift_check.csv")], extra={"summary_px": res})
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
