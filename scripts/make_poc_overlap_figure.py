"""Figure: how S3 scores a link, on one defect in two consecutive frames.

    python scripts/make_poc_overlap_figure.py [--config configs/poc.yaml] [--source-node N] [--out PATH]

Three panels, no text except a two-entry legend under the row:

  1  the defect in frame t: the stabilized ROI frame (a window around the defect, every pixel a block) with the S2 outline, drawn
     as the ring of pixels just outside the region, as in the other figures
  2  the same defect in frame t + 1, with its S2 outline
  3  the two outlines laid over each other on a plain background: the pixels in both outlines in blue (the overlap), the pixels
     in only one of them in orange (the rest). S3's link cost is 1 - overlap / (overlap + rest), the "intersection over union"

The defect is a real link of the S3 track graph (an edge of type `link` between consecutive frames) from a track spanning at least
features.min_len frames, with outlines of 100-250 px, away from the ROI edge, and the overlap closest to 0.6 (so both colours are
visible and the number is typical: the median link overlaps 0.74). `--source-node` names another link by the node id of its
frame-t end. The overlap is recomputed here from the two masks and checked against the one S3 stored.

Reads   data/poc/<id>/S0_stabilize/stack.zarr, S2_outlines/labels.zarr, S3_tracks/nodes.parquet, edges.parquet
Writes  figures/poc_S3_overlap.png (or --out) and a .json sidecar that records the nodes, frames and the overlap
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from skimage.segmentation import find_boundaries

from defects import io
from defects.poc import common

INK, SURFACE = "#0b0b0b", "#fcfcfb"
BLUE, ORANGE, VIOLET = "#2a78d6", "#eb6834", "#4a3aa7"         # overlap, rest, and the outlines of panels 1-2 (not either of the first two)

plt.rcParams.update({"figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "font.size": 13})


def pick_link(nodes: pd.DataFrame, edges: pd.DataFrame, min_span: int, shape: tuple[int, int], area=(100, 250), margin=25,
              target=0.6, iou_range=(0.45, 0.75)) -> pd.Series:
    """The link to draw: a frame-to-frame `link` edge on a track of at least `min_span` frames, both outlines with an area in `area`
    and the source centroid at least `margin` px from the ROI edge, whose overlap is within `iou_range`; the one closest to
    `target`, the lowest node id first on a tie. Returns the row of the merged table (s_* = frame t, t_* = frame t + 1)."""
    span = nodes.groupby("track_id")["frame"].agg(lambda f: f.max() - f.min() + 1)
    n = nodes.assign(span=nodes["track_id"].map(span))
    links = edges[(edges["type"] == "link") & (edges["dt"] == 1) & edges["iou"].notna()]
    m = links.merge(n.add_prefix("s_"), left_on="source", right_on="s_node_id").merge(n.add_prefix("t_"), left_on="target", right_on="t_node_id")
    h, w = shape
    ok = m[(m["s_span"] >= min_span) & m["s_area"].between(*area) & m["t_area"].between(*area) & m["iou"].between(*iou_range)
           & m["s_y"].between(margin, h - margin) & m["s_x"].between(margin, w - margin)]
    if ok.empty:
        raise ValueError("no link fits the selection rules; name one with --source-node")
    ok = ok.assign(gap=(ok["iou"] - target).abs()).sort_values(["gap", "source"])
    return ok.iloc[0]


def overlap_parts(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Two boolean masks -> (pixels in both, pixels in only one, intersection over union)."""
    both, either = a & b, a | b
    return both, either & ~both, float(both.sum() / either.sum())


def window(a: np.ndarray, b: np.ndarray, shape: tuple[int, int], pad=10, min_side=40) -> tuple[int, int, int, int]:
    """A square (y0, y1, x0, x1) around both masks, `pad` px of margin, at least `min_side` wide, moved to lie inside the ROI."""
    ys, xs = np.nonzero(a | b)
    side = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) + 2 * pad
    side = int(min(max(side, min_side), *shape))
    cy, cx = (ys.min() + ys.max() + 1) // 2, (xs.min() + xs.max() + 1) // 2
    y0 = int(np.clip(cy - side // 2, 0, shape[0] - side))
    x0 = int(np.clip(cx - side // 2, 0, shape[1] - side))
    return y0, y0 + side, x0, x0 + side


def bare(ax, win):
    y0, y1, x0, x1 = win
    ax.set_xlim(x0 - 0.5, x1 - 0.5)
    ax.set_ylim(y1 - 0.5, y0 - 0.5)
    ax.axis("off")


def fill(ax, mask, colour, extent):
    rgba = np.zeros(mask.shape + (4,), np.float32)
    rgba[mask] = matplotlib.colors.to_rgba(colour)
    ax.imshow(rgba, interpolation="nearest", extent=extent)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/poc.yaml")
    ap.add_argument("--source-node", type=int, default=None, help="node id of the frame-t end of the link to draw")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    s0, s2, s3 = (common.stage_dir(cfg, s) for s in ("S0", "S2", "S3"))
    inputs = [s0 / "stack.zarr", s2 / "labels.zarr", s3 / "nodes.parquet", s3 / "edges.parquet"]
    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing; run `python scripts/run_poc.py --from S0` first")
    stack, labels = io.open_stack(inputs[0]), io.open_stack(inputs[1])
    nodes, edges = pd.read_parquet(inputs[2]), pd.read_parquet(inputs[3])
    shape = tuple(stack.shape[1:])

    if args.source_node is None:
        row = pick_link(nodes, edges, cfg["features"]["min_len"], shape)
    else:
        links = edges[(edges["source"] == args.source_node) & (edges["type"] == "link") & (edges["dt"] == 1)]
        if links.empty:
            raise SystemExit(f"node {args.source_node} has no frame-to-frame link edge")
        n = nodes.set_index("node_id")
        e = links.iloc[0]
        row = pd.Series({"source": e["source"], "target": e["target"], "iou": e["iou"], "s_frame": n.loc[e["source"], "frame"],
                         "t_frame": n.loc[e["target"], "frame"], "s_label": n.loc[e["source"], "label"], "t_label": n.loc[e["target"], "label"],
                         "s_track_id": n.loc[e["source"], "track_id"]})
    t, t1 = int(row["s_frame"]), int(row["t_frame"])
    a = np.asarray(labels[t]) == int(row["s_label"])
    b = np.asarray(labels[t1]) == int(row["t_label"])
    both, rest, iou = overlap_parts(a, b)
    if np.isfinite(row["iou"]) and abs(iou - row["iou"]) > 1e-6:
        raise RuntimeError(f"overlap from the masks ({iou:.6f}) differs from the one S3 stored ({row['iou']:.6f})")

    win = window(a, b, shape)
    y0, y1, x0, x1 = win
    sl = (slice(y0, y1), slice(x0, x1))
    extent = (x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5)
    imgs = [np.asarray(stack[k], np.float32)[sl] for k in (t, t1)]
    lo, hi = np.percentile(np.concatenate([i.ravel() for i in imgs]), [1, 99])

    cell = 5.0
    fig, axes = plt.subplots(1, 3, figsize=(3 * cell, cell + 0.5), gridspec_kw={"left": 0, "right": 1, "top": 1, "bottom": 0.5 / (cell + 0.5), "wspace": 0.02})
    for ax, img, mask in zip(axes[:2], imgs, (a, b)):
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest", extent=extent)
        fill(ax, find_boundaries(mask[sl], mode="outer"), VIOLET, extent)               # the same pixel outline as every other figure
    axes[2].imshow(np.full(both[sl].shape, 0.92), cmap="gray", vmin=0, vmax=1, extent=extent)          # a backdrop, so the panel has an edge
    fill(axes[2], both[sl], BLUE, extent)
    fill(axes[2], rest[sl], ORANGE, extent)
    for ax in axes:
        bare(ax, win)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=6, label="overlap"), Line2D([], [], color=ORANGE, lw=6, label="no overlap")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))

    out = Path(args.out) if args.out else io.REPO_ROOT / "figures" / "poc_S3_overlap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    io.write_sidecar(out, {"poc_config": args.config, "source_node": int(row["source"])}, inputs,
                     extra={"target_node": int(row["target"]), "track_id": int(row["s_track_id"]), "frame": t, "next_frame": t1,
                            "window_yx": [y0, y1, x0, x1], "area_t": int(a.sum()), "area_t1": int(b.sum()), "overlap_px": int(both.sum()),
                            "rest_px": int(rest.sum()), "iou": iou})
    print(f"wrote {out}\n  link {int(row['source'])} -> {int(row['target'])}, track {int(row['s_track_id'])}, frames {t} -> {t1}, window y {y0}-{y1} x {x0}-{x1}\n"
          f"  areas {int(a.sum())} and {int(b.sum())} px, overlap {int(both.sum())} px, rest {int(rest.sum())} px, intersection over union {iou:.3f}")


if __name__ == "__main__":
    main()
