"""POC spot check: play 30 random track segments as clips with their outlines and mark each one.

    python scripts/spot_check.py                  # sample (seed 0) if there is no sample yet, then review the unmarked clips
    python scripts/spot_check.py --summary        # print the counts so far, no window
    python scripts/spot_check.py --resample 1     # draw a new sample with seed 1 (discards the old sample and the verdicts)

In the window each clip loops. The orange outline is the track being judged, grey outlines are the other regions. Press

    1  good           the right defect, the outline roughly right, no ID swap
    2  outline wrong  the track is on a defect but the outline is clearly off
    3  ID swap        the outline jumps to another defect, or follows two defects
    4  not a defect   noise, texture or an artifact
    space  pause / play    b  back one clip    q  save and quit

Each key saves immediately to data/poc/<id>/S3_tracks/spot_check.csv and moves to the next clip, so you can stop and resume.
The sample (spot_check_sample.csv) is frozen once drawn. See defects.poc.spot_check for what a "segment" is and which ones
are sampled. The counts are printed at the end (and by --summary).
"""

import argparse
import json

import numpy as np
import pandas as pd

from defects import io
from defects.poc import common, spot_check

FPS = 6


def _prepare_qt() -> None:
    """Same WSLg workarounds as draw_ignore.py (xcb platform, the env's xcb libraries, PyOpenGL on GLX)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("draw_ignore", io.REPO_ROOT / "scripts" / "draw_ignore.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._prepare_qt()


def print_summary(verdicts: pd.DataFrame, n_sample: int) -> dict:
    c = spot_check.counts(verdicts)
    print(f"\nspot check: {c['marked']} of {n_sample} marked")
    for k in spot_check.VERDICTS.values():
        print(f"  {k:<14} {c[k]:3d}" + (f"  ({100 * c[k] / c['marked']:.0f}%)" if c["marked"] else ""))
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/poc.yaml")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample", type=int, default=None, metavar="SEED", help="draw a new sample with this seed and clear the verdicts")
    ap.add_argument("--summary", action="store_true", help="print the counts and exit")
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    s0, s2, s3 = (common.stage_dir(cfg, s) for s in ("S0", "S2", "S3"))
    sample_path, verdict_path = s3 / "spot_check_sample.csv", s3 / "spot_check.csv"
    nodes = pd.read_parquet(s3 / "nodes.parquet")

    if args.resample is not None or not sample_path.exists():
        seed = args.seed if args.resample is None else args.resample
        sample = spot_check.sample_segments(nodes, cfg["features"]["min_len"], args.n, seed)
        sample.to_csv(sample_path, index=False)
        if verdict_path.exists():
            verdict_path.unlink()
        io.write_sidecar(sample_path, {"n": args.n, "seed": seed, "min_len": cfg["features"]["min_len"]}, [s3 / "nodes.parquet"])
        print(f"drew a sample of {len(sample)} tracks (seed {seed}) -> {sample_path}")
    sample = pd.read_csv(sample_path)
    verdicts = spot_check.load_verdicts(verdict_path)
    if args.summary:
        print_summary(verdicts, len(sample))
        return
    todo = sample[~sample["track_id"].isin(verdicts["track_id"])].reset_index(drop=True)
    if todo.empty:
        print("every clip in the sample is marked")
        print_summary(verdicts, len(sample))
        return

    stack, labels = io.open_stack(s0 / "stack.zarr"), io.open_stack(s2 / "labels.zarr")
    _prepare_qt()
    import napari
    from napari.utils.colormaps import DirectLabelColormap
    from qtpy.QtCore import QTimer
    from qtpy.QtWidgets import QLabel

    state = {"i": 0, "playing": True}
    lo, hi = np.percentile(np.asarray(stack[0]), [1, 99])

    def clip_of(row):
        return spot_check.build_clip(stack, labels, nodes, int(row["track_id"]))

    first = clip_of(todo.iloc[0])
    viewer = napari.Viewer(title="spot check")
    img = viewer.add_image(first["images"], name="frame", colormap="gray", contrast_limits=(lo, hi))
    others = viewer.add_labels(first["others"], name="other regions", opacity=0.7,
                               colormap=DirectLabelColormap(color_dict={None: "transparent", 0: "transparent", 1: "#bbbbbb"}))
    this = viewer.add_labels(first["this"], name="this track", opacity=1.0,
                             colormap=DirectLabelColormap(color_dict={None: "transparent", 0: "transparent", 1: "#ff7a2e"}))
    for lay in (others, this):
        lay.contour = 1                                                   # outlines only
    viewer.window.resize(1100, 900)
    panel = QLabel()
    panel.setWordWrap(True)
    panel.setMargin(8)
    panel.setMinimumHeight(260)
    viewer.window.add_dock_widget(panel, area="left", name="spot check")

    def show(i):
        row = todo.iloc[i]
        c = clip_of(row)
        img.data, others.data, this.data = c["images"], c["others"], c["this"]
        viewer.dims.set_current_step(0, 0)
        viewer.reset_view()
        viewer.layers.selection.clear()          # an active layer would take keys 1 and 2 for its own pan / transform modes
        shown = len(c["frames"])
        n_in_sample = int(sample.index[sample["track_id"] == row["track_id"]][0]) + 1
        viewer.title = f"spot check: sample {n_in_sample}/{len(sample)}, track {int(row['track_id'])}"
        c_now = spot_check.counts(verdicts)
        panel.setText(
            f"<b>sample {n_in_sample} of {len(sample)}</b> (track {int(row['track_id'])}, frames {int(row['first_frame'])}-{int(row['last_frame'])}"
            f"{'; first ' + str(shown) + ' shown' if shown < int(row['span']) else ''})<br>"
            "orange outline: the track being judged<br>grey outlines: other regions<br><br>"
            "<b>1</b> good (right defect, outline roughly right, no ID swap)<br>"
            "<b>2</b> outline wrong<br><b>3</b> ID swap (jumps to another defect, or follows two)<br><b>4</b> not a defect<br><br>"
            "<b>space</b> pause / play &nbsp; <b>b</b> back &nbsp; <b>q</b> save and quit<br><br>"
            f"marked so far: {c_now['marked']} (good {c_now['good']}, outline wrong {c_now['outline_wrong']}, "
            f"ID swap {c_now['id_swap']}, not a defect {c_now['not_a_defect']})")

    def advance(step):
        state["i"] = min(max(state["i"] + step, 0), len(todo))
        if state["i"] >= len(todo):
            viewer.close()
            return
        show(state["i"])

    def mark(verdict):
        def _f(_viewer=None):
            nonlocal verdicts
            if state["i"] >= len(todo):
                return
            verdicts = spot_check.record_verdict(verdict_path, todo.iloc[state["i"]].to_dict(), verdict)
            advance(1)
        return _f

    for key, name in spot_check.VERDICTS.items():
        viewer.bind_key(key, mark(name), overwrite=True)
    viewer.bind_key("b", lambda v: advance(-1), overwrite=True)
    viewer.bind_key("q", lambda v: viewer.close(), overwrite=True)

    def toggle(_viewer=None):
        state["playing"] = not state["playing"]

    viewer.bind_key("space", toggle, overwrite=True)

    timer = QTimer()
    timer.setInterval(int(1000 / FPS))

    def tick():
        if state["playing"] and state["i"] < len(todo):
            n = viewer.dims.nsteps[0]
            viewer.dims.set_current_step(0, (viewer.dims.current_step[0] + 1) % n)

    timer.timeout.connect(tick)
    timer.start()
    show(0)
    napari.run()
    timer.stop()

    c = print_summary(verdicts, len(sample))
    (s3 / "spot_check_summary.json").write_text(json.dumps({"n_sample": len(sample), **c}, indent=2))


if __name__ == "__main__":
    main()
