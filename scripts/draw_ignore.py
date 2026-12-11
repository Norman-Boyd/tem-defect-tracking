"""Draw the grain boundaries for S1 (POC_PLAN.md) in napari.

    python scripts/draw_ignore.py [--config configs/poc.yaml] [--frames 50]

Opens the mean of the first `ignore.mean_frames` ROI frames (averaging blurs the moving defects and leaves the static
boundaries) with an empty Shapes layer `gb`. Draw as many boundaries as the image has: every finished path is one
boundary, saved as its own LineString in gb_line.geojson, and the tool stays active so the next click starts the next
path. Click each vertex of a boundary, including the last, then press Esc to finish that path. (Esc keeps every
vertex you clicked, which was checked; a double-click also finishes a path.) Run each line past the edge of the image where
the boundary leaves it, so distances near the edge are not measured to an end vertex. Where boundaries meet, let them end
at or past each other; the mask is their union and the distance map is the distance to the nearest one.

Paths drawn in any Shapes layer are saved, not only `gb`. A panel in the window shows how to draw and a live count of the
paths drawn. Close the window when done: the paths are written to data/poc/<id>/S1_ignore/gb_line.geojson in ROI pixel coordinates
(see defects.poc.s1_ignore for the convention). If that file already exists it is loaded back into `gb`, so a second run
edits the lines instead of starting over; nothing is written if the layer is empty when you close. If the file was drawn on a ROI
with another origin (the ROI in configs/poc.yaml changed), the lines are shifted onto the current ROI first; they then stop where
the old ROI ended, so extend them and add the boundaries that the new part shows.

Then run S1: python scripts/run_poc.py --from S1
"""

import argparse
import os
import sys

import numpy as np

from defects import io
from defects.poc import common, s1_ignore


XCB_LIBS = ["libxcb-cursor.so.0", "libxcb-icccm.so.4", "libxcb-image.so.0", "libxcb-keysyms.so.1",
            "libxcb-render-util.so.0", "libxcb-util.so.1"]


def _prepare_qt() -> None:
    """Make napari's Qt window start under WSLg. Call before importing napari. Three problems, found by trial here:

    - Wayland: Qt's EGL setup finds no EGLConfig and the process segfaults (any Mesa driver setting). So use xcb.
    - xcb: Qt 6's xcb plugin needs six libxcb-* libraries that the conda env has but nothing puts on the loader
      path. Loading them by name first, from the env's lib/, lets the plugin resolve them.
    - GL: with WAYLAND_DISPLAY set PyOpenGL picks EGL while Qt created a GLX context, and every draw fails with
      "no valid context". So pin PyOpenGL to GLX.

    Anything the user has already set in the environment is left alone."""
    import ctypes
    from pathlib import Path

    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    if os.environ["QT_QPA_PLATFORM"] == "xcb":
        os.environ.setdefault("PYOPENGL_PLATFORM", "glx")
        for name in XCB_LIBS:
            try:
                ctypes.CDLL(str(Path(sys.prefix) / "lib" / name), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass     # not in this env: either the system has it, or Qt will say what is missing


HELP = ("click each vertex along a boundary<br>"
        "<b>Esc</b> finishes that path<br>"
        "click again to start the next boundary<br>"
        "no new layer needed<br>"
        "close the window to save")


def _install_help(viewer) -> None:
    """Instructions in a panel in the left column (not on the canvas, where they would hide the image), with a live count
    of the paths drawn: every Shapes layer, by the same rule as the save."""
    from napari.layers import Shapes
    from qtpy.QtWidgets import QLabel

    label = QLabel()
    label.setWordWrap(True)
    label.setMargin(8)
    label.setMinimumHeight(150)      # without it the dock is squeezed and the last lines are cut off
    viewer.window.add_dock_widget(label, area="left", name="how to draw")

    def refresh(*_):
        n = sum(len(s1_ignore.paths_from_shapes(l.data, l.shape_type)[0]) for l in viewer.layers if isinstance(l, Shapes))
        label.setText(f"<b>paths drawn: {n}</b><br>{HELP}")

    def watch(layer):
        if isinstance(layer, Shapes):
            layer.events.set_data.connect(refresh)

    for layer in viewer.layers:
        watch(layer)
    viewer.layers.events.inserted.connect(lambda e: (watch(e.value), refresh()))
    viewer.layers.events.removed.connect(refresh)
    refresh()
    viewer._draw_ignore_help = label                 # kept for tests; the dock widget owns the label


def open_viewer(mean: np.ndarray, existing: list[np.ndarray], n_frames: int):
    """Build the napari viewer: the mean image and a `gb` Shapes layer in polyline mode. Returns (viewer, layer).

    napari 0.9 has two drawing modes that both produce a 'path' shape: `add_polyline` (click to place each vertex) and
    `add_path` (freehand trace, hundreds of jittery vertices). The click mode is used here.
    """
    import napari

    viewer = napari.Viewer(title="S1: draw the grain boundaries in layer 'gb' (Esc finishes a path), then close the window")
    lo, hi = np.percentile(mean, [1, 99])
    viewer.add_image(mean, name=f"mean of first {n_frames} ROI frames", colormap="gray", contrast_limits=(lo, hi))
    layer = viewer.add_shapes(existing or None, shape_type="path", name="gb", edge_color="#ffb000", edge_width=2,
                              face_color="transparent")
    viewer.layers.selection.active = layer
    layer.mode = "add_polyline"
    viewer.window.resize(1300, 900)
    _install_help(viewer)
    return viewer, layer


def collect_paths(viewer, gb) -> list[np.ndarray]:
    """Boundaries from every Shapes layer in the viewer, not just `gb`: a path drawn in a layer the user added is still a
    boundary. Closing through the window leaves viewer.layers intact; Viewer.close() empties it first, in which case
    only `gb` (still readable) is available."""
    from napari.layers import Shapes

    layers = [l for l in viewer.layers if isinstance(l, Shapes)] or [gb]
    paths = []
    for layer in layers:
        p, skipped = s1_ignore.paths_from_shapes(layer.data, layer.shape_type)
        if skipped:
            print(f"layer '{layer.name}': left out {len(skipped)} shape(s) that are not boundaries: {skipped}")
        if len(layers) > 1:
            print(f"layer '{layer.name}': {len(p)} path(s)")
        paths += p
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/poc.yaml")
    ap.add_argument("--frames", type=int, default=None, help="frames to average (default: ignore.mean_frames)")
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    if args.frames:
        cfg["ignore"]["mean_frames"] = args.frames
    n = cfg["ignore"]["mean_frames"]
    stack = common.stage_dir(cfg, "S0") / "stack.zarr"
    if not stack.exists():
        sys.exit(f"{stack} is missing; run `python scripts/run_poc.py --from S0` first")
    mean = s1_ignore.mean_image(io.open_stack(stack), n)

    existing, note = s1_ignore.load_for_editing(cfg)
    if note:
        print(note)

    _prepare_qt()
    import napari

    viewer, layer = open_viewer(mean, existing, n)
    print("One path per grain boundary, as many as you need: click each vertex including the last, press Esc to finish "
          "the path, then click to start the next. Run each line past the image edge where the boundary leaves it. "
          "Close the window when done.")
    napari.run()

    paths = collect_paths(viewer, layer)
    if not paths:
        sys.exit("nothing drawn; no file written")
    out = s1_ignore.save_drawing(cfg, paths)
    print(f"saved {len(paths)} path(s) -> {out}")
    for i, p in enumerate(paths, 1):
        length = float(np.hypot(*np.diff(p, axis=0).T).sum())
        print(f"  path {i}: {len(p)} vertices, {length:.0f} px long" + ("  (short: a stray click?)" if length < 20 else ""))
    print("next: python scripts/run_poc.py --from S1")


if __name__ == "__main__":
    main()
