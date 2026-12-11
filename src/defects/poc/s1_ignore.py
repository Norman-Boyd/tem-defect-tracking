"""S1 (POC_PLAN.md): ignore region around the grain boundary, plus distance to it.

Stand-in for the future T1 model: the boundary is drawn by hand (scripts/draw_ignore.py) as one or more polylines on
the mean of the first ROI frames. After stabilization boundaries are static, so one 2-D mask and one 2-D distance map
serve every frame.

Reads   data/poc/<id>/S0_stabilize/stack.zarr                         (S0; only its H, W)
        data/poc/<id>/S1_ignore/gb_line.geojson (+ .json sidecar)     (scripts/draw_ignore.py; human input)
Writes  data/poc/<id>/S1_ignore/ignore_mask.zarr   H×W uint8, 1 = ignore (within gb_width_px / 2 of the line)
        data/poc/<id>/S1_ignore/gb_dist.zarr       H×W float32, distance in px from each pixel to the nearest point
                                                   of the line (0 on the line)
        each with a .json sidecar.

Coordinates: ROI pixels, pixel centres at integer values (napari's convention, so a vertex clicked on a pixel centre is
that pixel's integer index). Arrays are (row, col) = (y, x); the GeoJSON stores [x, y] as GeoJSON requires.

`gb_width_px` is read as the total width of the band, so the mask is every pixel within gb_width_px / 2 of the line.
Deviation from the plan's wording ("buffer it to gb_width_px"), which could also mean a buffer radius of gb_width_px.

Deviation from the plan: distance is the exact distance to the polyline's segments, not a Euclidean distance transform
of a rasterized line (that one is off by up to about 0.7 px). The mask is thresholded from the same map, so the two
files always agree.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import io
from . import common

CONVENTION = ("ROI pixels; GeoJSON [x, y] = [column, row]; pixel centres at integer coordinates (napari convention); "
              "frame 0 of the ROI stack = source frame roi.t0")


def line_path(cfg: dict) -> Path:
    return common.stage_dir(cfg, "S1") / "gb_line.geojson"


def mean_image(stack, n_frames: int) -> np.ndarray:
    """Mean of the first `n_frames` frames (fewer if the stack is shorter), accumulated one frame at a time."""
    n = min(n_frames, stack.shape[0])
    acc = np.zeros(stack.shape[1:], np.float64)
    for k in range(n):
        acc += stack[k]
    return (acc / n).astype(np.float32)


def paths_from_shapes(data, shape_types) -> tuple[list[np.ndarray], list[str]]:
    """Polylines (each N×2, (y, x)) from a napari Shapes layer's `data` and `shape_type`. Shapes that are not a boundary
    are skipped and described in the returned list, so the caller can say so: anything that is not a path or a line (a
    polygon, say), and zero-length paths. The latter is what one click that was never finished leaves behind: napari
    keeps the clicked point as a two-vertex path whose vertices coincide."""
    paths, skipped = [], []
    for d, t in zip(data, shape_types):
        if t not in ("path", "line"):
            skipped.append(t)
            continue
        p = np.asarray(d, float)[:, -2:]
        if not np.hypot(*np.diff(p, axis=0).T).sum() > 0:
            skipped.append("zero-length path (a stray click)")
        else:
            paths.append(p)
    return paths, skipped


def write_geojson(path: Path, paths_yx: list[np.ndarray]) -> None:
    feats = [{"type": "Feature", "properties": {"index": i},
              "geometry": {"type": "LineString", "coordinates": [[float(x), float(y)] for y, x in np.asarray(p)]}}
             for i, p in enumerate(paths_yx)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "coordinate_convention": CONVENTION, "features": feats}, indent=1))


def read_geojson(path: Path) -> list[np.ndarray]:
    """Polylines (each N×2, (y, x)) from a FeatureCollection / Feature / geometry of LineStrings or MultiLineStrings."""
    gj = json.loads(Path(path).read_text())
    geoms = [f["geometry"] for f in gj["features"]] if gj.get("type") == "FeatureCollection" else \
            [gj["geometry"] if gj.get("type") == "Feature" else gj]
    out = []
    for g in geoms:
        if g["type"] == "LineString":
            lines = [g["coordinates"]]
        elif g["type"] == "MultiLineString":
            lines = g["coordinates"]
        else:
            raise ValueError(f"{path}: expected LineString or MultiLineString geometries, got {g['type']}")
        out += [np.asarray(l, float)[:, ::-1] for l in lines]
    if not out or any(len(p) < 2 for p in out):
        raise ValueError(f"{path}: needs at least one line with two or more vertices")
    return out


def save_drawing(cfg: dict, paths_yx: list[np.ndarray]) -> Path:
    """Write gb_line.geojson and its sidecar, which records the ROI the line was drawn on (`run` refuses a line
    drawn on a different ROI)."""
    out = line_path(cfg)
    write_geojson(out, paths_yx)
    stack = common.stage_dir(cfg, "S0") / "stack.zarr"
    io.write_sidecar(out, {"roi": cfg["roi"], "mean_frames": cfg["ignore"]["mean_frames"]}, [stack],
                     extra={"n_paths": len(paths_yx), "n_vertices": [len(p) for p in paths_yx], "coordinates": CONVENTION})
    return out


def distance_to_paths(shape_hw: tuple[int, int], paths_yx: list[np.ndarray]) -> np.ndarray:
    """float32 H×W: distance in px from each pixel centre to the nearest point on any polyline (segments are
    finite, so past the end of a line the distance is to its end vertex)."""
    h, w = shape_hw
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    best = np.full((h, w), np.inf)
    for p in paths_yx:
        p = np.asarray(p, float)
        for a, b in zip(p[:-1], p[1:]):
            d = b - a
            len2 = d @ d
            t = 0.0 if len2 == 0 else np.clip(((yy - a[0]) * d[0] + (xx - a[1]) * d[1]) / len2, 0.0, 1.0)
            np.minimum(best, np.hypot(yy - (a[0] + t * d[0]), xx - (a[1] + t * d[1])), out=best)
    return best.astype(np.float32)


def drawn_roi(line: Path) -> dict | None:
    """The ROI recorded in the line's sidecar (see `save_drawing`), or None if there is no sidecar."""
    side = Path(str(line) + ".json")
    return json.loads(side.read_text())["config"]["roi"] if side.exists() else None


def shift_to_roi(paths_yx: list[np.ndarray], drawn: dict, roi: dict) -> list[np.ndarray]:
    """Paths in the pixel coordinates of ROI `drawn` re-expressed in those of ROI `roi` (both dicts as in configs/poc.yaml, both
    cut from the same stabilized frame): a source pixel is (y, x) = (y0 + row, x0 + col) in each, so only the origins matter."""
    shift = np.array([drawn["y0"] - roi["y0"], drawn["x0"] - roi["x0"]], float)
    return [np.asarray(p, float) + shift for p in paths_yx]


def load_for_editing(cfg: dict) -> tuple[list[np.ndarray], str]:
    """The drawn boundaries to show when `scripts/draw_ignore.py` opens, in the current ROI's coordinates, and a sentence saying
    what was done. Lines drawn on a ROI with another origin are shifted onto the current one: they stay where the boundary is, but
    stop where the old ROI ended, so the caller has to extend them into the new part."""
    line = line_path(cfg)
    if not line.exists():
        return [], ""
    paths, drawn, now = read_geojson(line), drawn_roi(line), cfg["roi"]
    if drawn is None:
        return paths, f"loaded {len(paths)} path(s) from {line}; it has no sidecar, so I assume it was drawn on the current ROI"
    if (drawn["y0"], drawn["x0"]) == (now["y0"], now["x0"]):
        return paths, f"loaded {len(paths)} existing path(s) from {line}"
    dy, dx = drawn["y0"] - now["y0"], drawn["x0"] - now["x0"]
    return shift_to_roi(paths, drawn, now), (
        f"loaded {len(paths)} path(s) drawn on ROI y [{drawn['y0']}, {drawn['y1']}) x [{drawn['x0']}, {drawn['x1']}) and moved them "
        f"by (dy, dx) = ({dy:+d}, {dx:+d}) px onto the current ROI y [{now['y0']}, {now['y1']}) x [{now['x0']}, {now['x1']}). They "
        f"stop where the old ROI ended: extend them into the new part and add any boundary that was not in view before")


def _check_line_matches_roi(cfg: dict, line: Path) -> None:
    drawn = drawn_roi(line)
    if drawn is None:
        raise FileNotFoundError(f"{line}.json is missing, so I can't tell which ROI the line was drawn on; "
                                f"redraw it with `python scripts/draw_ignore.py`")
    now = cfg["roi"]
    if any(drawn[k] != now[k] for k in ("y0", "y1", "x0", "x1")):
        raise ValueError(f"{line.name} was drawn on ROI y [{drawn['y0']}, {drawn['y1']}) x [{drawn['x0']}, {drawn['x1']}) "
                         f"but configs/poc.yaml now has y [{now['y0']}, {now['y1']}) x [{now['x0']}, {now['x1']}); redraw it "
                         f"with `python scripts/draw_ignore.py`")


def run(cfg: dict, workers: int | None = None) -> dict:
    line = line_path(cfg)
    if not line.exists():
        raise FileNotFoundError(f"{line} is missing: draw the grain boundary first with `python scripts/draw_ignore.py`")
    _check_line_matches_roi(cfg, line)

    s0 = common.stage_dir(cfg, "S0") / "stack.zarr"
    shape_hw = tuple(io.open_stack(s0).shape[1:])
    paths = read_geojson(line)
    half = cfg["ignore"]["gb_width_px"] / 2

    dist = distance_to_paths(shape_hw, paths)
    mask = (dist <= half).astype(np.uint8)
    if not mask.any():
        raise ValueError(f"no pixel of the {shape_hw[0]}x{shape_hw[1]} ROI is within {half} px of the line; "
                         f"was it drawn outside the image?")

    length = float(sum(np.hypot(*np.diff(p, axis=0).T).sum() for p in paths))
    summary = {"n_paths": len(paths), "n_vertices": [len(p) for p in paths], "line_length_px": length,
               "band_half_width_px": half, "ignored_fraction": float(mask.mean()),
               "dist_max_px": float(dist.max()), "dist_median_px": float(np.median(dist))}

    out_dir = common.stage_dir(cfg, "S1")
    for name, arr in (("ignore_mask", mask), ("gb_dist", dist)):
        path = out_dir / f"{name}.zarr"
        io.create_zarr(path, arr.shape, arr.dtype)[...] = arr
        io.write_sidecar(path, {"ignore": cfg["ignore"], "roi": cfg["roi"]}, [line, s0], extra={"s1": summary})

    print(f"S1: {len(paths)} path(s), {sum(len(p) for p in paths)} vertices, length {length:.0f} px; band half-width {half:g} px "
          f"ignores {100 * summary['ignored_fraction']:.1f}% of the ROI; distance to the line: median "
          f"{summary['dist_median_px']:.0f} px, max {summary['dist_max_px']:.0f} px")
    return summary
