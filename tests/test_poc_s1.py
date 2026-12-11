import json

import numpy as np
import pytest
import zarr
from scipy import ndimage as ndi
from skimage.draw import line as raster_line

from defects import io
from defects.poc import common, s1_ignore

H, W = 40, 60


@pytest.fixture
def cfg(tmp_path):
    c = {"clip_id": "v", "paths": {"data_root": str(tmp_path)}, "roi": {"y0": 10, "y1": 10 + H, "x0": 20, "x1": 20 + W, "t0": 8, "t1": 14},
         "ignore": {"gb_width_px": 10, "mean_frames": 4}}
    stack = np.random.default_rng(0).normal(size=(6, H, W)).astype(np.float32)
    io.save_zarr(common.stage_dir(c, "S0") / "stack.zarr", stack)
    return c


def yx(*pts):
    return np.array(pts, float)


def test_distance_to_horizontal_and_diagonal_lines_is_exact():
    d = s1_ignore.distance_to_paths((H, W), [yx((10, -5), (10, 100))])
    assert d.dtype == np.float32
    assert np.allclose(d, np.abs(np.arange(H) - 10)[:, None] * np.ones((1, W)))
    # 45 degrees through the origin: distance from (y, x) to the line y = x is |y - x| / sqrt(2)
    d = s1_ignore.distance_to_paths((H, W), [yx((-100, -100), (200, 200))])
    y, x = np.mgrid[0:H, 0:W]
    assert np.allclose(d, np.abs(y - x) / np.sqrt(2), atol=1e-5)


def test_distance_is_to_the_segment_not_the_infinite_line():
    d = s1_ignore.distance_to_paths((H, W), [yx((20, 10), (20, 30))])
    assert d[20, 50] == pytest.approx(20)                     # past the end: distance to the end vertex
    assert d[25, 40] == pytest.approx(np.hypot(5, 10))
    assert d[27, 15] == pytest.approx(7)                      # beside the segment


def test_distance_takes_the_nearest_of_several_paths_and_agrees_with_rasterized_edt():
    paths = [yx((5, 0), (5, 59)), yx((35, 0), (20, 59))]
    d = s1_ignore.distance_to_paths((H, W), paths)
    # (19, 30) is 14 px from the first path but nearer the second, whose perpendicular distance is |cross| / |direction|
    cross = (19 - 35) * 59 - (30 - 0) * (20 - 35)
    assert d[5, 30] == 0 and d[19, 30] == pytest.approx(abs(cross) / np.hypot(20 - 35, 59), abs=1e-5) and d[19, 30] < 14
    raster = np.zeros((H, W), bool)
    for p in paths:
        rr, cc = raster_line(*np.round(p[0]).astype(int), *np.round(p[1]).astype(int))
        raster[rr, cc] = True
    assert np.abs(d - ndi.distance_transform_edt(~raster)).max() < 1.0   # exact vs rasterized: differ by < 1 px


def test_geojson_roundtrip_stores_xy_and_reads_back_yx(tmp_path):
    paths = [yx((1, 2), (3, 4), (5, 9)), yx((0, 0), (7, 7))]
    f = tmp_path / "gb.geojson"
    s1_ignore.write_geojson(f, paths)
    gj = json.loads(f.read_text())
    assert gj["features"][0]["geometry"]["coordinates"] == [[2, 1], [4, 3], [9, 5]]     # [x, y]
    back = s1_ignore.read_geojson(f)
    assert len(back) == 2 and all(np.array_equal(a, b) for a, b in zip(back, paths))


def test_read_geojson_accepts_multilinestring_and_rejects_other_geometry(tmp_path):
    f = tmp_path / "m.geojson"
    f.write_text(json.dumps({"type": "MultiLineString", "coordinates": [[[0, 1], [2, 3]], [[4, 5], [6, 7]]]}))
    assert [p.tolist() for p in s1_ignore.read_geojson(f)] == [[[1, 0], [3, 2]], [[5, 4], [7, 6]]]
    f.write_text(json.dumps({"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}))
    with pytest.raises(ValueError, match="LineString"):
        s1_ignore.read_geojson(f)
    f.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    with pytest.raises(ValueError, match="two or more vertices"):
        s1_ignore.read_geojson(f)


def test_paths_from_shapes_keeps_paths_and_lines_and_reports_the_rest():
    data = [yx((0, 0), (1, 1), (2, 3)), yx((0, 0), (4, 4)), yx((0, 0), (0, 5), (5, 5), (5, 0))]
    paths, skipped = s1_ignore.paths_from_shapes(data, ["path", "line", "polygon"])
    assert len(paths) == 2 and skipped == ["polygon"]
    # extra leading coordinates (a layer with a time axis) are dropped
    p3, _ = s1_ignore.paths_from_shapes([np.array([[0, 1, 2], [0, 3, 4]], float)], ["path"])
    assert p3[0].tolist() == [[1, 2], [3, 4]]


def test_paths_from_shapes_drops_the_zero_length_path_a_stray_click_leaves():
    stray = yx((30, 40), (30, 40))                                   # napari keeps an unfinished click as two equal vertices
    real = yx((0, 0), (10, 10), (20, 5))
    paths, skipped = s1_ignore.paths_from_shapes([real, stray, real + 3], ["path", "path", "path"])
    assert len(paths) == 2 and len(skipped) == 1 and "stray click" in skipped[0]
    assert np.array_equal(paths[1], real + 3)                        # order of the real paths is kept
    short, skipped = s1_ignore.paths_from_shapes([yx((0, 0), (0, 0.5))], ["path"])   # short but real: kept, the caller warns
    assert len(short) == 1 and skipped == []


def test_mean_image_averages_the_first_frames_only():
    rng = np.random.default_rng(1)
    stack = rng.normal(size=(6, 8, 9)).astype(np.float32)
    assert np.allclose(s1_ignore.mean_image(stack, 4), stack[:4].mean(0), atol=1e-6)
    assert np.allclose(s1_ignore.mean_image(stack, 50), stack.mean(0), atol=1e-6)        # fewer frames than asked
    assert s1_ignore.mean_image(stack, 4).dtype == np.float32


def test_run_writes_mask_and_distance_from_the_drawn_line(cfg):
    s1_ignore.save_drawing(cfg, [yx((20, -5), (20, 70))])
    summary = s1_ignore.run(cfg)
    out = common.stage_dir(cfg, "S1")
    mask, dist = zarr.open_array(out / "ignore_mask.zarr", mode="r")[:], zarr.open_array(out / "gb_dist.zarr", mode="r")[:]
    assert mask.shape == dist.shape == (H, W) and mask.dtype == np.uint8 and dist.dtype == np.float32
    assert np.array_equal(mask, (dist <= 5).astype(np.uint8))                 # gb_width_px 10 = total width
    assert set(np.flatnonzero(mask.any(1))) == set(range(15, 26))             # rows within 5 px of row 20
    assert summary["ignored_fraction"] == pytest.approx(mask.mean())
    side = json.loads((out / "ignore_mask.zarr.json").read_text())
    assert side["config"]["ignore"]["gb_width_px"] == 10 and side["s1"]["n_paths"] == 1
    assert (out / "gb_dist.zarr.json").exists() and (out / "gb_line.geojson.json").exists()


def test_run_with_several_boundaries_masks_their_union_and_measures_to_the_nearest(cfg):
    s1_ignore.save_drawing(cfg, [yx((10, -5), (10, 70)), yx((30, -5), (30, 70))])
    summary = s1_ignore.run(cfg)
    out = common.stage_dir(cfg, "S1")
    mask, dist = zarr.open_array(out / "ignore_mask.zarr", mode="r")[:], zarr.open_array(out / "gb_dist.zarr", mode="r")[:]
    assert summary["n_paths"] == 2
    assert set(np.flatnonzero(mask.any(1))) == set(range(5, 16)) | set(range(25, 36))      # both bands, nothing between
    assert dist[20, 30] == pytest.approx(10) and dist[12, 30] == pytest.approx(2) and dist[34, 0] == pytest.approx(4)


def test_run_without_a_drawn_line_says_how_to_draw_it(cfg):
    with pytest.raises(FileNotFoundError, match="draw_ignore.py"):
        s1_ignore.run(cfg)


def test_run_refuses_a_line_drawn_on_another_roi(cfg):
    s1_ignore.save_drawing(cfg, [yx((20, 0), (20, 59))])
    cfg["roi"] = cfg["roi"] | {"x0": 21, "x1": 21 + W}
    with pytest.raises(ValueError, match="redraw"):
        s1_ignore.run(cfg)
    cfg["roi"] = cfg["roi"] | {"x0": 20, "x1": 20 + W, "t0": 9}                 # the time range does not matter
    s1_ignore.run(cfg)


def test_a_line_drawn_on_another_roi_is_shifted_onto_the_current_one_for_editing(cfg):
    s1_ignore.save_drawing(cfg, [yx((15, 4), (30, 50))])                       # drawn on ROI origin (10, 20)
    cfg["roi"] = cfg["roi"] | {"y0": 4, "y1": 4 + H, "x0": 32, "x1": 32 + W}   # the ROI moved up 6 rows and right 12 columns
    paths, note = s1_ignore.load_for_editing(cfg)
    assert len(paths) == 1 and paths[0].tolist() == [[21.0, -8.0], [36.0, 38.0]]       # the same source pixels: y + 6, x - 12
    assert "(dy, dx) = (+6, -12)" in note and "extend" in note
    with pytest.raises(ValueError, match="redraw"):                            # and S1 still refuses the unedited file
        s1_ignore.run(cfg)


def test_a_line_on_the_current_roi_is_loaded_as_it_is_and_a_missing_one_gives_nothing(cfg):
    assert s1_ignore.load_for_editing(cfg) == ([], "")
    s1_ignore.save_drawing(cfg, [yx((15, 4), (30, 50))])
    paths, note = s1_ignore.load_for_editing(cfg)
    assert paths[0].tolist() == [[15.0, 4.0], [30.0, 50.0]] and "existing" in note and "moved" not in note


def test_a_line_without_sidecar_is_loaded_unshifted_with_a_warning(cfg):
    s1_ignore.write_geojson(s1_ignore.line_path(cfg), [yx((15, 4), (30, 50))])
    paths, note = s1_ignore.load_for_editing(cfg)
    assert paths[0].tolist() == [[15.0, 4.0], [30.0, 50.0]] and "no sidecar" in note


def test_shift_keeps_a_source_pixel_on_the_same_source_pixel():
    old, new = {"y0": 261, "x0": 245}, {"y0": 125, "x0": 375}
    p = s1_ignore.shift_to_roi([yx((100, 50))], old, new)[0][0]                 # the one vertex, (row, col)
    assert (new["y0"] + p[0], new["x0"] + p[1]) == (old["y0"] + 100, old["x0"] + 50)


def test_run_refuses_a_line_without_sidecar(cfg):
    s1_ignore.write_geojson(s1_ignore.line_path(cfg), [yx((20, 0), (20, 59))])
    with pytest.raises(FileNotFoundError, match="redraw"):
        s1_ignore.run(cfg)


def test_run_refuses_a_line_that_misses_the_roi(cfg):
    s1_ignore.save_drawing(cfg, [yx((500, 500), (600, 600))])
    with pytest.raises(ValueError, match="outside the image"):
        s1_ignore.run(cfg)


def _load_draw_ignore():
    import importlib.util

    spec = importlib.util.spec_from_file_location("draw_ignore", io.REPO_ROOT / "scripts" / "draw_ignore.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_draw_ignore_collects_paths_from_every_shapes_layer_not_just_gb():
    """The bug: paths drawn in a Shapes layer other than `gb` (say one added from the layer list) were silently dropped."""
    pytest.importorskip("napari")
    from napari.layers import Image, Shapes

    di = _load_draw_ignore()
    gb = Shapes([yx((0, 0), (10, 10)), yx((5, 0), (5, 20), (9, 30))], shape_type="path", name="gb")
    other = Shapes([yx((20, 0), (30, 30)), yx((0, 0), (0, 5), (5, 5), (5, 0))], shape_type=["path", "polygon"], name="Shapes")
    image = Image(np.zeros((8, 8)), name="mean")

    class Viewer:
        layers = [image, gb, other]

    paths = di.collect_paths(Viewer, gb)
    assert [len(p) for p in paths] == [2, 3, 2]                       # gb's two, then the added layer's path; polygon left out

    class Cleared:                                                    # Viewer.close() empties the layer list first
        layers = []

    assert [len(p) for p in di.collect_paths(Cleared, gb)] == [2, 3]  # falls back to gb
