import json
import shutil

import numpy as np
import pandas as pd
import pytest
import zarr
from scipy import ndimage as ndi

from defects import detect, io, preprocess as pp
from defects.poc import common, s1_ignore, s2_outlines

H = W = 192
# (y, x) of dark Gaussian spots. Background is 120 gl plus the texture below, minus 50 in a strip x < 30, so the smoothed
# background is ~121 at A, ~115 at E (marginal) and ~95 at D (dim) with bright_min_gl 100 and reliable_min_gl 118.
BLOBS = {"A": (50.0, 90.0), "B": (120.0, 130.0), "C_on_boundary": (96.0, 100.0), "D_dim": (30.0, 8.0), "E_marginal": (30.0, 52.0)}
BOUNDARY_Y = 96.0
DIM_STRIP_X = 30
SMALL_DOT = (170.0, 150.0)       # faint and tiny: below threshold in the 30 px-background z because of the texture, found by the 8 px pass


_TEXTURE = ndi.gaussian_filter(np.random.default_rng(123).normal(size=(H, W)), 14)
_TEXTURE *= 10.0 / _TEXTURE.std()          # static mid-scale texture, std 10 gl: the 30 px background leaves it in, the 8 px one removes most


def make_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    f = np.full((H, W), 120.0, np.float32) + rng.normal(scale=2.0, size=(H, W)).astype(np.float32) + _TEXTURE.astype(np.float32)
    for y, x in BLOBS.values():
        f -= 90.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 2.2**2))
    f -= 22.0 * np.exp(-((yy - SMALL_DOT[0]) ** 2 + (xx - SMALL_DOT[1]) ** 2) / (2 * 1.3**2))     # z ~2 with the 30 px background, ~4 with 8 px
    f[150:157, 20:170] -= 60.0                                                            # a long dark band: a bend contour
    f[:, :DIM_STRIP_X] -= 50.0                                                            # a dim strip down the left side
    return f


@pytest.fixture
def cfg(tmp_path):
    c = {"clip_id": "v", "paths": {"data_root": str(tmp_path)}, "roi": {"y0": 0, "y1": H, "x0": 0, "x1": W, "t0": 8, "t1": 11},
         "memory": {"min_available_gib": 0.0},
         "detect": {"bg_sigma_px": 30, "min_sigma": 1.0, "max_sigma": 6.0, "threshold_snr": 3.0, "local_radius_px": 16, "half_depth": 0.5,
                    "min_area_px": 6, "max_area_px": 2000, "max_elongation": 4.0,
                    "small": {"bg_sigma_px": 8, "denoise_sigma_px": 0.7, "max_sigma": 4.0},
                    "bright_min_gl": 100, "reliable_min_gl": 118}}
    io.save_zarr(common.stage_dir(c, "S0") / "stack.zarr", np.stack([make_frame(s) for s in range(3)]))
    dist = s1_ignore.distance_to_paths((H, W), [np.array([[BOUNDARY_Y, -5.0], [BOUNDARY_Y, 200.0]])])
    io.save_zarr(common.stage_dir(c, "S1") / "ignore_mask.zarr", (dist <= 5).astype(np.uint8))
    io.save_zarr(common.stage_dir(c, "S1") / "gb_dist.zarr", dist)
    return c


def near(df, y, x, tol=1.5):
    return df[np.hypot(df["y"] - y, df["x"] - x) <= tol]


# ---------------------------------------------------------------- config and merge logic

def test_build_config_puts_poc_values_on_top_of_the_m2_defaults():
    poc = {"detect": {"bg_sigma_px": 25, "min_sigma": 1.5, "max_sigma": 5.0, "threshold_snr": 4.0, "local_radius_px": 12, "half_depth": 0.4,
                      "min_area_px": 8, "max_area_px": 1500, "max_elongation": 3.0,
                      "small": {"bg_sigma_px": 6, "denoise_sigma_px": 0.5, "max_sigma": 3.0}}}
    large = s2_outlines.build_config(poc)
    assert large["preprocess"]["bg_sigma_px"] == 25
    assert large["preprocess"]["normalize"] == "disk" and large["preprocess"]["local_radius_px"] == 12 and large["preprocess"]["local_stride_px"] == 4
    assert large["detect"]["threshold_snr"] == 4.0 and large["detect"]["min_seed_depth"] == 3.0          # 0.75 * threshold
    assert large["segment"]["half_depth"] == 0.4 and large["segment"]["min_area_px"] == 8
    assert large["filters"]["min_snr"] == 4.0 and large["filters"]["max_elongation"] == 3.0
    assert large["filters"]["max_len_px"] == 60 and large["detect"]["num_sigma"] == 10                   # from default.yaml
    small = s2_outlines.build_config(poc, scale="small")
    assert small["preprocess"]["bg_sigma_px"] == 6 and small["preprocess"]["denoise_sigma_px"] == 0.5 and small["detect"]["max_sigma"] == 3.0
    assert small["detect"]["min_sigma"] == 1.5 and small["detect"]["threshold_snr"] == 4.0               # shared with the large pass
    with pytest.raises(ValueError, match="scale"):
        s2_outlines.build_config(poc, scale="medium")


def test_build_config_passes_null_shape_limits_through_as_no_limit():
    poc = {"detect": {"bg_sigma_px": 30, "min_sigma": 1.0, "max_sigma": 6.0, "threshold_snr": 2.0, "local_radius_px": 16, "half_depth": 0.5,
                      "min_area_px": 6, "max_area_px": None, "max_elongation": None,
                      "small": {"bg_sigma_px": 8, "denoise_sigma_px": 0.7, "max_sigma": 4.0}}}
    for scale in ("large", "small"):
        f = s2_outlines.build_config(poc, scale=scale)["filters"]
        assert f["max_area_px"] is None and f["max_elongation"] is None and f["min_snr"] == 2.0


def _box(shape, y0, y1, x0, x1, label):
    a = np.zeros(shape, np.uint32)
    a[y0:y1, x0:x1] = label
    return a


def test_merge_passes_keeps_large_drops_overlapping_small_and_keeps_ids_unique():
    shape = (20, 20)
    large = {"kept": _box(shape, 2, 7, 2, 7, 1),
             "table": pd.DataFrame({"label": [1, 2], "kept": [True, False], "reject_reason": ["", "low_snr"]})}
    small_kept = _box(shape, 5, 9, 5, 9, 1) + _box(shape, 12, 15, 12, 15, 2)        # label 1 overlaps the large region, 2 does not
    small = {"kept": small_kept,
             "table": pd.DataFrame({"label": [1, 2, 3], "kept": [True, True, False], "reject_reason": ["", "", "too_small"]})}
    out = s2_outlines.merge_passes(large, small)
    t = out["table"]
    assert t["label"].is_unique and set(t["label"]) == {1, 2, 3, 4, 5}                 # small ids shifted by the large pass's max (2)
    assert list(t["scale"]) == ["large", "large", "small", "small", "small"]
    overlapped = t[t["reject_reason"] == "overlaps_large"]
    assert list(overlapped["label"]) == [3] and not overlapped["kept"].any()
    assert t.loc[t["label"] == 4, "kept"].item() and not t.loc[t["label"] == 5, "kept"].item()
    lab = out["kept"]
    assert set(np.unique(lab)) == {0, 1, 4}                                          # large region + the separate small one only
    assert (lab[2:7, 2:7] == 1).all() and (lab[12:15, 12:15] == 4).all()
    assert (lab[7:9, 7:9] == 0).all()                                                # the overlapping small region's pixels are not drawn


def test_merge_passes_with_nothing_found_in_one_pass():
    empty_t = pd.DataFrame({"label": pd.Series([], dtype=np.int64), "kept": pd.Series([], dtype=bool),
                            "reject_reason": pd.Series([], dtype=object)})
    shape = (10, 10)
    only_small = s2_outlines.merge_passes({"kept": np.zeros(shape, np.uint32), "table": empty_t},
                                          {"kept": _box(shape, 2, 4, 2, 4, 1),
                                           "table": pd.DataFrame({"label": [1], "kept": [True], "reject_reason": [""]})})
    assert list(only_small["table"]["label"]) == [1] and only_small["kept"].max() == 1
    none = s2_outlines.merge_passes({"kept": np.zeros(shape, np.uint32), "table": empty_t},
                                    {"kept": np.zeros(shape, np.uint32), "table": empty_t})
    assert len(none["table"]) == 0 and none["kept"].max() == 0


# ---------------------------------------------------------------- the stage on synthetic frames

def test_s2_finds_blobs_tags_brightness_and_drops_boundary_dim_and_band(cfg):
    summary = s2_outlines.run(cfg, workers=1)
    out = common.stage_dir(cfg, "S2")
    det, rej = pd.read_parquet(out / "detections.parquet"), pd.read_parquet(out / "rejected.parquet")

    for f in range(3):
        d = det[det["frame"] == f]
        for name, cls in (("A", "bright"), ("B", "bright"), ("E_marginal", "marginal")):
            hit = near(d, *BLOBS[name])
            assert len(hit) == 1 and hit["brightness_class"].iloc[0] == cls, (f, name)
        assert near(d, *BLOBS["C_on_boundary"]).empty                          # centroid inside the ignore band: dropped
        assert near(d, *BLOBS["D_dim"]).empty                                  # in the dim strip: dropped
        r = rej[rej["frame"] == f]
        c = near(r, *BLOBS["C_on_boundary"])
        # the large region is rejected for the ignore band; a small-pass region on top of it was already dropped as overlapping it
        assert c["reject_reason"].isin(["ignore_mask", "overlaps_large"]).all() and (c["reject_reason"] == "ignore_mask").any()
        dim = near(r, *BLOBS["D_dim"])
        assert dim["reject_reason"].isin(["dim", "overlaps_large"]).all() and (dim["reject_reason"] == "dim").any()
        assert (dim.loc[dim["reject_reason"] == "dim", "brightness_class"] == "dim").all()
        band = r[(r["elongation"] > 4) & (r["major"] > 60)]
        assert len(band) >= 1 and band["reject_reason"].str.contains("band").all()      # the long dark band

    a = near(det, *BLOBS["A"]).iloc[0]
    assert a["gb_dist"] == pytest.approx(abs(BLOBS["A"][0] - BOUNDARY_Y), abs=1.0)
    assert a["bg_mean_gl"] > 118 and a["depth"] > 3 and 6 <= a["area"] < 200 and a["n_seeds"] >= 1
    assert summary["n_kept"] == len(det) and summary["n_rejected"] == len(rej)
    counts = summary["reject_reason_counts"]
    assert counts["ignore_mask"] >= 3 and counts["band"] >= 3 and counts["dim"] >= 3
    assert set(summary["kept_by_brightness_class"]) <= {"bright", "marginal"} and "dim" not in set(det["brightness_class"])
    assert set(det["scale"]) <= {"large", "small"} and "large" in set(det["scale"])


def test_the_small_pass_finds_a_faint_dot_the_large_pass_misses(cfg):
    s2_outlines.run(cfg, workers=1)
    det = pd.read_parquet(common.stage_dir(cfg, "S2") / "detections.parquet")
    dot = near(det, *SMALL_DOT, tol=2.5)
    assert len(dot) >= 2 and set(dot["scale"]) == {"small"}                        # found in most frames, by the small pass only
    stack = io.open_stack(common.stage_dir(cfg, "S0") / "stack.zarr")
    large = s2_outlines.build_config(cfg)
    z, _ = pp.normalize(pp.flatten(np.asarray(stack[0]), large["preprocess"]), large["preprocess"])
    t = detect.detect_frame(z, large, None, None)["table"]
    assert near(t[t["kept"]], *SMALL_DOT, tol=2.5).empty                            # the 30 px pass alone does not keep it


def test_labels_zarr_agrees_with_the_tables(cfg):
    s2_outlines.run(cfg, workers=1)
    out = common.stage_dir(cfg, "S2")
    labels = io.open_stack(out / "labels.zarr")
    det = pd.read_parquet(out / "detections.parquet")
    assert labels.shape == (3, H, W) and labels.dtype == np.uint32
    for f in range(3):
        lab = labels[f]
        d = det[det["frame"] == f]
        assert set(np.unique(lab)) - {0} == set(d["label"])                    # only kept regions are drawn
        assert d["label"].is_unique
        for row in d.itertuples():
            m = lab == row.label
            assert m.sum() == row.area
            ys, xs = np.nonzero(m)
            assert (ys.mean(), xs.mean()) == pytest.approx((row.y, row.x), abs=1e-6)
    assert not (out / "labels.zarr.partial").exists()


def test_background_and_bright_maps_are_static_saved_and_consistent(cfg):
    summary = s2_outlines.run(cfg, workers=1)
    out = common.stage_dir(cfg, "S2")
    stack = io.open_stack(common.stage_dir(cfg, "S0") / "stack.zarr")
    bg = zarr.open_array(out / "bg_mean_gl.zarr", mode="r")[:]                      # 2-D: open_stack is for T×H×W
    bright = zarr.open_array(out / "bright_mask.zarr", mode="r")[:]
    assert bg.shape == bright.shape == (H, W) and bg.dtype == np.float32 and bright.dtype == np.uint8
    assert np.array_equal(bg, s2_outlines.background_map(stack, 30))
    assert np.array_equal(bright, (bg >= 100).astype(np.uint8))
    assert bright[30, 8] == 0 and bright[50, 90] == 1 and bright[120, 130] == 1       # dim strip vs the rest
    assert summary["bright_fraction_of_roi"] == pytest.approx(bright.mean())
    assert summary["analysed_fraction_of_roi"] < summary["bright_fraction_of_roi"]    # the ignore band takes some off
    labels = io.open_stack(out / "labels.zarr")
    assert (np.asarray(labels[0])[:, :DIM_STRIP_X - 10] == 0).all()                   # nothing outlined deep inside the dim strip
    for name in ("bg_mean_gl.zarr", "bright_mask.zarr"):
        assert (out / f"{name}.json").exists()


def test_sidecars_record_effective_config_and_frame_offset(cfg):
    s2_outlines.run(cfg, workers=1)
    out = common.stage_dir(cfg, "S2")
    side = json.loads((out / "labels.zarr.json").read_text())
    assert side["config"]["effective"]["large"]["detect"]["threshold_snr"] == 3.0
    assert side["config"]["effective"]["small"]["preprocess"]["bg_sigma_px"] == 8
    assert side["s2"]["frame_offset"] == 8 and side["s2"]["n_frames"] == 3
    assert {i["path"].split("/")[-1] for i in side["inputs"]} == {"stack.zarr", "ignore_mask.zarr", "gb_dist.zarr"}
    for name in ("detections.parquet", "rejected.parquet"):
        assert (out / f"{name}.json").exists()


def test_rerun_replaces_the_output(cfg):
    s2_outlines.run(cfg, workers=1)
    s2_outlines.run(cfg, workers=1)
    assert io.open_stack(common.stage_dir(cfg, "S2") / "labels.zarr").shape == (3, H, W)


def test_missing_s1_output_says_what_to_run(cfg):
    shutil.rmtree(common.stage_dir(cfg, "S1") / "ignore_mask.zarr")
    with pytest.raises(FileNotFoundError, match="--from S1"):
        s2_outlines.run(cfg, workers=1)


def test_mismatched_s1_shape_is_refused(cfg):
    io.save_zarr(common.stage_dir(cfg, "S1") / "ignore_mask.zarr", np.zeros((H - 1, W), np.uint8))
    with pytest.raises(ValueError, match="rerun S1"):
        s2_outlines.run(cfg, workers=1)
