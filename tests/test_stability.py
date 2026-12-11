import json

import numpy as np
import pandas as pd
import pytest
import zarr

from defects import io
from defects.poc import common, s1_ignore, stability

import test_poc_s2 as s2t   # the synthetic ROI frames and boundary the S2 tests use

WEIGHTS = {"missing": 1.0, "pieces": 0.8, "outline_change": 0.6, "contrast": 0.3}


def blob(shape, y0, y1, x0, x1, value):
    a = np.zeros(shape, np.uint32)
    a[y0:y1, x0:x1] = value
    return a


# ---------------------------------------------------------------- the comparison of one frame

def test_compare_frame_measures_each_kind_of_change():
    shape = (60, 60)
    la, lb = np.zeros(shape, np.uint32), np.zeros(shape, np.uint32)
    la[5:15, 5:15] = 1;  lb[5:15, 5:15] = 1                      # 1: identical
    la[5:15, 30:40] = 2; lb[7:13, 32:38] = 1 + 1                 # 2: shrinks to 6x6 inside the 10x10 (IoU 0.36)
    la[30:40, 5:15] = 3                                           # 3: absent from B
    la[30:40, 30:50] = 4; lb[30:40, 30:38] = 3; lb[30:40, 42:50] = 4   # 4: 10x20 split into two 10x8 pieces (IoU 0.4 each)
    lb[50:55, 50:55] = 5                                          # B only
    A, B = stability.compare_frame(la, lb, iou_min=0.1)
    a = A.set_index("label")
    assert a.loc[1, ["missing", "pieces", "outline_change", "area_ratio"]].tolist() == [0, 1, 0.0, 1.0]
    assert a.loc[2, "missing"] == 0 and a.loc[2, "pieces"] == 1
    assert a.loc[2, "best_iou"] == pytest.approx(36 / 100) and a.loc[2, "outline_change"] == pytest.approx(0.64)
    assert a.loc[2, "area_ratio"] == pytest.approx(0.36)
    assert a.loc[3, ["missing", "pieces", "outline_change", "best_iou", "best_label"]].tolist() == [1, 0, 1.0, 0.0, 0]
    assert np.isnan(a.loc[3, "area_ratio"])
    assert a.loc[4, "pieces"] == 2 and a.loc[4, "missing"] == 0
    b = B.set_index("label")
    assert b.loc[5, "partners"] == 0 and not b.loc[5, "overlaps_any"]
    assert b.loc[3, "partners"] == 1 and b.loc[1, "partners"] == 1


def test_a_low_overlap_is_missing_but_keeps_its_best_iou():
    la, lb = blob((40, 40), 5, 15, 5, 15, 1), blob((40, 40), 14, 24, 14, 24, 1)     # one shared pixel: IoU 1 / 199
    A, _ = stability.compare_frame(la, lb, iou_min=0.1)
    r = A.iloc[0]
    assert r["missing"] == 1 and r["pieces"] == 0 and r["outline_change"] == 1.0 and np.isnan(r["area_ratio"])
    assert r["best_iou"] == pytest.approx(1 / 199) and r["best_label"] == 1


def test_compare_frame_handles_empty_images():
    z = np.zeros((20, 20), np.uint32)
    A, B = stability.compare_frame(z, blob((20, 20), 2, 6, 2, 6, 1), 0.1)
    assert len(A) == 0 and len(B) == 1 and B.loc[0, "partners"] == 0
    A, B = stability.compare_frame(blob((20, 20), 2, 6, 2, 6, 1), z, 0.1)
    assert A.loc[0, "missing"] == 1 and len(B) == 0
    A, B = stability.compare_frame(z, z, 0.1)
    assert len(A) == 0 and len(B) == 0


def test_contrast_runs_from_one_at_the_lower_cutoff_to_zero_at_the_top():
    assert stability.contrast_measure([1.5, 2.75, 4.0, 9.0, 1.0], 1.5, 4.0).tolist() == pytest.approx([1.0, 0.5, 0.0, 0.0, 1.0])


def test_a_missing_detection_scores_higher_than_a_present_one_not_lower():
    df = pd.DataFrame({"missing": [1, 0, 0], "pieces": [0, 1, 2], "outline_change": [1.0, 0.0, 0.5], "contrast": [0.5, 0.5, 0.5]})
    s = stability.score(df, WEIGHTS)
    assert s.tolist() == pytest.approx([1.0 + 0.6 + 0.15, 0.15, 0.8 + 0.3 + 0.15])
    assert s[0] > s[1]          # with the plan's min(pieces - 1, 1) the missing one would lose 0.8


# ---------------------------------------------------------------- tracks

def test_track_table_counts_the_switches_between_present_and_missing():
    rows = []
    for tr, miss in ((1, [0, 0, 0, 0]), (2, [0, 1, 0, 1, 1]), (3, [1])):
        for f, m in enumerate(miss):
            rows.append({"track_id": tr, "frame": f, "label": 1, "missing": m, "score": 0.5 + m})
    t = stability.track_table(pd.DataFrame(rows)).set_index("track_id")
    assert t["n_switches"].tolist() == [0, 3, 0]
    assert t.loc[2, "switch_rate"] == pytest.approx(3 / 4) and np.isnan(t.loc[3, "switch_rate"])
    assert t.loc[2, "frac_missing"] == pytest.approx(3 / 5) and t.loc[2, "max_score"] == 1.5 and t.loc[2, "n_det"] == 5
    assert t.loc[2, "span_frames"] == 5


# ---------------------------------------------------------------- the review list

def fake_detections(n=400, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"frame": rng.integers(0, 40, n), "label": np.arange(n), "y": rng.uniform(0, 500, n), "x": rng.uniform(0, 500, n),
                      "track_id": rng.integers(1, 120, n), "score": rng.uniform(0, 2, n), "depth": 2.0, "area": 10, "gb_dist": 5.0,
                      "source_frame": 0, "missing": 0, "pieces": 1, "outline_change": 0.1, "best_iou": 0.9, "best_label": 1,
                      "area_ratio": 1.0, "contrast": 0.5})
    return d


RCFG = {"n_items": 100, "tile_px": 128, "window_frames": 20, "max_per_tile": 3, "max_per_track": 2, "random_fraction": 0.1, "seed": 0, "crop_px": 96}


def test_review_list_obeys_the_caps_and_hides_the_random_items_among_the_ranked_ones():
    d = fake_detections()
    items, info = stability.select_review(d, RCFG)
    assert len(items) == 100 and info["n_random"] == 10 and info["n_ranked"] == 90 and info["ranked_shortfall"] == 0
    assert items["item_id"].tolist() == list(range(1, 101)) and int(items["is_random"].sum()) == 10
    ranked = items[~items["is_random"]]
    assert ranked["track_id"].value_counts().max() <= 2
    assert ranked["score"].is_monotonic_decreasing                                    # ranked items keep their order
    ranked = ranked.assign(tile=list(zip((ranked["y"] // 128).astype(int), (ranked["x"] // 128).astype(int))))
    for _, g in ranked.groupby("tile"):
        fr = sorted(g["frame"])
        assert all(fr[i + 3] - fr[i] >= 20 for i in range(len(fr) - 3))               # no 4 items inside any 20 consecutive frames
    assert items["is_random"].iloc[:5].sum() < 5 and not items["is_random"].all()
    assert items.duplicated(["frame", "label"]).sum() == 0


def test_review_list_is_deterministic_and_the_seed_changes_only_the_random_part():
    d = fake_detections()
    a, _ = stability.select_review(d, RCFG)
    b, _ = stability.select_review(d, RCFG)
    assert a.equals(b)
    c, _ = stability.select_review(d, RCFG | {"seed": 7})
    assert set(a.loc[~a["is_random"], "label"]) == set(c.loc[~c["is_random"], "label"])
    assert set(a.loc[a["is_random"], "label"]) != set(c.loc[c["is_random"], "label"])


def test_review_list_reports_a_shortfall_instead_of_bending_the_caps():
    d = fake_detections(n=30)
    items, info = stability.select_review(d, RCFG)
    assert len(items) < 100 and info["ranked_shortfall"] > 0 and info["n_items"] == len(items)


def test_review_table_keeps_the_crop_inside_the_roi_and_maps_back_to_the_full_frame():
    roi = {"y0": 125, "x0": 375}
    items = pd.DataFrame({"item_id": [1, 2], "y": [3.2, 250.0], "x": [497.0, 250.0]})
    for c in stability.REVIEW_COLUMNS:
        items[c] = items.get(c, 0)
    items["y"], items["x"] = [3.2, 250.0], [497.0, 250.0]
    t = stability.review_table(items, roi, (500, 500), 96)
    assert t[["crop_y0_roi", "crop_x0_roi"]].values.tolist() == [[0, 404], [202, 202]]
    assert t[["crop_y0_full", "crop_x0_full"]].values.tolist() == [[125, 779], [327, 577]]
    assert t["y_full"].tolist() == [128.2, 375.0] and t["crop_size"].tolist() == [96, 96]


# ---------------------------------------------------------------- the two configurations

def test_the_runs_differ_only_in_the_keys_derived_from_the_cutoff():
    cfg = common.load_config()
    cfgs, differing = stability.threshold_configs(cfg, [1.5, 2.0])
    assert differing == sorted(stability.THRESHOLD_KEYS)
    for scale in ("large", "small"):
        assert cfgs[1.5][scale]["detect"]["threshold_snr"] == 1.5 and cfgs[2.0][scale]["filters"]["min_snr"] == 2.0
        assert cfgs[2.0][scale]["detect"]["min_seed_depth"] == pytest.approx(1.5)


def test_a_difference_other_than_the_cutoff_is_refused(monkeypatch):
    cfg = common.load_config()
    real = stability.s2_outlines.build_config

    def leaky(poc, base=None, scale="large"):
        c = real(poc, base, scale)
        c["segment"]["half_depth"] = 0.3 + 0.1 * poc["detect"]["threshold_snr"]      # something else moves with the cutoff
        return c

    monkeypatch.setattr(stability.s2_outlines, "build_config", leaky)
    with pytest.raises(ValueError, match="differ only in"):
        stability.threshold_configs(cfg, [1.5, 2.0])


# ---------------------------------------------------------------- a whole run on the synthetic project

@pytest.fixture
def project(tmp_path):
    c = {"clip_id": "v", "paths": {"data_root": str(tmp_path)}, "roi": {"y0": 0, "y1": s2t.H, "x0": 0, "x1": s2t.W, "t0": 8, "t1": 11},
         "memory": {"min_available_gib": 0.0}, "units": {"nm_per_px": 1.0, "s_per_frame": 1.0},
         "detect": {"bg_sigma_px": 30, "min_sigma": 1.0, "max_sigma": 6.0, "threshold_snr": 1.5, "local_radius_px": 16, "half_depth": 0.5,
                    "min_area_px": 6, "max_area_px": None, "max_elongation": None,
                    "small": {"bg_sigma_px": 8, "denoise_sigma_px": 0.7, "max_sigma": 4.0},
                    "bright_min_gl": 100, "reliable_min_gl": 118},
         "track": {"iou_min": 0.1, "search_range_px": 5, "max_gap": 3, "k_persist": 3, "event_overlap_min": 0.5},
         "features": {"min_len": 2},
         "stability": {"thresholds": [1.5, 2.0], "frames": [8, 11], "iou_min": 0.1, "contrast_zero_at": 4.0, "weights": WEIGHTS,
                       "review": {"n_items": 20, "tile_px": 64, "window_frames": 20, "max_per_tile": 3, "max_per_track": 2,
                                  "random_fraction": 0.1, "seed": 0, "crop_px": 48}}}
    io.save_zarr(common.stage_dir(c, "S0") / "stack.zarr", np.stack([s2t.make_frame(s) for s in range(3)]))
    dist = s1_ignore.distance_to_paths((s2t.H, s2t.W), [np.array([[s2t.BOUNDARY_Y, -5.0], [s2t.BOUNDARY_Y, 200.0]])])
    io.save_zarr(common.stage_dir(c, "S1") / "ignore_mask.zarr", (dist <= 5).astype(np.uint8))
    io.save_zarr(common.stage_dir(c, "S1") / "gb_dist.zarr", dist)
    return c


def test_a_run_writes_every_output_and_the_stricter_cutoff_finds_no_more(project):
    from defects.poc import s2_outlines

    summary = stability.run(project, workers=1)
    out = io.data_dir(project, "poc", "v", "stability")
    for name in ("labels_k1.5.zarr", "labels_k2.0.zarr", "detections_k1.5.parquet", "detections_k2.0.parquet", "stability_detections.parquet",
                 "stability_tracks.parquet", "stability_edges.parquet", "stability_events.parquet", "stability_only_k2.0.parquet",
                 "stability_summary.json", "review/review_list.csv"):
        assert (out / name).exists() and (out / (name + ".json")).exists(), name
    side = json.loads((out / "stability_detections.parquet.json").read_text())
    assert side["config"]["differing_config_keys"] == sorted(stability.THRESHOLD_KEYS) and "git" in side

    sd = pd.read_parquet(out / "stability_detections.parquet")
    assert len(sd) == summary["n_detections"]["k1.5"] and len(sd) >= summary["n_detections"]["k2.0"] > 0
    assert sd["score"].between(0, 1.0 + 0.6 + 0.8 + 0.3).all() and sd["track_id"].notna().all()
    assert set(sd["missing"]) <= {0, 1} and (sd["contrast"].between(0, 1)).all()

    # both runs are what S2 itself gives at those cutoffs: the same function, the same inputs
    for k in (1.5, 2.0):
        c = json.loads(json.dumps(project))
        c["detect"]["threshold_snr"] = k
        s2_outlines.run(c, workers=1)
        ref = zarr.open_array(common.stage_dir(c, "S2") / "labels.zarr", mode="r")
        mine = zarr.open_array(out / f"labels_{stability.tag(k)}.zarr", mode="r")
        assert all(np.array_equal(ref[j], mine[j]) for j in range(3))
        det = pd.read_parquet(common.stage_dir(c, "S2") / "detections.parquet")
        assert len(det) == summary["n_detections"][stability.tag(k)]

    res = stability.verify_against_s2(out, [common.stage_dir(project, "S2")], 0, 3)
    assert res[0]["compared"] and res[0]["identical_frames"] == 3 and res[0]["differing_frames"] == []

    review = pd.read_csv(out / "review" / "review_list.csv")
    assert review["item_id"].tolist() == list(range(1, len(review) + 1)) and list(review.columns) == stability.REVIEW_COLUMNS
    assert (review["crop_y0_roi"] >= 0).all() and (review["crop_y0_roi"] + review["crop_size"] <= s2t.H).all()


def test_a_run_refuses_frames_outside_the_stack_and_a_stack_made_for_another_roi(project):
    with pytest.raises(ValueError, match="not inside the S0 stack"):
        stability.run(project, frames=[8, 30], workers=1)
    io.write_sidecar(common.stage_dir(project, "S0") / "stack.zarr", {"roi": {**project["roi"], "x0": 3}})
    with pytest.raises(ValueError, match="made for the ROI"):
        stability.run(project, workers=1)
