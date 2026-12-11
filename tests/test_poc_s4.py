import json

import numpy as np
import pandas as pd
import pytest

from defects import io
from defects.poc import common, s4_tracks_table

N_FRAMES, H, W = 20, 100, 100
NOISE = 0.25


def det(node_id, track, frame, y, x, area, gb=50.0, ids=(1,), edge=False):
    """One S3 node; `edge` puts its box against the ROI border."""
    return {"node_id": node_id, "track_id": track, "frame": frame, "y": y, "x": x, "area": float(area), "eq_diam": float(np.sqrt(area)),
            "gb_dist": gb, "defect_ids": list(ids), "bbox_y0": 0 if edge else 40, "bbox_x0": 40, "bbox_y1": 45, "bbox_x1": 45}


def scene():
    rows = []

    def add(**kw):
        rows.append(det(len(rows), **kw))
        return len(rows) - 1

    # 1: frames 0-4, moves (1, 2) px a frame, area 30 + 10 t; begins with the video, ends at a merge
    t1 = [add(track=1, frame=t, y=10.0 + t, x=10.0 + 2 * t, area=30 + 10 * t) for t in range(5)]
    # 2: frames 5, 6, 8, 9 (7 is bridged by a gap edge), does not move; begins at a merge, ends at a split
    t2 = [add(track=2, frame=t, y=20.0, x=20.0, area=12, ids=(1, 2)) for t in (5, 6, 8, 9)]
    # 3: the last 5 frames of the stack, 0.1 px a frame; begins at a split (its first outline also touches the ROI border), end not seen
    t3 = [add(track=3, frame=t, y=70.0, x=5.0 + 0.1 * (t - 15), area=80, gb=80.0 + t, ids=(3,), edge=(t == 15)) for t in range(15, 20)]
    # 4: one detection in the middle of the video
    add(track=4, frame=10, y=30.0, x=30.0, area=8, ids=(4,))
    # 5: frames 10-13, starts and ends against the ROI border in mid-video, moves 1 px a frame in y
    add(track=5, frame=10, y=70.0, x=60.0, area=9, ids=(5,), edge=True)
    add(track=5, frame=11, y=69.0, x=60.0, area=9, ids=(5,))
    add(track=5, frame=12, y=68.0, x=60.0, area=9, ids=(5,))
    add(track=5, frame=13, y=67.0, x=60.0, area=9, ids=(5,), edge=True)
    nodes = pd.DataFrame(rows)
    edges = pd.DataFrame([
        {"source": t1[-1], "target": t2[0], "type": "merge", "frame": 4, "dt": 1, "cost": np.nan, "iou": np.nan},
        {"source": t2[1], "target": t2[2], "type": "gap", "frame": 6, "dt": 2, "cost": 0.1, "iou": 0.9},
        {"source": t2[-1], "target": t3[0], "type": "split", "frame": 9, "dt": 1, "cost": np.nan, "iou": np.nan},
    ])
    return nodes, edges


@pytest.fixture(scope="module")
def table():
    nodes, edges = scene()
    return s4_tracks_table.track_table(nodes, edges, N_FRAMES, (H, W), min_len=5, noise_floor_px=NOISE).set_index("track_id")


def test_one_row_per_track_with_the_documented_columns(table):
    assert list(table.index) == [1, 2, 3, 4, 5] and list(table.reset_index().columns) == s4_tracks_table.COLUMNS


def test_lifetime_gap_frames_and_the_min_len_cut(table):
    assert table.loc[1, ["start_frame", "end_frame", "n_detections", "lifetime_frames", "n_gap_frames"]].tolist() == [0, 4, 5, 5, 0]
    assert table.loc[2, ["start_frame", "end_frame", "n_detections", "lifetime_frames", "n_gap_frames"]].tolist() == [5, 9, 4, 5, 1]
    assert table["lifetime_frames"].tolist() == [5, 5, 5, 1, 4]
    assert table["at_least_min_len"].tolist() == [True, True, True, False, False]


def test_start_and_end_reasons_and_censoring(table):
    assert table["start_reason"].tolist() == ["video_start", "merge", "split", "appears", "roi_edge"]
    assert table["end_reason"].tolist() == ["merge", "split", "video_end", "disappears", "roi_edge"]
    assert table["left_censored"].tolist() == [True, False, False, False, True]
    assert table["right_censored"].tolist() == [False, False, True, False, True]


def test_size_columns_and_growth_slope(table):
    r = table.loc[1]
    assert (r["area_first"], r["area_last"], r["area_max"], r["area_mean"]) == (30.0, 70.0, 70.0, 50.0)
    assert r["area_slope_px2_per_frame"] == pytest.approx(10.0)
    assert table.loc[2, "area_slope_px2_per_frame"] == pytest.approx(0.0)
    assert np.isnan(table.loc[4, "area_slope_px2_per_frame"])                                       # one detection: no slope
    assert r["eq_diam_max"] == pytest.approx(np.sqrt(70.0))


def test_displacement_path_and_speed(table):
    r = table.loc[1]
    assert (r["y_start"], r["x_start"], r["y_end"], r["x_end"]) == (10.0, 10.0, 14.0, 18.0)
    assert (r["disp_y"], r["disp_x"]) == (4.0, 8.0) and r["net_disp_px"] == pytest.approx(np.hypot(4, 8))
    assert r["path_length_px"] == pytest.approx(4 * np.hypot(1, 2))
    assert r["net_speed_px_per_frame"] == pytest.approx(np.hypot(4, 8) / 4) and r["mean_speed_px_per_frame"] == pytest.approx(np.hypot(1, 2))
    g = table.loc[2]                                                                   # across the gap: 4 frames of time, no motion
    assert g["net_disp_px"] == 0 and g["path_length_px"] == 0 and g["net_speed_px_per_frame"] == 0
    assert table.loc[5, "net_disp_px"] == pytest.approx(3.0) and table.loc[5, "mean_speed_px_per_frame"] == pytest.approx(1.0)
    s = table.loc[4]                                                                   # one detection: nothing to measure
    assert s[["disp_y", "disp_x", "net_disp_px", "path_length_px", "net_speed_px_per_frame", "mean_speed_px_per_frame"]].isna().all()


def test_the_speed_over_a_gap_uses_the_frames_not_the_detections():
    nodes = pd.DataFrame([det(0, 1, 0, 10.0, 10.0, 9), det(1, 1, 3, 10.0, 16.0, 9)])
    t = s4_tracks_table.track_table(nodes, pd.DataFrame(columns=["source", "target", "type"]), 10, (H, W), 2).iloc[0]
    assert t["net_speed_px_per_frame"] == pytest.approx(2.0) and t["mean_speed_px_per_frame"] == pytest.approx(2.0) and t["n_gap_frames"] == 2


def test_below_noise_floor_is_na_for_one_detection_and_when_unknown(table):
    flag = table["disp_below_noise_floor"]
    assert flag.isna().tolist() == [False, False, False, True, False]
    assert flag.iloc[[0, 1, 2, 4]].tolist() == [False, True, False, False]             # 8.9 px, 0 px, 0.4 px (> 0.25), 3 px
    nodes, edges = scene()
    unknown = s4_tracks_table.track_table(nodes, edges, N_FRAMES, (H, W), 5)
    assert unknown["disp_below_noise_floor"].isna().all()


def test_distance_to_the_boundary_and_the_defect_ids(table):
    r = table.loc[3]
    assert (r["gb_dist_mean"], r["gb_dist_min"], r["gb_dist_max"], r["gb_dist_start"], r["gb_dist_end"]) == (97.0, 95.0, 99.0, 95.0, 99.0)
    assert table["defect_ids"].map(list).tolist() == [[1], [1, 2], [3], [4], [5]]


def test_empty_input_gives_an_empty_table_with_the_columns():
    nodes, edges = scene()
    t = s4_tracks_table.track_table(nodes.iloc[:0], edges.iloc[:0], N_FRAMES, (H, W), 5)
    assert len(t) == 0 and list(t.columns) == s4_tracks_table.COLUMNS


def stage_inputs(tmp_path, with_s0_record=True):
    cfg = {"clip_id": "v", "paths": {"data_root": str(tmp_path)}, "roi": {"t0": 8}, "features": {"min_len": 5}, "units": {"nm_per_px": 1.0, "s_per_frame": 1.0}}
    nodes, edges = scene()
    s2, s3 = common.stage_dir(cfg, "S2"), common.stage_dir(cfg, "S3")
    io.save_zarr(s2 / "labels.zarr", np.zeros((N_FRAMES, H, W), np.uint32))
    s3.mkdir(parents=True)
    nodes.to_parquet(s3 / "nodes.parquet", index=False)
    edges.to_parquet(s3 / "edges.parquet", index=False)
    if with_s0_record:
        s0 = common.stage_dir(cfg, "S0")
        s0.mkdir(parents=True)
        (s0 / "stack.zarr.json").write_text(json.dumps({"s0": {"noise_floor_px": 0.03, "residual": {"to_reference": {"rms_px": NOISE}}}}))
    return cfg


def test_run_writes_tracks_parquet_and_a_sidecar(tmp_path):
    cfg = stage_inputs(tmp_path)
    summary = s4_tracks_table.run(cfg)
    out = common.stage_dir(cfg, "S4")
    assert out.name == "S4_track_table"
    tracks = pd.read_parquet(out / "tracks.parquet")
    assert len(tracks) == summary["n_tracks"] == 5 and list(tracks.columns) == s4_tracks_table.COLUMNS
    assert [int(v) for v in tracks.loc[tracks["track_id"] == 2, "defect_ids"].iloc[0]] == [1, 2]       # a list of ints, survives parquet
    assert tracks["disp_below_noise_floor"].isna().sum() == 1
    side = json.loads((out / "tracks.parquet.json").read_text())
    assert side["config"] == {"features.min_len": 5} and side["s4"]["frame_offset"] == 8 and side["s4"]["units"]["placeholder"] is True
    assert side["s4"]["noise_floor"]["to_reference_rms_px"] == NOISE and side["s4"]["roi_stack"] == {"n_frames": N_FRAMES, "height": H, "width": W}
    assert side["s4"]["left_censored"] == 2 and side["s4"]["right_censored"] == 2 and side["s4"]["n_below_noise_floor"] == 1


def test_run_without_an_s0_record_leaves_the_noise_flag_unknown(tmp_path):
    cfg = stage_inputs(tmp_path, with_s0_record=False)
    s4_tracks_table.run(cfg)
    tracks = pd.read_parquet(common.stage_dir(cfg, "S4") / "tracks.parquet")
    assert tracks["disp_below_noise_floor"].isna().all()


def test_run_without_s3_says_what_to_run(tmp_path):
    cfg = {"clip_id": "v", "paths": {"data_root": str(tmp_path)}, "roi": {"t0": 0}, "features": {"min_len": 5}, "units": {"nm_per_px": 1.0, "s_per_frame": 1.0}}
    with pytest.raises(FileNotFoundError, match="--from S2"):
        s4_tracks_table.run(cfg)
