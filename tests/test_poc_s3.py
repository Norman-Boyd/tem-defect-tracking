import json

import numpy as np
import pandas as pd
import pytest
from skimage.measure import regionprops_table

from defects import io
from defects.poc import common, s3_tracks

T, H, W = 24, 80, 80
TCFG = {"iou_min": 0.1, "search_range_px": 5, "max_gap": 3, "k_persist": 3, "event_overlap_min": 0.5}


def scene():
    """Label stack and S2-style detections for several independent scenarios, each in its own band of rows."""
    labels = np.zeros((T, H, W), np.uint32)
    counter = [0] * T

    def put(t, y0, y1, x0, x1):
        counter[t] += 1
        labels[t, y0:y1, x0:x1] = counter[t]

    for t in range(T):
        put(t, 2, 7, 2 + t, 7 + t)                                        # 1 mover, 1 px/frame, overlaps its own previous mask
        if t not in (10, 11):
            put(t, 10, 15, 10, 15)                                        # 2 static, missing in frames 10 and 11
        if t < 12:                                                        # 3 two squares, fused from frame 12 on
            put(t, 20, 25, 10, 15), put(t, 20, 25, 18, 23)
        else:
            put(t, 20, 25, 10, 23)
        if t < 12:                                                        # 4 one region, two from frame 12 on
            put(t, 30, 35, 10, 23)
        else:
            put(t, 30, 35, 10, 15), put(t, 30, 35, 18, 23)
        if t in (10, 11):                                                 # 5 two squares, fused for two frames only
            put(t, 40, 45, 10, 23)
        else:
            put(t, 40, 45, 10, 15), put(t, 40, 45, 18, 23)
        if 8 <= t <= 15 or t >= 17:                                       # 6 fused, apart for one frame (16), fused again
            put(t, 50, 55, 10, 23)
        else:
            put(t, 50, 55, 10, 15), put(t, 50, 55, 18, 23)
        put(t, 60, 63, 2 + 3 * t, 5 + 3 * t)                              # 7 3x3 square jumping 3 px a frame: no mask overlap
    rows = []
    for t in range(T):
        tab = pd.DataFrame(regionprops_table(labels[t], properties=("label", "centroid", "area")))
        tab.insert(0, "frame", t)
        rows.append(tab.rename(columns={"centroid-0": "y", "centroid-1": "x"}))
    return labels, pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def result():
    labels, det = scene()
    return s3_tracks.track(lambda t: labels[t], det, T, TCFG)


def band(nodes, y0, y1):
    return nodes[(nodes["y"] >= y0) & (nodes["y"] < y1)]


def test_node_ids_tracks_and_edge_degrees_are_consistent(result):
    nodes, edges = result["nodes"], result["edges"]
    assert nodes["node_id"].is_unique and (nodes["track_id"] >= 1).all() and len(nodes) == len(scene()[1])
    chain_edges = edges[edges["type"].isin(["link", "gap"])]
    assert chain_edges["source"].is_unique and chain_edges["target"].is_unique       # a chain: one successor, one predecessor
    assert (chain_edges["dt"] >= 1).all() and (chain_edges["dt"] <= TCFG["max_gap"] + 1).all()
    assert set(edges["type"]) <= {"link", "gap", "merge", "split"}
    n = nodes.set_index("node_id")
    for e in chain_edges.itertuples():                                                # a chain edge never changes track
        assert n.loc[e.source, "track_id"] == n.loc[e.target, "track_id"]
        assert n.loc[e.target, "frame"] - n.loc[e.source, "frame"] == e.dt


def test_a_slowly_moving_defect_is_one_track(result):
    m = band(result["nodes"], 2, 7)
    assert len(m) == T and m["track_id"].nunique() == 1
    assert (result["edges"].set_index("source").loc[m["node_id"][:-1], "type"] == "link").all()


def test_a_two_frame_dropout_is_bridged_by_a_gap_edge(result):
    g = band(result["nodes"], 10, 15)
    assert len(g) == T - 2 and g["track_id"].nunique() == 1
    gap = result["edges"][result["edges"]["type"] == "gap"].merge(g[["node_id"]], left_on="source", right_on="node_id")
    assert len(gap) == 1 and gap["dt"].item() == 3 and gap["frame"].item() == 9


def test_a_jump_with_no_mask_overlap_is_linked_by_centroid_distance(result):
    j = band(result["nodes"], 60, 63)
    assert len(j) == T and j["track_id"].nunique() == 1
    e = result["edges"].merge(j[["node_id"]], left_on="source", right_on="node_id")
    assert e["iou"].isna().all() and (e["cost"] >= 1 - TCFG["iou_min"]).all() and (e["cost"] <= 1.0).all()


def events_in(result, y0, y1):
    ev = result["events"]
    return ev[(ev["y"] >= y0) & (ev["y"] < y1)]


def test_a_lasting_merge_is_an_event_that_ends_two_tracks_and_starts_one(result):
    ev = events_in(result, 20, 25)
    assert len(ev) == 1 and ev["type"].item() == "merge" and ev["accepted"].item() and ev["frame"].item() == 12
    e = ev.iloc[0]
    nodes = result["nodes"].set_index("node_id")
    assert len(e["parents"]) == 2 and len(e["children"]) == 1
    assert nodes.loc[e["parents"], "frame"].eq(11).all() and nodes.loc[e["children"], "frame"].eq(12).all()
    assert len(set(e["parent_tracks"])) == 2 and not set(e["parent_tracks"]) & set(e["child_tracks"])
    edges = result["edges"]
    merge = edges[edges["type"] == "merge"]
    assert set(zip(merge["source"], merge["target"])) >= {(p, e["children"][0]) for p in e["parents"]}
    links = edges[edges["type"] == "link"]
    assert not links[links["source"].isin(e["parents"]) & links["target"].isin(e["children"])].shape[0]    # replaced by the merge edges
    assert band(result["nodes"], 20, 25)["track_id"].nunique() == 3


def test_a_lasting_split_is_an_event_that_ends_one_track_and_starts_two(result):
    ev = events_in(result, 30, 35)
    assert len(ev) == 1 and ev["type"].item() == "split" and ev["accepted"].item() and ev["frame"].item() == 12
    e = ev.iloc[0]
    assert len(e["parents"]) == 1 and len(e["children"]) == 2 and len(set(e["child_tracks"])) == 2
    assert band(result["nodes"], 30, 35)["track_id"].nunique() == 3


def test_a_two_frame_fusion_is_rejected_both_ways_and_the_defects_keep_their_tracks(result):
    ev = events_in(result, 40, 45)
    assert sorted(ev["type"]) == ["merge", "split"] and not ev["accepted"].any() and (ev["reason"] == "short_lived").all()
    assert (ev["persist"] < TCFG["k_persist"]).all()
    nodes = band(result["nodes"], 40, 45)
    assert nodes["track_id"].nunique() == 2                              # bridged by links and gap edges, no new tracks
    assert nodes.groupby("track_id")["frame"].min().tolist() == [0, 0] and nodes.groupby("track_id")["frame"].max().min() >= T - 1 - 0


def test_a_one_frame_split_inside_a_long_merged_state_does_not_become_events(result):
    ev = events_in(result, 50, 55).sort_values("frame")
    assert ev["type"].tolist() == ["merge", "split", "merge"] and ev["frame"].tolist() == [8, 16, 17]
    assert ev["accepted"].tolist() == [True, False, False]               # only the real merge survives


def test_event_counts_in_the_whole_scene(result):
    ev = result["events"]
    assert len(ev) == 7 and ev["accepted"].sum() == 3                    # scenarios 3, 4 (one each), 5 (two), 6 (three)
    assert set(ev.loc[ev["accepted"], "type"]) == {"merge", "split"}
    assert result["edges"]["type"].value_counts().get("merge", 0) == 4 and result["edges"]["type"].value_counts().get("split", 0) == 2


def test_k_persist_controls_acceptance():
    labels, det = scene()
    strict = s3_tracks.track(lambda t: labels[t], det, T, {**TCFG, "k_persist": 13})
    assert strict["events"]["accepted"].sum() == 0                       # the lasting merge / split have 12 detections on each side
    exact = s3_tracks.track(lambda t: labels[t], det, T, {**TCFG, "k_persist": 12})
    assert exact["events"]["accepted"].sum() == 2
    lax = s3_tracks.track(lambda t: labels[t], det, T, {**TCFG, "k_persist": 1})
    assert lax["events"]["accepted"].all()


def test_empty_input_gives_empty_tables():
    labels = np.zeros((4, 10, 10), np.uint32)
    det = pd.DataFrame({"frame": pd.Series([], dtype=np.int64), "label": pd.Series([], dtype=np.int64),
                        "y": pd.Series([], dtype=float), "x": pd.Series([], dtype=float), "area": pd.Series([], dtype=np.int64)})
    out = s3_tracks.track(lambda t: labels[t], det, 4, TCFG)
    assert len(out["nodes"]) == len(out["edges"]) == len(out["events"]) == 0


def test_overlap_pairs_and_assignment_basics():
    a = np.zeros((10, 10), np.uint32)
    b = np.zeros((10, 10), np.uint32)
    a[1:4, 1:4] = 1
    a[6:9, 6:9] = 2
    b[2:5, 2:5] = 1                                                       # overlaps label 1 of `a` in 4 px
    ov = s3_tracks.overlap_pairs(a, b)
    assert ov.to_dict("records") == [{"a": 1, "b": 1, "inter": 4}]
    costs = {(0, 0): (0.2, 0.8), (1, 0): (0.5, 0.5), (1, 1): (0.9, 0.1)}
    assert sorted(s3_tracks.assign(costs, 2, 2)) == [(0, 0), (1, 1)]     # 0-0 wins column 0, so row 1 takes its other candidate
    assert s3_tracks.assign({}, 3, 3) == []


# ---------------------------------------------------------------- defect id lists

def E(*pairs):
    return [{"source": s, "target": d} for s, d in pairs]


def test_a_detection_nothing_links_to_is_a_new_defect_numbered_in_order_of_appearance():
    assert s3_tracks.defect_ids(3, []) == [[1], [2], [3]]
    assert s3_tracks.defect_ids(3, E((0, 1))) == [[1], [1], [2]]                      # node 1 continues defect 1; node 2 is new
    assert s3_tracks.defect_ids(0, []) == []


def test_link_and_gap_edges_pass_the_list_on_unchanged():
    assert s3_tracks.defect_ids(4, E((0, 1), (1, 3))) == [[1], [1], [2], [1]]


def test_a_merge_adds_the_lists():
    assert s3_tracks.defect_ids(3, E((0, 2), (1, 2))) == [[1], [2], [1, 2]]
    assert s3_tracks.defect_ids(3, E((1, 2), (0, 2))) == [[1], [2], [1, 2]]           # sorted, whatever the edge order
    ids = s3_tracks.defect_ids(5, E((0, 2), (1, 2), (2, 4), (3, 4)))                  # [1, 2] merges with the new defect 3
    assert ids == [[1], [2], [1, 2], [3], [1, 2, 3]]


def test_a_split_gives_every_child_the_whole_list_of_the_parent():
    assert s3_tracks.defect_ids(3, E((0, 1), (0, 2))) == [[1], [1], [1]]
    ids = s3_tracks.defect_ids(5, E((0, 2), (1, 2), (2, 3), (2, 4)))                  # [1, 2] splits: both children are [1, 2]
    assert ids[3] == ids[4] == [1, 2]


def test_two_parts_of_one_defect_that_merge_again_are_still_one_id():
    ids = s3_tracks.defect_ids(4, E((0, 1), (0, 2), (1, 3), (2, 3)))
    assert ids == [[1], [1], [1], [1]]                                                # a union: not [1, 1]


def test_an_edge_that_does_not_point_forward_is_refused():
    with pytest.raises(ValueError, match="frame order"):
        s3_tracks.defect_ids(2, E((1, 0)))


def ids_of(nodes):
    return [tuple(x) for x in nodes.sort_values(["frame", "node_id"])["defect_ids"]]


def test_ids_in_the_scene_follow_the_rule(result):
    n = result["nodes"]
    for y0, y1 in ((2, 7), (10, 15), (60, 63)):                                       # mover, dropout bridged by a gap, jumper: one id throughout
        assert len(set(ids_of(band(n, y0, y1)))) == 1 and len(ids_of(band(n, y0, y1))[0]) == 1

    b = band(n, 20, 25)                                                               # two defects, fused for good from frame 12
    before, after = b[b["frame"] < 12], b[b["frame"] >= 12]
    a, c = sorted(set(ids_of(before)))
    assert len(a) == len(c) == 1 and a != c and (before.groupby("frame").size() == 2).all()
    assert set(ids_of(after)) == {tuple(sorted(a + c))} and (after.groupby("frame").size() == 1).all()

    b = band(n, 30, 35)                                                               # one defect, two parts from frame 12: the list is kept
    assert len(set(ids_of(b))) == 1 and len(ids_of(b)[0]) == 1 and (b[b["frame"] >= 12].groupby("frame").size() == 2).all()

    b = band(n, 40, 45)                                                               # a two-frame fusion is not an event: nothing is added
    assert {len(x) for x in ids_of(b)} == {1} and len(set(ids_of(b))) == 2

    b = band(n, 50, 55)                                                               # apart for 8 frames, then a lasting merge
    early, late = b[b["frame"] < 8], b[(b["frame"] >= 8) & (b["frame"] < 16)]
    x, y = sorted(set(ids_of(early)))
    assert set(ids_of(late)) == {tuple(sorted(x + y))}


def test_numbers_come_in_order_of_appearance_one_per_detection_nothing_links_to_and_a_track_keeps_its_list(result):
    n = result["nodes"]
    first_frame = n[["frame", "defect_ids"]].explode("defect_ids").groupby("defect_ids")["frame"].min()
    assert first_frame.index.tolist() == list(range(1, len(first_frame) + 1)) and first_frame.is_monotonic_increasing
    has_source = set(result["edges"]["target"])
    assert len(first_frame) == (~n["node_id"].isin(has_source)).sum()
    assert n.groupby("track_id")["defect_ids"].agg(lambda s: len({tuple(v) for v in s}) == 1).all()


def test_a_defect_that_splits_and_whose_parts_merge_again_keeps_the_same_single_id():
    labels = np.zeros((24, 20, 30), np.uint32)
    for tt in range(24):
        if 6 <= tt < 14:
            labels[tt, 2:7, 10:15], labels[tt, 2:7, 18:23] = 1, 2
        else:
            labels[tt, 2:7, 10:23] = 1
    rows = []
    for tt in range(24):
        tab = pd.DataFrame(regionprops_table(labels[tt], properties=("label", "centroid", "area")))
        tab.insert(0, "frame", tt)
        rows.append(tab.rename(columns={"centroid-0": "y", "centroid-1": "x"}))
    out = s3_tracks.track(lambda tt: labels[tt], pd.concat(rows, ignore_index=True), 24, TCFG)
    assert out["events"].loc[out["events"]["accepted"], "type"].tolist() == ["split", "merge"]
    assert set(ids_of(out["nodes"])) == {(1,)}                                          # never [1, 1], and no new number


# ---------------------------------------------------------------- the stage on files

def test_run_writes_the_three_tables_and_a_sidecar(tmp_path):
    labels, det = scene()
    cfg = {"clip_id": "v", "paths": {"data_root": str(tmp_path)}, "roi": {"t0": 8}, "features": {"min_len": 10}, "track": TCFG}
    s2 = common.stage_dir(cfg, "S2")
    io.save_zarr(s2 / "labels.zarr", labels)
    det.assign(area=det["area"].astype(np.int64)).to_parquet(s2 / "detections.parquet", index=False)
    summary = s3_tracks.run(cfg)
    out = common.stage_dir(cfg, "S3")
    nodes, edges, events = (pd.read_parquet(out / f"{n}.parquet") for n in ("nodes", "edges", "events"))
    assert len(nodes) == len(det) and {"node_id", "track_id", "frame", "label", "y", "x", "area"} <= set(nodes.columns)
    assert list(edges.columns) == s3_tracks.EDGE_COLUMNS and "accepted" in events.columns
    assert isinstance(events.loc[0, "parents"][0], (int, np.integer))
    side = json.loads((out / "nodes.parquet.json").read_text())
    assert side["s3"]["n_nodes"] == summary["n_nodes"] == len(det) and side["s3"]["frame_offset"] == 8
    assert nodes["defect_ids"].map(lambda x: [int(v) for v in x]).map(len).min() >= 1                   # a list of ints, survives parquet
    assert side["s3"]["defect_ids"]["n_defects"] == nodes["defect_ids"].map(lambda x: int(max(x))).max() == summary["defect_ids"]["n_defects"]
    assert summary["defect_ids"]["nodes_with_several"] > 0 and summary["defect_ids"]["tracks_whose_list_changes"] == 0
    assert side["config"]["track"]["k_persist"] == 3
    for n in ("edges", "events"):
        assert (out / f"{n}.parquet.json").exists()


def test_run_without_s2_says_what_to_run(tmp_path):
    cfg = {"clip_id": "v", "paths": {"data_root": str(tmp_path)}, "roi": {"t0": 0}, "features": {"min_len": 10}, "track": TCFG}
    with pytest.raises(FileNotFoundError, match="--from S2"):
        s3_tracks.run(cfg)
