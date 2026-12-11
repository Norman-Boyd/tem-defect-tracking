import numpy as np
import pandas as pd
import pytest

from defects.poc import spot_check

T, H, W = 30, 100, 120


@pytest.fixture
def world():
    """Three tracks on a 30 x 100 x 120 stack: track 1 is long and near the top-left corner, track 2 is long and in the middle, track 3 is short."""
    stack = np.random.default_rng(0).normal(100, 5, size=(T, H, W)).astype(np.float32)
    labels = np.zeros((T, H, W), np.uint32)
    rows = []
    for t in range(T):
        labels[t, 4:9, 5 + t // 5:10 + t // 5] = 1                       # track 1 (label 1), drifting slowly
        labels[t, 50:56, 60:66] = 2                                      # track 2 (label 2), static
        rows += [{"frame": t, "label": 1, "track_id": 1, "y": 6.0, "x": 7.0 + t // 5}, {"frame": t, "label": 2, "track_id": 2, "y": 52.5, "x": 62.5}]
        if t < 4:
            labels[t, 80:83, 100:103] = 3
            rows.append({"frame": t, "label": 3, "track_id": 3, "y": 81.0, "x": 101.0})
    return stack, labels, pd.DataFrame(rows)


def test_sample_takes_only_long_tracks_reproducibly_and_in_random_order(world):
    _, _, nodes = world
    s = spot_check.sample_segments(nodes, min_len=10, n=30, seed=0)
    assert sorted(s["track_id"]) == [1, 2] and list(s.columns) == spot_check.SAMPLE_COLUMNS      # track 3 spans 4 frames
    assert (s["span"] == T).all() and (s["first_frame"] == 0).all() and (s["last_frame"] == T - 1).all()
    assert s.equals(spot_check.sample_segments(nodes, 10, 30, 0))
    many = pd.DataFrame([{"frame": f, "label": 1, "track_id": k, "y": 1.0, "x": 1.0} for k in range(1, 101) for f in range(12)])
    a, b = spot_check.sample_segments(many, 10, 30, 0), spot_check.sample_segments(many, 10, 30, 1)
    assert len(a) == len(b) == 30 and a["track_id"].is_unique and set(a["track_id"]) != set(b["track_id"])
    assert len(spot_check.sample_segments(nodes, min_len=100, n=30)) == 0


def test_clip_marks_only_this_tracks_regions_and_crops_around_it(world):
    stack, labels, nodes = world
    c = spot_check.build_clip(stack, labels, nodes, track_id=2, max_frames=10, pad=2)
    assert list(c["frames"]) == list(range(0, 12)) and c["n_frames_total"] == T                  # first 10 frames + 2 pad (first frame is 0)
    y0, x0 = c["origin"]
    t, h, w = c["images"].shape
    assert t == 12 and c["this"].shape == c["others"].shape == (12, h, w) and h >= 64 and w >= 64
    assert 0 <= y0 and y0 + h <= H and 0 <= x0 and x0 + w <= W
    assert np.array_equal(c["images"][3], stack[3, y0:y0 + h, x0:x0 + w])
    assert c["this"][0].sum() == 36 and c["others"][0].sum() == 0                                    # the 6 x 6 region of track 2 only
    assert not (c["this"] & c["others"]).any()
    ys, xs = np.nonzero(c["this"][0])
    assert (ys.min() + y0, xs.min() + x0) == (50, 60)


def test_clip_of_a_track_near_the_corner_stays_inside_the_roi_and_shows_neighbours_as_others(world):
    stack, labels, nodes = world
    c = spot_check.build_clip(stack, labels, nodes, track_id=1, max_frames=60, pad=2)
    y0, x0 = c["origin"]
    assert (y0, x0) == (0, 0) and c["images"].shape[1:] == (64, 64)                              # clamped to the corner
    assert list(c["frames"]) == list(range(T))                                                    # the whole track fits in max_frames
    assert c["this"].sum() == T * 25                                                              # its own 5 x 5 region in every frame
    assert c["others"].sum() == T * 6 * 4                                                         # the corner of track 2 (rows 50-55, cols 60-63) is in the crop
    big = spot_check.build_clip(stack, labels, nodes, track_id=3, margin=60)
    assert big["others"].sum() > 0 and big["this"].sum() > 0 and list(big["frames"]) == list(range(0, 6))


def test_verdicts_are_saved_replaced_counted_and_validated(tmp_path):
    path = tmp_path / "spot_check.csv"
    row = {"track_id": 7, "first_frame": 0, "last_frame": 40, "n_detections": 41, "span": 41}
    assert spot_check.load_verdicts(path).empty
    spot_check.record_verdict(path, row, "good")
    spot_check.record_verdict(path, {**row, "track_id": 9}, "id_swap")
    v = spot_check.record_verdict(path, row, "outline_wrong")                                     # a second mark replaces the first
    assert len(v) == 2 and v.set_index("track_id").loc[7, "verdict"] == "outline_wrong"
    c = spot_check.counts(pd.read_csv(path))
    assert c == {"good": 0, "outline_wrong": 1, "id_swap": 1, "not_a_defect": 0, "marked": 2}
    with pytest.raises(ValueError, match="verdict"):
        spot_check.record_verdict(path, row, "maybe")
    assert spot_check.counts(spot_check.load_verdicts(tmp_path / "none.csv"))["marked"] == 0
