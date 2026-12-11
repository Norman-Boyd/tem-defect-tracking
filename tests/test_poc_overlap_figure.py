import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location("make_poc_overlap_figure", Path(__file__).parents[1] / "scripts" / "make_poc_overlap_figure.py")
fig = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fig)


def square(shape, y, x, size):
    m = np.zeros(shape, bool)
    m[y:y + size, x:x + size] = True
    return m


def test_overlap_parts_split_the_pixels_and_give_intersection_over_union():
    a, b = square((30, 30), 5, 5, 10), square((30, 30), 5, 10, 10)               # 10x10 squares shifted by 5 columns
    both, rest, iou = fig.overlap_parts(a, b)
    assert both.sum() == 50 and rest.sum() == 100 and not (both & rest).any()
    assert iou == pytest.approx(50 / 150)
    assert (both | rest).sum() == (a | b).sum()


def test_window_is_square_inside_the_roi_and_holds_both_masks():
    shape = (100, 100)
    a, b = square(shape, 2, 2, 10), square(shape, 5, 8, 10)                       # near the corner
    y0, y1, x0, x1 = fig.window(a, b, shape)
    assert y1 - y0 == x1 - x0 >= 40 and y0 >= 0 and x0 >= 0 and y1 <= 100 and x1 <= 100
    assert (a | b)[y0:y1, x0:x1].sum() == (a | b).sum()


def table():
    nodes = pd.DataFrame({
        "node_id": [0, 1, 2, 3, 4, 5], "frame": [0, 1, 0, 1, 0, 1], "label": [1, 1, 2, 2, 3, 3],
        "y": [100.0, 100.0, 100.0, 100.0, 5.0, 5.0], "x": [100.0, 100.0, 200.0, 200.0, 100.0, 100.0],
        "area": [150.0, 150.0, 150.0, 150.0, 150.0, 150.0], "track_id": [1, 1, 2, 2, 3, 3]})
    nodes = pd.concat([nodes, nodes.assign(node_id=nodes["node_id"] + 6, frame=nodes["frame"] + 2, track_id=nodes["track_id"])], ignore_index=True)
    edges = pd.DataFrame({"source": [0, 2, 4], "target": [1, 3, 5], "type": "link", "dt": 1, "iou": [0.9, 0.62, 0.6]})
    return nodes, edges


def test_pick_link_takes_the_overlap_closest_to_the_target_inside_the_rules():
    nodes, edges = table()
    row = fig.pick_link(nodes, edges, min_span=2, shape=(300, 300))
    assert row["source"] == 2 and row["target"] == 3                               # 0.9 is out of range; node 4 is at the ROI edge
    nodes = nodes[nodes["frame"] < 2]                                              # tracks of two frames
    with pytest.raises(ValueError, match="no link"):
        fig.pick_link(nodes, edges, min_span=5, shape=(300, 300))
    edges2 = edges.assign(type=["gap", "link", "link"])
    assert fig.pick_link(*table()[:1], edges2, min_span=2, shape=(300, 300))["source"] == 2   # only link edges count
