import numpy as np

from defects import instances as ins


def _disc(shape, cy, cx, r):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _circle_poly(cx, cy, r, n=72):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]


def test_polygon_area_and_mask_agree_for_a_circle():
    p = _circle_poly(32, 32, 10)
    assert abs(ins.polygon_area(p) - np.pi * 100) < 3
    assert abs(ins.polygon_mask(p, (64, 64)).sum() - np.pi * 100) < 6      # pixel-center rule: no boundary inflation


def test_polygon_mask_is_clipped_to_the_image():
    m = ins.polygon_mask(_circle_poly(0, 0, 10), (64, 64))
    assert m.shape == (64, 64) and 0 < m.sum() < np.pi * 100


def test_smaller_polygon_wins_overlap_and_cover_counts_it():
    big, small = _circle_poly(30, 30, 12), _circle_poly(30, 30, 4)
    lab, cover, st = ins.rasterize_instances([big, small], (64, 64))
    assert lab[30, 30] == 2 and lab[30, 40] == 1       # small drawn on top of big
    assert cover[30, 30] == 2 and cover[30, 40] == 1 and cover[0, 0] == 0
    lab2, _, _ = ins.rasterize_instances([small, big], (64, 64))
    assert lab2[30, 30] == 1                           # order of the input does not matter, size does
    assert st["overlap_px"][1] == st["area_px"][1]                       # the small one lies entirely inside the big one
    assert st["visible_px"][0] == st["area_px"][0] - st["area_px"][1] and st["visible_px"][1] == st["area_px"][1]


def test_two_touching_discs_are_split_and_one_disc_is_not():
    shape = (60, 100)
    two = _disc(shape, 30, 30, 12) | _disc(shape, 30, 50, 12)         # centers 20 apart, radii 12: a neck
    lab, comps = ins.split_touching(two, h=1.0)
    assert len(comps) == 1 and comps[0]["n_pieces"] == 2 and lab.max() == 2
    assert abs((lab == 1).sum() - (lab == 2).sum()) <= 0.05 * lab.astype(bool).sum()   # cut at the neck, roughly equal halves
    lab1, comps1 = ins.split_touching(_disc(shape, 30, 30, 12), h=1.0)
    assert comps1[0]["n_pieces"] == 1 and lab1.max() == 1


def test_separate_blobs_are_separate_components_with_unique_labels():
    shape = (60, 100)
    lab, comps = ins.split_touching(_disc(shape, 20, 20, 6) | _disc(shape, 40, 80, 6), h=1.0)
    assert len(comps) == 2 and lab.max() == 2 and set(np.unique(lab)) == {0, 1, 2}


def test_min_piece_merges_a_tiny_bump_back():
    shape = (60, 60)
    blob = _disc(shape, 30, 30, 12)
    bump = _disc(shape, 30, 42, 2)                                     # a 2 px radius bump on the edge
    _, comps = ins.split_touching(blob | bump, h=0.3, min_piece_px=40)
    assert comps[0]["n_pieces"] == 1


def test_iou_matrix_and_match_f1():
    gt = np.zeros((20, 20), np.int32)
    gt[2:8, 2:8] = 1
    gt[12:18, 12:18] = 2
    pred = np.zeros_like(gt)
    pred[2:8, 2:8] = 5                                                  # exact
    pred[12:18, 14:20] = 7                                              # IoU = 24 / 48 = 0.5
    pred[0:2, 14:18] = 9                                                # spurious
    iou, ids_a, ids_b = ins.iou_matrix(pred, gt)
    assert list(ids_a) == [5, 7, 9] and list(ids_b) == [1, 2]
    assert iou[0, 0] == 1.0 and abs(iou[1, 1] - 0.5) < 1e-9 and iou[2].sum() == 0
    r = ins.match_f1(pred, gt, 0.5)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 0)
    assert ins.match_f1(pred, gt, 0.6)["tp"] == 1
    assert ins.match_f1(np.zeros_like(gt), gt)["f1"] == 0.0


def test_small_dot_area_is_not_inflated():
    p = _circle_poly(10.0, 10.0, 2.5)                                  # a 5 px black dot: area 19.6
    assert abs(ins.polygon_mask(p, (21, 21)).sum() - np.pi * 2.5**2) <= 4


def _ellipse_poly(cx, cy, a, b, ang_deg, n=72):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(np.deg2rad(ang_deg)), np.sin(np.deg2rad(ang_deg))
    x, y = a * np.cos(t), b * np.sin(t)
    return np.c_[cx + c * x - s * y, cy + s * x + c * y]


def test_elongated_ellipses_are_not_split_at_any_angle():
    # regression: skimage h_maxima returned two tied pixels on the flat ridge of a 45 x 20 ellipse and cut it in two
    rng = np.random.default_rng(0)
    for a, b in [(20, 8), (45, 20), (60, 12)]:
        for _ in range(15):
            m = ins.polygon_mask(_ellipse_poly(*rng.uniform(80, 90, 2), a, b, rng.uniform(0, 180)), (170, 170))
            _, comps = ins.split_touching(m, h=1.0)
            assert comps[0]["n_pieces"] == 1, (a, b)


def test_two_overlapping_ellipses_are_still_split():
    m = ins.polygon_mask(_ellipse_poly(60, 60, 30, 12, 0), (120, 160)) | ins.polygon_mask(_ellipse_poly(100, 60, 30, 12, 0), (120, 160))
    _, comps = ins.split_touching(m, h=1.0)
    assert comps[0]["n_pieces"] == 2
