import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

from defects import detect, filters, segment

CFG = {
    "detect": dict(min_sigma=1.0, max_sigma=6.0, num_sigma=10, threshold_snr=4.0, min_distance_px=2, merge_radius_px=2,
                   snap_radius_px=2, log_overlap=0.5, min_seed_depth=3.0),
    "segment": dict(half_depth=0.5, min_area_px=6),
    "filters": dict(max_area_px=2000, max_elongation=4.0, max_len_px=60, min_snr=4.0),
}


CFG5 = {**CFG, "detect": {**CFG["detect"], "threshold_snr": 5.0, "min_seed_depth": 3.75},
        "filters": {**CFG["filters"], "min_snr": 5.0}}      # 5 sigma: unit Gaussian noise essentially never reaches it


def noise(shape, seed=0):
    """z-like background: zero-mean, unit-sigma, correlated over ~1 px (M1 smooths with sigma 1 px)."""
    n = ndi.gaussian_filter(np.random.default_rng(seed).normal(size=shape), 1.0)
    return ((n - n.mean()) / n.std()).astype(np.float32)


def gauss(shape, cy, cx, amp, sig):
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    return amp * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sig**2))


def seeds_at(z, pts):
    return pd.DataFrame({"y": [p[0] for p in pts], "x": [p[1] for p in pts], "sigma": np.nan,
                         "depth": [float(z[p]) for p in pts], "source": "log"})


def test_candidates_find_every_blob_within_one_pixel():
    shape = (128, 128)
    pts = [(30, 30), (30, 90), (90, 30), (90, 90), (64, 64)]
    z = noise(shape) + sum(gauss(shape, cy, cx, 9.0, 2.0) for cy, cx in pts)
    c = detect.find_candidates(z, CFG["detect"])
    for cy, cx in pts:
        d = np.hypot(c["y"] - cy, c["x"] - cx)
        assert d.min() <= 1.0, (cy, cx)
        assert (d <= 3.0).sum() == 1, (cy, cx)               # one seed per blob, not one per LoG scale


def test_pure_noise_gives_no_detections_at_5_sigma():
    for seed in (3, 4, 5):
        r = detect.detect_frame(noise((128, 128), seed=seed), CFG5, None)
        assert r["table"]["kept"].sum() == 0


def test_candidate_depth_is_the_z_at_the_snapped_peak_and_seeds_are_unique():
    shape = (96, 96)
    z = noise(shape, 1) + gauss(shape, 40, 40, 8.0, 2.5)
    c = detect.find_candidates(z, CFG["detect"])
    assert np.allclose(c["depth"], z[c["y"], c["x"]])
    assert not c.duplicated(["y", "x"]).any()
    assert (c["depth"] >= CFG["detect"]["min_seed_depth"]).all()


def test_half_depth_area_matches_the_analytic_gaussian_contour():
    shape, sig, amp = (80, 80), 4.0, 10.0
    z = gauss(shape, 40, 40, amp, sig)
    labels, info = segment.segment_seeds(z, seeds_at(z, [(40, 40)]), CFG["segment"])
    assert labels.max() == 1
    area = (labels == 1).sum()
    r = sig * np.sqrt(2 * np.log(2))                      # half-maximum radius
    assert area == pytest.approx(np.pi * r**2, rel=0.1)
    assert info.loc[1, "depth"] == pytest.approx(amp)
    assert info.loc[1, "n_seeds"] == 1


@pytest.mark.parametrize("d, n_regions", [(9, 1), (14, 2)])
def test_unresolved_doublet_is_one_region_and_resolved_pair_is_two(d, n_regions):
    """Two sigma=3 Gaussians. Midpoint height is 2*10*exp(-d^2/72): 6.5 at d=9 (above half the peak, 5: one defect),
    2.7 at d=14 (below half: two defects). Both have two seeds, only the saddle decides."""
    shape = (60, 90)
    z = gauss(shape, 30, 45 - d / 2, 10.0, 3.0) + gauss(shape, 30, 45 + d / 2, 10.0, 3.0)
    pts = [(30, int(round(45 - d / 2))), (30, int(round(45 + d / 2)))]
    labels, info = segment.segment_seeds(z, seeds_at(z, pts), CFG["segment"])
    assert labels.max() == n_regions
    assert info["n_seeds"].sum() == 2
    if n_regions == 1:
        assert info.loc[1, "n_seeds"] == 2
        assert labels[30, 45 - d // 2] == labels[30, 45 + d // 2] == 1
    else:
        assert labels[30, 45 - d // 2] != labels[30, 45 + d // 2]


def test_regions_of_different_seeds_never_share_a_label_or_touch_through_another_group():
    shape = (60, 120)
    z = sum(gauss(shape, 30, cx, 8.0, 2.5) for cx in (20, 50, 80, 100))
    pts = [(30, cx) for cx in (20, 50, 80, 100)]
    labels, _ = segment.segment_seeds(z, seeds_at(z, pts), CFG["segment"])
    assert labels.max() == 4
    for lab in range(1, 5):
        _, n = ndi.label(labels == lab, structure=np.ones((3, 3)))
        assert n == 1                                                 # each region is one connected piece


def test_basin_saddles_is_the_highest_pass_between_touching_basins():
    basins = np.array([[1, 1, 1, 2, 2], [1, 1, 1, 2, 2], [3, 3, 3, 2, 2]])
    z = np.array([[5, 4, 3, 2, 6], [5, 4, 3.5, 2.5, 6], [1, 1, 1, 2, 6]], np.float32)
    s = segment.basin_saddles(basins, z).set_index(["a", "b"])["saddle"]
    assert s[(1, 2)] == pytest.approx(2.5)             # best pair across the 1|2 boundary: (3.5, 2.5) -> 2.5
    assert s[(1, 3)] == pytest.approx(1.0) and s[(2, 3)] == pytest.approx(1.0)
    assert len(s) == 3


def test_region_features_columns_and_values():
    shape = (60, 60)
    z = gauss(shape, 30, 30, 8.0, 3.0)
    labels, info = segment.segment_seeds(z, seeds_at(z, [(30, 30)]), CFG["segment"])
    t = segment.region_features(labels, z, info)
    for c in ["label", "y", "x", "area", "depth", "eq_diam", "eccentricity", "orientation", "mean_int",
              "bbox_y0", "bbox_x0", "bbox_y1", "bbox_x1", "n_seeds"]:
        assert c in t.columns
    row = t.iloc[0]
    assert (row.y, row.x) == pytest.approx((30, 30), abs=0.1)
    assert row.depth == pytest.approx(8.0)
    assert row.eq_diam == pytest.approx(2 * np.sqrt(row.area / np.pi))
    assert row.eccentricity < 0.3                              # round


def test_rejection_reasons_each_rule_and_combinations():
    tab = pd.DataFrame({
        "area":       [40.0, 3000.0, 3.0, 40.0, 40.0, 40.0, 40.0],
        "elongation": [1.5,  1.5,    1.5, 6.0,  6.0,  1.5,  6.0],
        "major":      [8.0,  60.0,   2.0, 80.0, 30.0, 8.0,  80.0],      # row 4: elongated but short -> kept (a real elongated defect)
        "depth":      [5.0,  5.0,    5.0, 5.0,  5.0,  2.0,  2.0],
        "y":          [100.0] * 7, "x": [100.0] * 7,
    })
    out = filters.rejection_reasons(tab, CFG["filters"], (200, 200), (slice(10, 200), slice(0, 190)), min_area_px=6)
    assert list(out) == ["", "too_large", "too_small", "band", "", "low_snr", "band|low_snr"]
    tab.loc[0, "x"] = 195.0                                              # centroid in the padded margin
    assert filters.rejection_reasons(tab, CFG["filters"], (200, 200), (slice(10, 200), slice(0, 190)), 6)[0] == "outside_valid"
    tab["kept"] = tab.index.isin([1]) & False
    tab["reject_reason"] = out
    assert filters.reason_counts(tab)["band"] == 2


def test_shape_limits_set_to_none_switch_those_filters_off_and_leave_the_rest():
    tab = pd.DataFrame({
        "area":       [40.0, 3000.0, 3.0, 40.0, 40.0],
        "elongation": [1.5,  1.5,    1.5, 6.0,  6.0],
        "major":      [8.0,  60.0,   2.0, 80.0, 30.0],
        "depth":      [5.0,  5.0,    5.0, 5.0,  2.0],
        "y":          [100.0] * 5, "x": [100.0] * 5,
    })
    shape, valid = (200, 200), (slice(10, 200), slice(0, 190))
    no_band = {**CFG["filters"], "max_elongation": None}
    assert list(filters.rejection_reasons(tab, no_band, shape, valid, min_area_px=6)) == ["", "too_large", "too_small", "", "low_snr"]
    no_len = {**CFG["filters"], "max_len_px": None}                              # either half of the band rule being None switches it off
    assert list(filters.rejection_reasons(tab, no_len, shape, valid, min_area_px=6)) == ["", "too_large", "too_small", "", "low_snr"]
    no_area = {**CFG["filters"], "max_area_px": None}
    assert list(filters.rejection_reasons(tab, no_area, shape, valid, min_area_px=6)) == ["", "", "too_small", "band", "low_snr"]       # the last row is elongated but short: not a band
    none = {**CFG["filters"], "max_area_px": None, "max_elongation": None}
    assert list(filters.rejection_reasons(tab, none, shape, valid, min_area_px=6)) == ["", "", "too_small", "", "low_snr"]
    with pytest.raises(KeyError):                                                # None is a value; a missing key is still an error
        filters.rejection_reasons(tab, {k: v for k, v in CFG["filters"].items() if k != "max_elongation"}, shape, valid, 6)


def test_detect_frame_keeps_blobs_rejects_the_band_and_labels_are_consistent():
    shape = (128, 256)
    z = noise(shape, 5)
    blobs = [(30, 40), (90, 80), (40, 200), (100, 150)]
    for cy, cx in blobs:
        z += gauss(shape, cy, cx, 8.0, 2.0)
    z[62:65, 20:240] += 7.0                                              # a 220 px long, 3 px wide ridge: a bend contour
    valid = (slice(0, 128), slice(0, 256))
    bg = np.full(shape, 111.0, np.float32)
    r = detect.detect_frame(z, CFG, valid, bg)
    t, kept, rej = r["table"], r["kept"], r["rejected"]
    # blobs are kept
    for cy, cx in blobs:
        assert kept[cy, cx] > 0
    # the ridge merges into one long region (no saddle below half depth along it) and is rejected as a band
    assert (kept[62:65, 20:240] > 0).sum() == 0
    assert (rej[62:65, 20:240] > 0).any()
    assert t.loc[~t.kept, "reject_reason"].str.contains("band").any()
    # labels: disjoint arrays, one label per table row, kept flag matches the array it is in
    assert not ((kept > 0) & (rej > 0)).any()
    assert set(np.unique(kept[kept > 0])) == set(t.loc[t.kept, "label"])
    assert set(np.unique(rej[rej > 0])) == set(t.loc[~t.kept, "label"])
    assert t["label"].is_unique
    assert (t["bg_gl"] == 111.0).all()
    assert kept.dtype == rej.dtype == np.uint32


def test_negative_control_polarity_flips_the_sign_of_what_is_found():
    shape = (96, 96)
    z = noise(shape, 2) + gauss(shape, 48, 48, 9.0, 2.0)
    pos = detect.detect_frame(z, CFG5, None)
    neg = detect.detect_frame(z, CFG5, None, polarity=-1)
    assert pos["table"]["kept"].sum() == 1
    assert neg["table"]["kept"].sum() == 0


def test_empty_frame_returns_empty_but_well_formed_results():
    r = detect.detect_frame(noise((64, 64), 7) * 0.1, CFG, None)
    assert r["kept"].shape == r["rejected"].shape == (64, 64)
    assert r["kept"].max() == r["rejected"].max() == 0
    assert len(r["table"]) == 0
