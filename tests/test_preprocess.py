import tracemalloc

import numpy as np
import pytest

from defects import preprocess as pp

PCFG = dict(background="gaussian", bg_sigma_px=15, poly_order=2, denoise_sigma_px=1.0, temporal_median=False,
            normalize="local", local_block_px=16, local_smooth_blocks=1.0, local_sigma_floor_frac=0.25)

BLOBS = [(60, 60), (60, 130), (130, 60), (130, 130), (96, 96)]


def make_frame(seed=0, shape=(192, 192), tilt=(40.0, -25.0), noise=3.0, blob_amp=-60.0, blobs=BLOBS, noise_map=None):
    """Tilted background with dark Gaussian blobs (sigma 2 px) and white noise. Dark = defect, as in the data."""
    rng = np.random.default_rng(seed)
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    f = 120 + tilt[0] * (y / h - 0.5) + tilt[1] * (x / w - 0.5)
    for cy, cx in blobs:
        f += blob_amp * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * 2.0**2))
    sig = noise if noise_map is None else noise_map
    return (f + rng.normal(size=shape) * sig).astype(np.float32)


CENTRAL = (slice(40, -40), slice(40, -40))   # Gaussian background with reflect borders is biased within ~sigma of the edge


def test_flatten_inverts_defects_and_removes_tilt():
    f = make_frame()
    r = pp.flatten(f, PCFG)
    assert all(r[cy, cx] > 25 for cy, cx in BLOBS)                      # dark defects are now bright
    assert abs(np.median(r[CENTRAL])) < 1.0                            # background near 0
    assert pp.background_flatness(r, CENTRAL, margin=5) < 2.0
    assert pp.background_flatness(-f + np.median(f), CENTRAL, margin=5) > 6 * pp.background_flatness(r, CENTRAL, margin=5)


def test_flatten_with_no_background_keeps_the_tilt_and_only_flips_and_smooths():
    f = make_frame(blobs=[])
    none = pp.flatten(f, {**PCFG, "background": "none"})
    gauss = pp.flatten(f, PCFG)
    assert np.ptp(none) > 3 * np.ptp(gauss)                                       # the tilt of 40 and 25 gray levels is still there
    assert np.corrcoef(none.ravel(), (-f).ravel())[0, 1] > 0.98                    # a flipped, lightly smoothed copy of the frame
    assert abs(float(none.mean())) < 0.5                                           # centred on the frame mean, a constant


def test_flatten_rejects_unknown_method():
    with pytest.raises(ValueError, match="background"):
        pp.flatten(make_frame(), {**PCFG, "background": "median"})


def test_poly_background_recovers_plane_despite_dark_blobs():
    f = make_frame(noise=1.0, blob_amp=-80.0)
    plane = make_frame(noise=0.0, blob_amp=0.0)
    assert np.abs(pp.poly_background(f, order=1) - plane).max() < 1.5


def test_local_normalization_equalizes_heteroscedastic_noise_global_does_not():
    sig = np.where(np.arange(192)[None, :] < 96, 2.0, 8.0) * np.ones((192, 1))
    f = make_frame(noise_map=sig, blobs=[], tilt=(0.0, 0.0))
    left, right = (slice(30, -30), slice(20, 70)), (slice(30, -30), slice(122, 172))
    r = pp.flatten(f, PCFG)
    zl, _ = pp.normalize(r, PCFG)
    zg, _ = pp.normalize(r, {**PCFG, "normalize": "global"})
    assert pp.mad_sigma(zl[left]) == pytest.approx(1.0, rel=0.2) and pp.mad_sigma(zl[right]) == pytest.approx(1.0, rel=0.2)
    assert pp.mad_sigma(zg[right]) / pp.mad_sigma(zg[left]) > 3          # global z keeps the 4x noise contrast
    assert pp.noise_homogeneity(zl, CENTRAL, block=32, offset=16) < pp.noise_homogeneity(zg, CENTRAL, block=32, offset=16)


def test_global_normalization_is_unit_sigma_zero_centre_on_valid_region_only():
    f = make_frame(blobs=[])
    f[:10] += 500 * np.random.default_rng(1).normal(size=f[:10].shape).astype(np.float32)   # garbage outside the valid region
    valid = (slice(20, None), slice(None))
    r = pp.flatten(f, {**PCFG, "denoise_sigma_px": 0})
    z, info = pp.normalize(r, {**PCFG, "normalize": "global"}, valid)
    assert info["sigma_global"] == pytest.approx(pp.mad_sigma(r[valid]))
    assert abs(np.median(z[valid])) < 1e-3 and pp.mad_sigma(z[valid]) == pytest.approx(1.0, abs=1e-3)
    assert z.shape == f.shape and np.isfinite(z).all()                    # outside pixels are still normalized and returned


def test_blob_stays_well_above_background_after_normalization():
    z, _ = pp.normalize(pp.flatten(make_frame(), PCFG), PCFG)
    yy, xx = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    far = np.ones(z.shape, bool)
    for cy, cx in BLOBS:
        far &= np.hypot(yy - cy, xx - cx) > 12                              # background pixels only
    bg = z[CENTRAL][far[CENTRAL]]
    assert abs(np.median(bg)) < 0.2 and pp.mad_sigma(bg) == pytest.approx(1.0, rel=0.25)
    assert all(z[cy, cx] > 5 for cy, cx in BLOBS)


def test_block_maps_handle_non_multiple_shapes_and_recover_sigma():
    r = np.random.default_rng(0).normal(scale=4.0, size=(100, 70)).astype(np.float32) + 7
    c, s = pp.block_center_scale(r, 32)
    assert c.shape == s.shape == r.shape and np.isfinite(c).all() and np.isfinite(s).all()
    assert np.median(c) == pytest.approx(7, abs=0.4) and np.median(s) == pytest.approx(4.0, rel=0.1)


def test_disk_footprint_is_a_circle():
    dy, dx = pp.disk_offsets(16)
    assert len(dy) == 797 and (dy ** 2 + dx ** 2).max() <= 256                    # integer points with dy^2 + dx^2 <= 16^2
    assert {(0, 16), (16, 0), (0, -16), (-16, 0)} <= set(zip(dy.tolist(), dx.tolist()))
    assert (16, 16) not in set(zip(dy.tolist(), dx.tolist()))                     # the corner of the 33 x 33 square is not in the circle


def test_disk_maps_equal_the_median_and_mad_of_the_circle_at_grid_points():
    r = np.random.default_rng(1).normal(scale=4.0, size=(90, 75)).astype(np.float32) ** 3 / 10      # heavy-tailed on purpose
    radius = 9
    c, s = pp.disk_center_scale(r, radius, stride=1)                              # stride 1: every pixel is a grid point
    rp = np.pad(r, radius, mode="reflect")
    for y, x in ((0, 0), (40, 30), (89, 74), (5, 60)):
        dy, dx = pp.disk_offsets(radius)
        v = rp[y + radius + dy, x + radius + dx]
        assert c[y, x] == pytest.approx(np.median(v), rel=1e-5, abs=1e-5)
        assert s[y, x] == pytest.approx(1.4826 * np.median(np.abs(v - np.median(v))), rel=1e-5, abs=1e-5)


def test_disk_maps_handle_odd_shapes_strides_and_recover_sigma():
    r = np.random.default_rng(0).normal(scale=4.0, size=(100, 70)).astype(np.float32) + 7
    for stride in (1, 4, 7):                                                      # a stride that does not divide the shape
        c, s = pp.disk_center_scale(r, 16, stride)
        assert c.shape == s.shape == r.shape and c.dtype == s.dtype == np.float32 and np.isfinite(c).all() and np.isfinite(s).all()
        assert np.median(c) == pytest.approx(7, abs=0.4) and np.median(s) == pytest.approx(4.0, rel=0.1)
    c4, s4 = pp.disk_center_scale(r, 16, 4)
    c1, s1 = pp.disk_center_scale(r, 16, 1)
    assert np.abs(c4 - c1).max() < 0.5 and np.abs(s4 - s1).max() < 0.5            # the grid + interpolation changes little


def test_disk_normalize_scores_a_blob_like_the_block_one_and_rejects_bad_modes():
    f = make_frame()
    r = pp.flatten(f, PCFG)
    z, info = pp.normalize(r, {**PCFG, "normalize": "disk", "local_radius_px": 16})
    assert z.shape == f.shape and "sigma_local_p50" in info
    assert all(z[cy, cx] > 5 for cy, cx in BLOBS)
    with pytest.raises(ValueError, match="normalize"):
        pp.normalize(r, {**PCFG, "normalize": "square"})


def test_flat_blocks_do_not_blow_up_z():
    f = make_frame(blobs=[])
    f[:64, :64] = 120.0                                                    # perfectly flat corner: block MAD = 0
    z, _ = pp.normalize(pp.flatten(f, PCFG), PCFG)
    assert np.isfinite(z).all() and np.abs(z[:64, :64]).max() < 50


def test_temporal_median_removes_single_frame_spike_keeps_static_defect():
    base = [make_frame(seed=s, blobs=[(96, 96)]) for s in range(6)]
    spike = (40, 150)
    base[3] = base[3].copy()
    base[3][spike] -= 300                                                  # one-frame dark flash
    stack = np.stack(base)
    off = list(pp.preprocess_stack(stack, PCFG))
    on = list(pp.preprocess_stack(stack, {**PCFG, "temporal_median": True}))
    assert [i for i, *_ in on] == list(range(6))
    assert off[3][1][spike] > 5 and on[3][1][spike] < 2
    assert all(z[96, 96] > 5 for _, z, _ in on)                            # includes the 2-frame windows at both ends


def test_preprocess_stack_parallel_equals_serial_and_streams():
    stack = np.stack([make_frame(seed=s, shape=(256, 256), blobs=[(100, 100)]) for s in range(60)])
    a = [(i, z.copy()) for i, z, _ in pp.preprocess_stack(stack[:8], PCFG, workers=1)]
    b = [(i, z.copy()) for i, z, _ in pp.preprocess_stack(stack[:8], PCFG, workers=2)]
    assert all(i == j and np.array_equal(x, y) for (i, x), (j, y) in zip(a, b))
    tracemalloc.start()
    n = 0
    for _, z, info in pp.preprocess_stack(stack, PCFG, workers=1):
        n += 1
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert n == 60 and peak < 0.5 * stack.nbytes                          # a few frames in flight, not the stack


def test_compare_backgrounds_prefers_gaussian_on_banded_frame():
    h = w = 192
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    # Bands ~85 px wide along the diagonal: wide against a 6 px Gaussian, which follows them; a plane or quadratic cannot.
    f = make_frame(blobs=[(60, 60), (130, 130)]) + 25 * np.cos(2 * np.pi * (x + y) / 120).astype(np.float32)
    rows = {r["method"]: r for r in pp.compare_backgrounds(f[None], [0], {**PCFG, "bg_sigma_px": 6}, CENTRAL)}
    assert rows["gaussian"]["flatness_rms_gl"] < 0.5 * rows["poly2"]["flatness_rms_gl"]


def test_valid_slices():
    assert pp.valid_slices(None) is None
    assert pp.valid_slices([10, 1024, 0, 1002]) == (slice(10, 1024), slice(0, 1002))
