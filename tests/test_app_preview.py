import numpy as np
import pytest

from defects.app import preview as pv_mod
from defects.poc import s1_ignore, s2_outlines


def _open(synth):
    cfg, stack = synth
    from defects.app import status

    return cfg, stack, pv_mod.Preview(status.output_path(cfg, "ST"))


def test_preview_equals_what_s2_computes_for_the_frame(synth):
    cfg, stack, pv = _open(synth)
    roi = cfg["roi"]
    paths = [np.array([[30.0, -5.0], [60.0, 140.0]])]
    view = pv.view(roi)
    # what S1 and S2 would hold for this ROI
    dist = s1_ignore.distance_to_paths(view.shape[1:], paths)
    mask = (dist <= cfg["ignore"]["gb_width_px"] / 2).astype(np.uint8)
    bg_mean = s2_outlines.background_map(view, cfg["detect"]["bg_sigma_px"])
    cfgs = {s: s2_outlines.build_config(cfg, scale=s) for s in ("large", "small")}
    d = cfg["detect"]
    for k in (0, 3, 6):
        want = s2_outlines.detect_one(view[k], cfgs, mask, dist, bg_mean, d["bright_min_gl"], d["reliable_min_gl"])
        got = pv.run(cfg, k, paths)
        assert np.array_equal(got.real["kept"], want["kept"])
        assert got.real["table"].reset_index(drop=True).equals(want["table"].reset_index(drop=True))
        assert np.array_equal(got.ctx["ignore_mask"], mask) and np.array_equal(got.ctx["bg_mean"], bg_mean)
    assert got.summary()["kept"] > 0 and got.summary()["ignored_fraction"] > 0


def test_frame_is_the_roi_crop_and_mean_images(synth):
    cfg, stack, pv = _open(synth)
    r = cfg["roi"]
    assert np.array_equal(pv.frame(r, 2), stack[r["t0"] + 2, r["y0"]:r["y1"], r["x0"]:r["x1"]])
    assert np.allclose(pv.mean_first(r, 3), stack[r["t0"]:r["t0"] + 3, r["y0"]:r["y1"], r["x0"]:r["x1"]].mean(0), atol=1e-4)
    assert pv.mean_first_full(r, 3).shape == stack.shape[1:]


def test_a_threshold_change_reuses_the_score_maps_but_a_blur_change_does_not(synth, monkeypatch):
    cfg, _, pv = _open(synth)
    calls = []
    real = s2_outlines.score_maps
    monkeypatch.setattr(s2_outlines, "score_maps", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    pv.run(cfg, 2, [])
    assert len(calls) == 1
    stricter = {**cfg, "detect": {**cfg["detect"], "threshold_snr": cfg["detect"]["threshold_snr"] + 1.0}}
    a, b = pv.run(cfg, 2, []), pv.run(stricter, 2, [])
    assert len(calls) == 1
    assert b.summary()["kept"] < a.summary()["kept"]
    blurrier = {**cfg, "detect": {**cfg["detect"], "bg_sigma_px": 25}}
    pv.run(blurrier, 2, [])
    assert len(calls) == 2


def test_mirror_runs_the_chain_on_minus_z_with_the_same_rules(synth):
    cfg, _, pv = _open(synth)
    r = pv.run(cfg, 2, [], mirror=True)
    s = r.summary()
    assert s["mirror_ratio"] == pytest.approx(s["mirror_kept"] / s["kept"])
    assert s["mirror_kept"] < s["kept"]                       # the planted spots are dark: far more real outlines than mirror ones
    assert pv.run(cfg, 2, [], mirror=False).mirror is None


def test_steps_are_consistent_with_the_score(synth):
    cfg, _, pv = _open(synth)
    r = pv.run(cfg, 1, [])
    st = r.scores["steps"]["large"]
    assert np.allclose(st["blurred"] - r.frame, st["diff"], atol=1e-3)
    assert np.allclose(r.frame + st["diff"], st["blurred"], atol=1e-3)
    assert r.scores["z"]["large"].shape == r.frame.shape


def test_roi_checks(synth):
    cfg, _, pv = _open(synth)
    roi = dict(cfg["roi"])
    pv_mod.check_roi(roi, pv.shape, pv.valid)
    with pytest.raises(ValueError, match="filled in"):
        pv_mod.check_roi({**roi, "y0": 0}, pv.shape, pv.valid)
    with pytest.raises(ValueError, match="not inside"):
        pv_mod.check_roi({**roi, "x1": 999}, pv.shape, pv.valid)
    with pytest.raises(ValueError, match="frames"):
        pv_mod.check_roi({**roi, "t1": 99}, pv.shape, pv.valid)
