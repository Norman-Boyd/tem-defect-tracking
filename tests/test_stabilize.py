import numpy as np
import pytest
from scipy import ndimage as ndi

from defects import stabilize


def make_stack(n=40, size=128, seed=1, mode="wrap"):
    """Textured base image shifted by a smooth, known sub-pixel trajectory.

    mode="wrap" gives a periodic image, which the phase-normalized estimator handles well. Real frames
    are not periodic; see test_phase_estimator_biased_to_zero_on_nonperiodic_frames.
    """
    rng = np.random.default_rng(seed)
    base = ndi.gaussian_filter(rng.normal(size=(size, size)), 1.2, mode=mode).astype(np.float32)
    base *= 40 / base.std()
    t = np.arange(n)
    true = np.stack([0.05 * t + 1.5 * np.sin(t / 9), -0.08 * t + 0.5 * np.cos(t / 7)], axis=1)  # (dy, dx)
    true -= true[0]
    stack = np.stack([ndi.shift(base, s, order=3, mode=mode) for s in true]).astype(np.float32)
    stack += rng.normal(scale=0.1, size=stack.shape).astype(np.float32)
    return stack, true


def test_estimated_shifts_undo_known_drift():
    stack, true = make_stack()
    est = stabilize.estimate_shifts(stack, smooth=False, workers=1)["raw_shifts"]
    # The shift that registers a frame is minus the shift that was applied to it.
    assert np.abs(est + true).max() < 0.1


def test_phase_estimator_biased_to_zero_on_nonperiodic_frames():
    """Documents why residuals are measured with a different estimator than the one that stabilizes."""
    stack, true = make_stack(n=12, size=256, mode="reflect")
    phase = stabilize.pair_shifts(stack, [(0, i) for i in range(1, 12)], workers=1, method="phase")
    xcorr = stabilize.pair_shifts(stack, [(0, i) for i in range(1, 12)], workers=1, method="xcorr", upsample_factor=100)
    assert np.abs(phase + true[1:]).max() > 0.5     # phase-normalized: pulled toward 0
    assert np.abs(xcorr + true[1:]).max() < 0.15    # band-passed + windowed: recovers the drift


def test_matches_existing_rigid_register():
    stack, _ = make_stack()
    reg = stabilize._registration()
    ref = reg.rigid_register(stack)
    mine = stabilize.estimate_shifts(stack, workers=1)
    assert np.allclose(mine["shifts"], ref.shifts)
    assert np.array_equal(mine["outliers"], ref.outliers)
    out = np.stack(list(stabilize.corrected_frames(stack, mine["shifts"], workers=1)))
    assert np.allclose(out, ref.corrected, atol=1e-4)


def test_matches_existing_sequential():
    stack, _ = make_stack()
    reg = stabilize._registration()
    ref = reg.rigid_register_sequential(stack)
    mine = stabilize.estimate_shifts(stack, reference_mode="sequential", workers=1)
    assert np.allclose(mine["shifts"], ref.shifts)
    assert np.allclose(mine["raw_shifts"], ref.raw_shifts)


def test_parallel_equals_serial():
    stack, _ = make_stack(n=12)
    a = stabilize.estimate_shifts(stack, smooth=False, workers=1)["raw_shifts"]
    b = stabilize.estimate_shifts(stack, smooth=False, workers=2)["raw_shifts"]
    assert np.allclose(a, b)
    s = a
    f1 = np.stack(list(stabilize.corrected_frames(stack, s, workers=1)))
    f2 = np.stack(list(stabilize.corrected_frames(stack, s, workers=2)))
    assert np.array_equal(f1, f2)


def test_residual_small_after_stabilizing_and_large_before():
    stack, _ = make_stack()
    est = stabilize.estimate_shifts(stack, workers=1)
    fixed = np.stack(list(stabilize.corrected_frames(stack, est["shifts"], workers=1)))
    after = stabilize.residual_report(fixed, blocks=(2, 2), block_every=5, block_lags=(1,), workers=1)
    before = stabilize.residual_report(stack, blocks=(2, 2), block_every=5, block_lags=(1,), workers=1)
    assert after["consecutive"]["rms_px"] < 0.15
    assert after["to_reference"]["rms_px"] < 0.15
    assert before["to_reference"]["rms_px"] > 5 * after["to_reference"]["rms_px"]
    # A purely rigid motion leaves no spread between blocks.
    assert after["blocks"]["by_lag"]["1"]["spread_median_px"] < 0.15


def test_block_spread_detects_non_uniform_motion():
    base = ndi.gaussian_filter(np.random.default_rng(2).normal(size=(256, 256)), 2.5).astype(np.float32) * 40
    stack = np.stack([base, base.copy()])
    stack[1, :, 128:] = ndi.shift(base, (0, 1.0), order=3, mode="reflect")[:, 128:]   # right half moves 1 px
    rep = stabilize.residual_report(stack, blocks=(1, 2), block_every=1, block_lags=(1,), workers=1)
    assert rep["blocks"]["by_lag"]["1"]["spread_median_px"] > 0.3


def test_block_regions_tile_the_frame():
    regs = stabilize.block_regions((100, 90), (3, 2))
    mask = np.zeros((100, 90), int)
    for r in regs:
        mask[r] += 1
    assert (mask == 1).all()


def test_compare_trajectories_ignores_constant_offset():
    a = np.cumsum(np.ones((10, 2)), axis=0)
    assert stabilize.compare_trajectories(a, a + 3)["max_px"] == pytest.approx(0, abs=1e-12)


def make_staircase(n_acq=8, dup=3, size=128, seed=3, max_step=18.0):
    """Acquisitions that jump by up to `max_step` px each, every one shown `dup` times (screen-capture duplicates)."""
    rng = np.random.default_rng(seed)
    base = ndi.gaussian_filter(rng.normal(size=(size, size)), 1.2, mode="wrap").astype(np.float32)
    base *= 40 / base.std()
    acq = np.cumsum(rng.uniform(-max_step, max_step, (n_acq, 2)), axis=0)
    acq -= acq[0]
    true = np.repeat(acq, dup, axis=0)
    stack = np.stack([ndi.shift(base, s, order=3, mode="wrap") for s in true]).astype(np.float32)
    stack += rng.normal(scale=0.1, size=stack.shape).astype(np.float32)
    return stack, true


def test_sequential_checked_follows_large_steps_and_duplicates():
    stack, true = make_staircase()
    est = stabilize.estimate_shifts(stack, reference_mode="sequential_checked", estimator="xcorr", workers=1)
    assert not est["outliers"].any()
    assert np.abs(est["shifts"] + true).max() < 0.3     # about 0.05 px per step, accumulated over 7 large steps
    for k in range(0, len(stack), 3):               # frames that repeat an acquisition get exactly the same shift
        assert np.array_equal(est["shifts"][k:k + 3], np.repeat(est["shifts"][k:k + 1], 3, axis=0))


def test_old_sequential_discards_large_steps_on_duplicated_frames():
    """Documents why `sequential_checked` exists: with most steps exactly 0 the step-size test flags every real step."""
    stack, true = make_staircase()
    old = stabilize.estimate_shifts(stack, reference_mode="sequential", workers=1)
    assert np.abs(old["shifts"] + true).max() > 5.0


def test_sequential_checked_flags_a_blank_frame_and_keeps_going():
    stack, true = make_staircase()
    stack[10] = 0.0                                  # a glitch frame
    est = stabilize.estimate_shifts(stack, reference_mode="sequential_checked", estimator="xcorr", workers=1)
    assert est["outliers"][10] and est["outliers"].sum() == 1
    ok = np.arange(len(stack)) != 10
    assert np.abs(est["shifts"][ok] + true[ok]).max() < 0.3


def test_alignment_ncc_separates_a_wrong_shift_from_a_large_right_one():
    stack, true = make_staircase()
    a, b = stack[0], stack[9]
    right = -true[9]
    before, after = stabilize.alignment_ncc(a, b, right)
    assert after > 0.95 and before < after
    _, wrong = stabilize.alignment_ncc(a, b, right + np.array([9.0, -7.0]))
    assert wrong < 0.5


def test_residual_report_on_a_clip_shorter_than_the_longest_block_lag():
    stack, _ = make_stack(n=10, size=128)
    rep = stabilize.residual_report(stack, workers=1)
    assert list(rep["blocks"]["by_lag"]) == ["1"]


def test_sequential_checked_lookahead_equals_serial_across_a_run_of_bad_frames():
    stack, _ = make_staircase(n_acq=10)
    stack[10:15] = 0.0                               # five failed frames in a row
    one = stabilize.estimate_shifts(stack, reference_mode="sequential_checked", estimator="xcorr", workers=1)
    many = stabilize.estimate_shifts(stack, reference_mode="sequential_checked", estimator="xcorr", workers=3)
    assert np.array_equal(one["shifts"], many["shifts"]) and np.array_equal(one["outliers"], many["outliers"])
    assert one["outliers"][10:15].all() and one["outliers"].sum() == 5
