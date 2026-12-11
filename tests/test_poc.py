import json

import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml
from scipy import ndimage as ndi

from defects import io
from defects.poc import common, s0_stabilize

VALID = {"y0": 4, "y1": 160, "x0": 0, "x1": 150}
ROI = {"y0": 16, "y1": 144, "x0": 16, "x1": 144, "t0": 5, "t1": 37}


@pytest.fixture
def cfg(tmp_path):
    """A tiny stand-in for the stage-0 outputs: 40 nearly identical 160x160 frames, frame 12 flagged as interpolated."""
    rng = np.random.default_rng(0)
    base = ndi.gaussian_filter(rng.normal(size=(160, 160)), 2.0).astype(np.float32)
    base *= 30 / base.std()
    stack = (base + rng.normal(scale=0.1, size=(40, 160, 160))).astype(np.float32)
    sdir = tmp_path / "interim" / "stabilized"
    sdir.mkdir(parents=True)
    tifffile.imwrite(sdir / "v.tif", stack)
    (sdir / "v.tif.json").write_text(json.dumps({"stabilization": {"valid_region": VALID}}))
    pd.DataFrame({"frame": np.arange(40), "was_outlier": np.isin(np.arange(40), [2, 12])}).to_csv(sdir / "v_shifts.csv", index=False)
    (tmp_path / "raw" / "v").mkdir(parents=True)
    (tmp_path / "raw" / "v" / "meta.yaml").write_text(yaml.safe_dump({"nm_per_px": None, "s_per_frame": None}))
    return {"clip_id": "v", "paths": {"data_root": str(tmp_path)}, "units": {"nm_per_px": 1.0, "s_per_frame": 1.0},
            "roi": dict(ROI), "memory": {"min_available_gib": 0.0}, "s0": {"residual_blocks": [2, 2]}}


def test_check_roi_accepts_and_rejects():
    s0_stabilize.check_roi(ROI, (40, 160, 160), VALID)
    with pytest.raises(ValueError, match="reflect-padded"):
        s0_stabilize.check_roi(ROI | {"y0": 0}, (40, 160, 160), VALID)
    with pytest.raises(ValueError, match="reflect-padded"):
        s0_stabilize.check_roi(ROI | {"x1": 155}, (40, 160, 160), VALID)
    with pytest.raises(ValueError, match="frames"):
        s0_stabilize.check_roi(ROI | {"t1": 41}, (40, 160, 160), VALID)
    with pytest.raises(ValueError, match="not inside"):
        s0_stabilize.check_roi(ROI | {"y1": 161}, (40, 160, 160), VALID)


def test_s0_writes_exact_crop_and_drift_report(cfg):
    summary = s0_stabilize.run(cfg, workers=1)
    out = common.stage_dir(cfg, "S0")
    z = io.open_stack(out / "stack.zarr")
    src = io.open_stack(io.data_dir(cfg, "interim", "stabilized", "v.tif"))
    assert z.shape == (32, 128, 128) and z.dtype == np.float32
    assert np.array_equal(z[:], src[5:37, 16:144, 16:144])
    assert not (out / "stack.zarr.partial").exists()

    drift = pd.read_csv(out / "drift.csv")
    assert list(drift["frame"]) == list(range(5, 37))                    # source frame index
    assert np.isnan(drift.loc[0, "consec_px"]) and np.isnan(drift.loc[0, "to_first_px"])
    assert drift["consec_px"].iloc[1:].max() < 0.2                       # frames are the same image plus noise
    assert summary["noise_floor_px"] == pytest.approx(summary["residual"]["consecutive"]["rms_px"])
    assert summary["noise_floor_px"] < 0.2

    side = json.loads((out / "stack.zarr.json").read_text())
    assert side["config"]["roi"] == ROI
    assert side["s0"]["frame_offset"] == 5 and side["s0"]["yx_offset"] == [16, 16]
    assert side["s0"]["stage0_interpolated_frames_in_range"] == [12]     # frame 2 is outside [5, 37)
    assert side["s0"]["units"] == {"nm_per_px": 1.0, "s_per_frame": 1.0, "placeholder": True}
    assert (out / "drift.csv.json").exists()


def test_s0_rerun_replaces_output(cfg):
    s0_stabilize.run(cfg, workers=1)
    cfg["roi"] = ROI | {"t1": 33}
    s0_stabilize.run(cfg, workers=1)
    assert io.open_stack(common.stage_dir(cfg, "S0") / "stack.zarr").shape == (28, 128, 128)


def test_s0_rejects_roi_in_padded_region_before_writing(cfg):
    cfg["roi"] = ROI | {"y0": 0}
    with pytest.raises(ValueError, match="reflect-padded"):
        s0_stabilize.run(cfg, workers=1)
    assert not common.stage_dir(cfg, "S0").exists()


def test_s0_missing_stage0_output_says_what_to_run(cfg):
    io.data_dir(cfg, "interim", "stabilized", "v.tif").unlink()
    with pytest.raises(FileNotFoundError, match="run_stabilize.py"):
        s0_stabilize.run(cfg, workers=1)


def test_units_placeholder_until_meta_has_values(cfg, tmp_path):
    assert common.resolve_units(cfg) == {"nm_per_px": 1.0, "s_per_frame": 1.0, "placeholder": True}
    (tmp_path / "raw" / "v" / "meta.yaml").write_text(yaml.safe_dump({"nm_per_px": 0.5, "s_per_frame": None}))
    assert common.resolve_units(cfg) == {"nm_per_px": 0.5, "s_per_frame": 1.0, "placeholder": True}
    (tmp_path / "raw" / "v" / "meta.yaml").write_text(yaml.safe_dump({"nm_per_px": 0.5, "s_per_frame": 0.04}))
    assert common.resolve_units(cfg) == {"nm_per_px": 0.5, "s_per_frame": 0.04, "placeholder": False}
