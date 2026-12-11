"""Fixtures shared by the app tests: a small synthetic stabilized stack inside a project folder, and an offscreen Qt application."""

import json

import numpy as np
import pytest
import tifffile

from defects import io
from defects.poc import common

N, H, W = 10, 160, 160
SPOTS = [(40, 50), (70, 100), (100, 40), (120, 120), (60, 70)]            # (y, x) of dark Gaussian spots
VALID = {"y0": 8, "y1": H, "x0": 0, "x1": W - 8, "yx_slice": [8, H, 0, W - 8]}


def make_stack(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    texture = np.random.default_rng(99).normal(size=(H, W))
    from scipy import ndimage as ndi
    texture = ndi.gaussian_filter(texture, 12)
    texture *= 6.0 / texture.std()
    frames = []
    for t in range(N):
        f = 135.0 + texture + rng.normal(scale=2.0, size=(H, W))
        for i, (y, x) in enumerate(SPOTS):
            f -= (70.0 + 4 * np.sin(t + i)) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 2.0**2))
        frames.append(f.astype(np.float32))
    return np.stack(frames)


@pytest.fixture
def synth(tmp_path):
    """(cfg, stack): a POC config whose data root is `tmp_path`, with a stabilized stack and its sidecar written where stage S0 looks."""
    cfg = common.load_config()
    cfg["clip_id"] = "synth"
    cfg["paths"] = {"data_root": str(tmp_path)}
    cfg["roi"] = {"y0": 16, "y1": 144, "x0": 16, "x1": 144, "t0": 1, "t1": 8}
    cfg["ignore"] = {"gb_width_px": 10, "mean_frames": 4}
    stack = make_stack()
    tif = io.data_dir(cfg, "interim", "stabilized", "synth.tif")
    tif.parent.mkdir(parents=True)
    tifffile.imwrite(tif, stack)
    (tif.parent / "synth.tif.json").write_text(json.dumps({"stabilization": {"valid_region": VALID}}))
    return cfg, stack


@pytest.fixture(scope="session")
def qapp():
    pytest.importorskip("qtpy")
    from defects.app import qtenv

    qtenv.prepare(offscreen=True)
    from qtpy import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def write_stage_outputs(cfg, stages=None):
    """Fake output + sidecar for each POC stage, recording the settings of `cfg`, so that the stage chips read 'current'."""
    from defects.app import params, status

    for stage in stages or params.STAGES[1:]:
        out = status.output_path(cfg, stage)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.mkdir() if out.suffix == ".zarr" else out.write_text("x")
        io.write_sidecar(out, status.record_for(stage, cfg))
