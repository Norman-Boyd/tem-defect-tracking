"""What the app launches, and the files it writes to launch it. No Qt in here.

Stage runs are `python -m defects.poc.pipeline` and stabilization is `scripts/run_stabilize.py`, each in its own process: the window stays
responsive, a crash or a memory guard stop cannot take the app down, and the stages' forked worker pools never fork a process that has
Qt threads. Each run gets the app's working copy of the config as a file (`app_run_config.yaml` next to the stage folders), which the
stages record in their sidecars as they always do.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import yaml

from .. import io
from ..poc import common
from . import appcfg

STABILIZE_SCRIPT = io.REPO_ROOT / "scripts" / "run_stabilize.py"


def run_dir(cfg: dict) -> Path:
    return common.stage_dir(cfg, "S0").parent


def write_run_config(cfg: dict) -> Path:
    """The working copy as the config file the stages read. Written in full (the stages ignore keys they do not use)."""
    path = run_dir(cfg) / "app_run_config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# written by the defect app for a run; same format as configs/poc.yaml\n" + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None))
    return path


def pipeline_command(config_path: Path, start: str, stop: str, workers: int | None = None) -> list[str]:
    cmd = [sys.executable, "-u", "-m", "defects.poc.pipeline", "--config", str(config_path), "--from", start, "--to", stop]
    return cmd + (["--workers", str(workers)] if workers else [])


def stabilize_config(cfg: dict) -> dict:
    """A configs/default.yaml-format config for scripts/run_stabilize.py, from the app's source, stabilization and path settings."""
    g = lambda k: appcfg.get(cfg, k)
    video = Path(g("source.video")).expanduser()
    base = io.load_config()
    out = copy.deepcopy(base)
    end = g("source.frame_end")
    out["dev_clip"] |= {"id": cfg["clip_id"], "source_path": str(video), "format": video.suffix.lower(), "already_stabilized": False,
                        "frames": "all" if (g("source.frame_start") == 0 and end is None) else [g("source.frame_start"), end if end is not None else _n_frames(video)],
                        "crop": "full"}
    out["paths"] = {"data_root": str(io.data_dir(cfg))}
    out["memory"] = {"min_available_gib": g("memory.min_available_gib")}
    out["stabilize"] = {"method": "rigid", **{k: g(f"stabilize.{k}") for k in ("reference", "reference_mode", "smooth", "smooth_window",
                                                                          "upsample_factor", "residual_blocks", "cross_check")}}
    return out


def _n_frames(video: Path) -> int:
    return int(io.probe_video(video)["n_frames"])


def write_stabilize_config(cfg: dict) -> Path:
    path = run_dir(cfg) / "app_stabilize_config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# written by the defect app for stabilization; same format as configs/default.yaml\n"
                    + yaml.safe_dump(stabilize_config(cfg), sort_keys=False, default_flow_style=None))
    return path


def stabilize_command(config_path: Path) -> list[str]:
    return [sys.executable, "-u", str(STABILIZE_SCRIPT), "--config", str(config_path)]


def new_project_config(template: dict, clip_id: str, video: str | Path, data_root: str | Path) -> dict:
    """A config for a new video: the template's settings, this clip's id and video, and outputs under `data_root`. The box starts as the
    middle half of the frame (before stabilization the usable part of the frame is not known) and the frames as the first ones."""
    cfg = copy.deepcopy(template)
    info = io.probe_video(video)
    h, w, n = int(info["height"]), int(info["width"]), int(info["n_frames"])
    cfg["clip_id"] = clip_id
    cfg["paths"] = {"data_root": str(Path(data_root).expanduser().resolve())}
    appcfg.put(cfg, "source.video", str(Path(video).expanduser().resolve()))
    cfg["roi"] = {"y0": h // 4, "y1": h // 4 + h // 2, "x0": w // 4, "x1": w // 4 + w // 2, "t0": min(8, n - 1), "t1": min(200, n)}
    return cfg
