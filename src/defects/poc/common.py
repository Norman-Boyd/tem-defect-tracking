"""Config, paths and units shared by the POC stages."""

from __future__ import annotations

from pathlib import Path

from .. import io

STAGE_DIRS = {"S0": "S0_stabilize", "S1": "S1_ignore", "S2": "S2_outlines", "S3": "S3_tracks", "S4": "S4_track_table"}


def load_config(path: str | Path | None = None) -> dict:
    return io.load_config(path or io.REPO_ROOT / "configs" / "poc.yaml")


def stage_dir(cfg: dict, stage: str) -> Path:
    """`<data_root>/poc/<clip_id>/S<n>_<name>/` (not created)."""
    return io.data_dir(cfg, "poc", cfg["clip_id"], STAGE_DIRS[stage])


def roi_slices(cfg: dict) -> tuple[slice, slice, slice]:
    """(t, y, x) slices of the ROI in source coordinates."""
    r = cfg["roi"]
    return slice(r["t0"], r["t1"]), slice(r["y0"], r["y1"]), slice(r["x0"], r["x1"])


def resolve_units(cfg: dict) -> dict:
    """nm_per_px and s_per_frame from the clip's meta.yaml; any that is null there comes from the `units`
    placeholders in the POC config and sets `placeholder: True`. data/raw is never written."""
    try:
        meta = io.load_meta(cfg["clip_id"], cfg)
    except FileNotFoundError:
        meta = {}
    out, placeholder = {}, False
    for k in ("nm_per_px", "s_per_frame"):
        if meta.get(k) is None:
            out[k], placeholder = cfg["units"][k], True
        else:
            out[k] = meta[k]
    return out | {"placeholder": placeholder}
