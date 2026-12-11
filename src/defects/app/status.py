"""Which stages have output, and whether it was made with the settings that are set now.

No state file of the app's own: every stage already records the settings it ran with in the sidecar next to its output (`<output>.json`,
key "config"), so the comparison also works for runs made from the command line. A stage is

  missing   its output does not exist
  stale     the settings it recorded differ from the current ones, or an earlier stage is missing / stale, or an earlier stage's output is
            newer than this one (so this one was made from older input)
  current   none of the above

and `why` says which setting differs. What a stage records is fixed by the stage code, so `record_for` builds the same dictionary from a
config; S2 is compared through its *effective* chain settings (defects.poc.s2_outlines.build_config), so a config that spells a default
out and one that leaves it out count as equal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .. import io
from ..poc import common, s2_outlines
from .params import STAGES


@dataclass(frozen=True)
class StageState:
    stage: str
    state: str                      # missing | stale | current
    why: str = ""


def output_path(cfg: dict, stage: str) -> Path:
    """The file whose existence and sidecar stand for the stage."""
    vid = cfg["clip_id"]
    if stage == "ST":
        return io.data_dir(cfg, "interim", "stabilized", f"{vid}.tif")
    name = {"S0": "stack.zarr", "S1": "ignore_mask.zarr", "S2": "labels.zarr", "S3": "nodes.parquet", "S4": "tracks.parquet"}[stage]
    return common.stage_dir(cfg, stage) / name


def record_for(stage: str, cfg: dict) -> dict:
    """What the stage writes under "config" in its sidecar, built from `cfg`."""
    if stage == "S0":
        return {"roi": cfg["roi"], "s0": cfg["s0"]}
    if stage == "S1":
        return {"ignore": cfg["ignore"], "roi": cfg["roi"]}
    if stage == "S2":
        d = cfg["detect"]
        return {"effective": {s: s2_outlines.build_config(cfg, scale=s) for s in ("large", "small")},
                "poc_detect": {"bright_min_gl": d["bright_min_gl"], "reliable_min_gl": d["reliable_min_gl"]}}
    if stage == "S3":
        return {"track": cfg["track"], "features.min_len": cfg["features"]["min_len"]}
    if stage == "S4":
        return {"features.min_len": cfg["features"]["min_len"]}
    raise KeyError(stage)


def _norm(x):
    return json.loads(json.dumps(x, default=io._jsonable))


def _diff(a, b, path="") -> list[str]:
    """Dotted paths at which two normalized records differ (only keys that both have are compared for dicts; a key the recorded one
    lacks is a setting that did not exist when the stage ran)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k in a and k in b:
                out += _diff(a[k], b[k], f"{path}.{k}" if path else k)
            elif k in b:
                out.append(f"{path}.{k}" if path else k)
        return out
    return [path] if a != b else []


def changed_settings(stage: str, cfg: dict) -> list[str] | None:
    """Settings that differ between the stage's recorded config and `cfg`; None if it has no readable record."""
    side = Path(str(output_path(cfg, stage)) + ".json")
    if not side.exists():
        return None
    try:
        recorded = json.loads(side.read_text())["config"]
    except (ValueError, KeyError):
        return None
    current = _norm(record_for(stage, cfg))
    return [d for k in current for d in _diff(recorded.get(k), current[k], k)] if stage != "S2" else \
        _diff(recorded.get("effective", {}), current["effective"], "effective") + _diff(recorded.get("poc_detect", {}), current["poc_detect"], "poc_detect")


def _stamp(path: Path) -> float:
    """When the stage finished: its sidecar is written last (a zarr directory's own mtime does not change when a file in it is
    overwritten)."""
    side = Path(str(path) + ".json")
    return (side if side.exists() else path).stat().st_mtime


def stage_states(cfg: dict) -> dict[str, StageState]:
    """State of ST and S0-S4 for `cfg`, in order; see the module docstring. ST is only compared by time: a newer stabilized stack makes S0
    stale, but a changed stabilization setting does not (it only matters when ST is run again)."""
    out: dict[str, StageState] = {}
    newest, newest_name = 0.0, ""            # latest finish time among the earlier stages
    not_current = ""                         # first earlier POC stage that is missing or stale
    for stage in STAGES:
        path = output_path(cfg, stage)
        if not path.exists():
            out[stage] = StageState(stage, "missing", "no output yet")
            not_current = not_current or (stage if stage != "ST" else "")
            continue
        t, why = _stamp(path), ""
        if stage != "ST":
            diff = changed_settings(stage, cfg)
            line = common.stage_dir(cfg, "S1") / "gb_line.geojson"
            if diff is None:
                why = "no record of the settings it ran with"
            elif diff:
                why = "settings changed: " + ", ".join(diff[:4]) + (" ..." if len(diff) > 4 else "")
            elif stage == "S1" and line.exists() and line.stat().st_mtime > t:
                why = "the boundary was redrawn after it ran"
            elif t < newest:
                why = f"made before the latest {newest_name} output"
            elif not_current:
                why = f"{not_current} is not current"
        if why:
            out[stage] = StageState(stage, "stale", why)
            not_current = not_current or stage
        else:
            out[stage] = StageState(stage, "current")
        if t > newest:
            newest, newest_name = t, stage
    return out


def first_to_run(states: dict[str, StageState], from_stage: str = "S0") -> str | None:
    """The earliest stage at or after `from_stage` (ST excluded) that is not current, or None if all are."""
    for s in STAGES[STAGES.index(from_stage):]:
        if s != "ST" and states[s].state != "current":
            return s
    return None
