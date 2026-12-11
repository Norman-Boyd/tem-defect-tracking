import copy
import json

import pytest
import yaml

from defects import io
from defects.app import appcfg, params, runs, status
from defects.poc import common, s2_outlines


def test_registry_has_unique_valid_entries():
    keys = [p.key for p in params.PARAMS]
    assert len(keys) == len(set(keys))
    for p in params.PARAMS:
        assert p.help and p.label and p.group in params.GROUPS and p.stage in params.STAGES
        assert p.kind in {"float", "int", "bool", "choice", "optional", "floats", "intpair", "path"}
        if p.kind == "choice":
            assert p.default in p.choices
        if p.kind in {"float", "int"}:
            assert p.lo <= p.default <= p.hi, p.key


def test_every_key_of_the_shipped_config_is_in_the_registry():
    """A parameter added to configs/poc.yaml must be added to the app, or this fails."""
    assert params.uncovered(common.load_config()) == []


def test_registry_defaults_are_what_the_stage_code_uses_when_the_key_is_absent():
    cfg = common.load_config()
    for k in ("denoise_sigma_px", "background", "poly_order", "local_stride_px", "local_sigma_floor_frac", "seed_depth_frac", "num_sigma",
              "log_overlap", "min_distance_px", "merge_radius_px", "snap_radius_px", "max_len_px"):
        cfg["detect"].pop(k, None)
    implicit = {s: s2_outlines.build_config(cfg, scale=s) for s in ("large", "small")}
    explicit_cfg = copy.deepcopy(cfg)
    for p in params.PARAMS:
        if p.key.startswith("detect.") and appcfg._dig(cfg, p.key) is appcfg._MISSING:
            appcfg.put(explicit_cfg, p.key, p.default)
    assert {s: s2_outlines.build_config(explicit_cfg, scale=s) for s in ("large", "small")} == implicit


def test_stabilize_defaults_match_default_yaml():
    base = io.load_config()["stabilize"]
    for k, v in base.items():
        if k != "method":
            assert params.BY_KEY[f"stabilize.{k}"].default == v


def test_problems_flags_unworkable_settings():
    cfg = common.load_config()
    assert params.problems(cfg) == []
    bad = copy.deepcopy(cfg)
    bad["roi"]["y1"] = bad["roi"]["y0"]
    bad["detect"]["min_sigma"], bad["detect"]["max_sigma"] = 5, 2
    bad["stabilize"] = {"smooth": True, "smooth_window": 30}
    msgs = " | ".join(m for lvl, m in params.problems(bad) if lvl == "error")
    for word in ("box is empty", "smallest spot scale", "odd number"):
        assert word in msgs
    warn = copy.deepcopy(cfg)
    warn["detect"]["small"]["bg_sigma_px"] = 40
    assert [lvl for lvl, _ in params.problems(warn)] == ["warning"]


def test_appcfg_get_set_reset_modified_and_save_roundtrip(tmp_path):
    c = appcfg.AppConfig.load()
    assert c.get("detect.denoise_sigma_px") == 1.0                       # absent from the file: the registry default
    assert c.set("detect.threshold_snr", 2.5) and not c.set("detect.threshold_snr", 2.5)
    assert c.set("s0.residual_blocks", [3, 3])
    assert set(c.modified_keys()) == {"detect.threshold_snr", "s0.residual_blocks"} and c.dirty
    assert {k: (a, b) for k, a, b in c.changes()}["detect.threshold_snr"] == (1.5, 2.5)
    out = c.save(tmp_path / "mine.yaml")
    assert not c.dirty                                                   # saving makes the saved values the baseline
    assert yaml.safe_load(out.read_text()) == c.cfg
    assert c.set("detect.threshold_snr", 2.0) and c.reset("detect.threshold_snr") and c.get("detect.threshold_snr") == 2.5
    assert not appcfg.AppConfig(c.cfg).dirty


def _write_stage(cfg, stage):
    out = status.output_path(cfg, stage)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir() if out.suffix == ".zarr" else out.write_text("x")
    io.write_sidecar(out, status.record_for(stage, cfg) if stage != "ST" else {})


def test_stage_states_follow_the_recorded_settings(synth):
    cfg, _ = synth
    st = status.stage_states(cfg)
    assert st["ST"].state == "current" and st["S0"].state == "missing"
    for stage in params.STAGES[1:]:
        _write_stage(cfg, stage)
    assert {s.state for s in status.stage_states(cfg).values()} == {"current"}

    changed = copy.deepcopy(cfg)
    changed["track"]["max_gap"] += 1
    st = status.stage_states(changed)
    assert [s for s in params.STAGES if st[s].state == "stale"] == ["S3", "S4"]          # S4 follows S3
    assert "track.max_gap" in st["S3"].why and st["S4"].why == "S3 is not current"
    assert status.first_to_run(st) == "S3" and status.first_to_run(status.stage_states(cfg)) is None

    earlier = copy.deepcopy(cfg)                                          # a change upstream makes everything after it stale
    earlier["ignore"]["gb_width_px"] += 2
    st = status.stage_states(earlier)
    assert [s for s in params.STAGES if st[s].state == "stale"] == ["S1", "S2", "S3", "S4"]
    assert st["S2"].why == "S1 is not current" and status.first_to_run(st) == "S1"

    spelled = copy.deepcopy(cfg)                                          # spelling a default out is not a change
    spelled["detect"]["num_sigma"] = 10
    assert status.stage_states(spelled)["S2"].state == "current"
    changed = copy.deepcopy(cfg)
    changed["detect"]["small"]["bg_sigma_px"] = 9.0
    assert status.stage_states(changed)["S2"].state == "stale"

    gone = copy.deepcopy(cfg)
    status.output_path(gone, "S2").rmdir()
    st = status.stage_states(gone)
    assert st["S2"].state == "missing" and st["S3"].state == "stale" and st["S4"].state == "stale"


def test_run_files_and_commands(synth, tmp_path):
    cfg, _ = synth
    path = runs.write_run_config(cfg)
    assert yaml.safe_load(path.read_text()) == cfg
    cmd = runs.pipeline_command(path, "S2", "S3")
    assert cmd[1:4] == ["-u", "-m", "defects.poc.pipeline"] and cmd[-4:] == ["--from", "S2", "--to", "S3"]

    cfg["source"] = {"video": str(tmp_path / "x.avi"), "frame_start": 0, "frame_end": 40}
    sc = runs.stabilize_config(cfg)
    assert sc["dev_clip"]["frames"] == [0, 40] and sc["dev_clip"]["format"] == ".avi" and sc["dev_clip"]["id"] == "synth"
    assert sc["paths"]["data_root"] == str(io.data_dir(cfg)) and sc["stabilize"]["smooth_window"] == 31
    cfg["source"]["frame_end"] = None
    assert runs.stabilize_config(cfg)["dev_clip"]["frames"] == "all"
    assert json.loads(json.dumps(sc))["stabilize"]["method"] == "rigid"


def test_a_changed_min_len_makes_s3_and_s4_stale(synth):
    cfg, _ = synth
    for stage in params.STAGES[1:]:
        _write_stage(cfg, stage)
    changed = copy.deepcopy(cfg)
    changed["features"]["min_len"] += 1
    st = status.stage_states(changed)
    assert [s for s in params.STAGES if st[s].state == "stale"] == ["S3", "S4"]
    assert "features.min_len" in st["S3"].why and "features.min_len" in st["S4"].why
    assert status.output_path(cfg, "S4").name == "tracks.parquet" and status.output_path(cfg, "S4").parent.name == "S4_track_table"
