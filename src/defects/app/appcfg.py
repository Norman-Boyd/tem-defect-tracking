"""The app's working copy of a POC config: dotted-path access with the registry's defaults, what was changed, and saving.

The config file the app was opened from is never rewritten unless the user saves over it: configs/poc.yaml carries long comments
that a YAML dump would lose, so `save` writes a new file (with a header saying where it came from).
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from ..poc import common
from . import params

_MISSING = object()


def _dig(cfg: dict, key: str):
    node = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


def get(cfg: dict, key: str):
    """The value of `key` in `cfg`, or the registry default when the config does not have it (an older file)."""
    v = _dig(cfg, key)
    if v is _MISSING:
        if key not in params.BY_KEY:
            raise KeyError(key)
        return copy.deepcopy(params.BY_KEY[key].default)
    return v


def put(cfg: dict, key: str, value) -> None:
    node = cfg
    *parents, last = key.split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[last] = value


class AppConfig:
    """A config being edited. `baseline` is the config as loaded (or last saved), which "reset" and the modified marks refer to."""

    def __init__(self, cfg: dict, path: Path | None = None):
        self.cfg = copy.deepcopy(cfg)
        self.baseline = copy.deepcopy(cfg)
        self.path = path

    @classmethod
    def load(cls, path: str | Path | None = None) -> "AppConfig":
        path = Path(path) if path else None
        return cls(common.load_config(path), path)

    def get(self, key: str):
        return get(self.cfg, key)

    def set(self, key: str, value) -> bool:
        """Set `key`; True if the value changed."""
        if get(self.cfg, key) == value:
            return False
        put(self.cfg, key, copy.deepcopy(value))
        return True

    def baseline_value(self, key: str):
        return get(self.baseline, key)

    def is_modified(self, key: str) -> bool:
        return self.get(key) != self.baseline_value(key)

    def reset(self, key: str) -> bool:
        return self.set(key, self.baseline_value(key))

    def modified_keys(self) -> list[str]:
        return [p.key for p in params.PARAMS if self.is_modified(p.key)]

    @property
    def dirty(self) -> bool:
        return bool(self.modified_keys())

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        origin = f"{self.path}" if self.path else "the defect app"
        header = (f"# POC config written by the defect app (started from {origin}).\n"
                  f"# Same format as configs/poc.yaml, so `python scripts/run_poc.py --config {path.name}` runs it. "
                  f"Comments of the original file are not carried over.\n")
        path.write_text(header + yaml.safe_dump(self.cfg, sort_keys=False, default_flow_style=None))
        self.path, self.baseline = path, copy.deepcopy(self.cfg)
        return path

    def problems(self) -> list[tuple[str, str]]:
        return params.problems(self.cfg)

    def changes(self) -> list[tuple[str, object, object]]:
        return [(k, self.baseline_value(k), self.get(k)) for k in self.modified_keys()]
