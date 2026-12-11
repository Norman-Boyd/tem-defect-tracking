"""State shared by the app's tabs: the working config, the preview engine, the boundary being drawn, and the stage states. Qt (signals) only.

The boundary lives here as polylines in ROI pixels (row, col). It is written to the project's gb_line.geojson only on `save_boundary`
(the Save button, and before a run): that file belongs to the project and can be tracked by git, so merely trying a different box must not
rewrite it. When the box moves, the unsaved polylines are moved with it so they keep pointing at the same place in the frame.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from qtpy.QtCore import QObject, Signal

from ..poc import common, s1_ignore
from . import status
from .appcfg import AppConfig
from .preview import Preview, check_roi

ROI_KEYS = ("roi.y0", "roi.y1", "roi.x0", "roi.x1", "roi.t0", "roi.t1")


class Session(QObject):
    cfgChanged = Signal(str)          # a config value changed (key); "" = the whole config was replaced
    boundaryChanged = Signal()
    statesChanged = Signal()
    sourceChanged = Signal()          # the preview engine was (re)opened or closed

    def __init__(self, cfg: AppConfig):
        super().__init__()
        self.cfg = cfg
        self.preview: Preview | None = None
        self.source_message = ""
        self.paths: list[np.ndarray] = []
        self.boundary_note = ""
        self.boundary_saved = True
        self.open_source()
        self.load_boundary()

    # ------------------------------------------------------------------ config
    def set(self, key: str, value) -> None:
        old_roi = copy.deepcopy(self.cfg.cfg["roi"])
        if self.cfg.set(key, value):
            if key in ROI_KEYS:
                self._move_boundary(old_roi)
            self.cfgChanged.emit(key)

    def set_box(self, y0: int, y1: int, x0: int, x1: int) -> None:
        old_roi = copy.deepcopy(self.cfg.cfg["roi"])
        changed = [self.cfg.set(k, v) for k, v in zip(ROI_KEYS[:4], (y0, y1, x0, x1))]
        if any(changed):
            self._move_boundary(old_roi)
            for k, c in zip(ROI_KEYS[:4], changed):
                if c:
                    self.cfgChanged.emit(k)

    def replace(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.open_source()
        self.load_boundary()
        self.cfgChanged.emit("")

    @property
    def c(self) -> dict:
        return self.cfg.cfg

    # ------------------------------------------------------------------ source stack
    def source_path(self) -> Path:
        return status.output_path(self.c, "ST")

    def open_source(self) -> bool:
        """Open the stabilized stack for the preview. False (with `source_message`) if it is not there."""
        p = self.source_path()
        self.preview = None
        if not p.exists():
            self.source_message = (f"No stabilized stack at {p}.\nRun “Stabilize” (needs the raw video, set under Stabilization) or point the "
                                   f"project at one that exists.")
        else:
            try:
                self.preview = Preview(p)
                self.source_message = ""
            except Exception as e:  # noqa: BLE001 - shown to the user
                self.source_message = f"Could not open {p}: {e}"
        self.sourceChanged.emit()
        return self.preview is not None

    def roi_error(self) -> str:
        """Why the current box cannot be read from the stack, or ''."""
        if self.preview is None:
            return self.source_message
        try:
            check_roi(self.c["roi"], self.preview.shape, self.preview.valid)
        except ValueError as e:
            return str(e)
        return ""

    def limits(self) -> dict[str, tuple[int, int]]:
        """Bounds for the box and frame parameters from the opened stack."""
        if self.preview is None:
            return {}
        n, h, w = self.preview.shape
        v = self.preview.valid or {"y0": 0, "y1": h, "x0": 0, "x1": w}
        return {"roi.y0": (v["y0"], v["y1"] - 1), "roi.y1": (v["y0"] + 1, v["y1"]), "roi.x0": (v["x0"], v["x1"] - 1), "roi.x1": (v["x0"] + 1, v["x1"]),
                "roi.t0": (0, n - 1), "roi.t1": (1, n)}

    # ------------------------------------------------------------------ boundary
    def load_boundary(self) -> None:
        self.paths, self.boundary_note = s1_ignore.load_for_editing(self.c)
        self.boundary_saved = True
        self.boundaryChanged.emit()

    def set_paths(self, paths: list[np.ndarray]) -> None:
        self.paths = [np.asarray(p, float) for p in paths]
        self.boundary_saved = False
        self.boundaryChanged.emit()

    def _move_boundary(self, old_roi: dict) -> None:
        new = self.c["roi"]
        if self.paths and (old_roi["y0"], old_roi["x0"]) != (new["y0"], new["x0"]):
            self.paths = s1_ignore.shift_to_roi(self.paths, old_roi, new)
            self.boundary_saved = False
            self.boundaryChanged.emit()

    def save_boundary(self) -> Path | None:
        """Write the polylines as the project's gb_line.geojson (with the sidecar that records the box they were drawn on)."""
        if not self.paths:
            return None
        out = s1_ignore.save_drawing(self.c, self.paths)
        self.boundary_saved = True
        self.boundaryChanged.emit()
        self.statesChanged.emit()
        return out

    # ------------------------------------------------------------------ stages
    def states(self) -> dict[str, status.StageState]:
        return status.stage_states(self.c)

    def stage_dir(self, stage: str) -> Path:
        return common.stage_dir(self.c, stage)
