"""The "Region and boundary" tab: choose the analysed box on the whole frame, draw the grain boundaries on the box, see the ignored band
and the dim area they and the settings produce. Qt only.

Left, the whole stabilized frame (mean of the first frames of the range) with the box: drag a new one, or type the numbers in the panel;
the shaded margin is what stabilization had to fill in, which the box must stay out of. Right, the box itself, where the boundaries are
drawn as polylines (click each vertex; Enter, double-click or right-click finishes one; Backspace undoes). Boundaries are saved to the
project's gb_line.geojson with Save (and automatically before a run), not on every click: see `Session`.
"""

from __future__ import annotations

import copy

import numpy as np
from qtpy import QtGui, QtWidgets
from qtpy.QtCore import QPointF, Qt

from . import render
from .asyncutil import Latest
from .canvas import PATH_COLOUR, ImageCanvas
from .session import Session

HELP = ("<b>Draw boundary</b> is on: click each vertex along a grain boundary. <b>Enter</b>, double-click or right-click finishes that path "
        "and the next click starts another. <b>Backspace</b> undoes. Run each line past the image edge where the boundary leaves it: "
        "clicks in the dark border around the image count. "
        "Wheel zooms, middle button pans.")


class RoiTab(QtWidgets.QWidget):
    def __init__(self, session: Session):
        super().__init__()
        self.s = session
        self.full_worker, self.roi_worker = Latest(self), Latest(self)
        self.full_worker.error.connect(self._error)
        self.roi_worker.error.connect(self._error)
        self.full_mean = None
        self._full_key = None

        self.full, self.roi = ImageCanvas(), ImageCanvas()
        self.roi.fit_margin = 28                  # a border to click in, so a boundary can be run past the image edge
        self.full.mode, self.full.box_editable = "box", True
        self.full.extras = self._paint_boundary_on_full
        self.draw_btn = QtWidgets.QPushButton("Draw boundary")
        self.draw_btn.setCheckable(True)
        undo, finish, clear = (QtWidgets.QPushButton(t) for t in ("Undo", "Finish path", "Clear all"))
        self.save_btn = QtWidgets.QPushButton("Save boundary")
        reload_btn = QtWidgets.QPushButton("Reload saved")
        fit = QtWidgets.QPushButton("Fit")
        bar = QtWidgets.QHBoxLayout()
        for w in (self.draw_btn, undo, finish, clear, self.save_btn, reload_btn):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(fit)
        self.count = QtWidgets.QLabel()
        self.help = QtWidgets.QLabel(HELP)
        self.help.setWordWrap(True)
        self.help.setVisible(False)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color: #b00020;")
        self.readout = QtWidgets.QLabel(" ")
        self.readout.setStyleSheet("color: gray;")

        split = QtWidgets.QSplitter()
        for title, cv in (("Whole frame: drag to choose the box (shaded margin: filled in by stabilization)", self.full),
                          ("Box: draw the grain boundaries here (orange band: ignored; blue: dim area)", self.roi)):
            box = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            head = QtWidgets.QLabel(title)
            head.setStyleSheet("font-weight: bold;")
            head.setWordWrap(True)
            lay.addWidget(head)
            lay.addWidget(cv, 1)
            split.addWidget(box)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.count)
        lay.addWidget(self.help)
        lay.addWidget(self.message)
        lay.addWidget(split, 1)
        lay.addWidget(self.note)
        lay.addWidget(self.readout)

        self.draw_btn.toggled.connect(self._toggle_draw)
        undo.clicked.connect(self.roi.undo)
        finish.clicked.connect(self.roi.finish_path)
        clear.clicked.connect(self.roi.clear_paths)
        self.save_btn.clicked.connect(self._save)
        reload_btn.clicked.connect(self.s.load_boundary)
        fit.clicked.connect(lambda: (self.full.fit(), self.roi.fit()))
        self.roi.pathsChanged.connect(lambda: self.s.set_paths(self.roi.paths))
        self.full.boxDragged.connect(self.s.set_box)
        self.roi.hovered.connect(self._hover)
        self.s.cfgChanged.connect(self._on_cfg)
        self.s.boundaryChanged.connect(self._on_boundary)
        self.s.sourceChanged.connect(self.refresh)
        self._on_boundary()

    # ------------------------------------------------------------------ drawing the images
    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()

    def _on_cfg(self, key: str) -> None:
        if key == "" or key.startswith(("roi.", "ignore.", "detect.bg_sigma_px", "detect.bright_min_gl")):
            self.refresh()

    def _error(self, err) -> None:
        self.message.setText(str(err))

    def refresh(self) -> None:
        if not self.isVisible():
            return
        pv = self.s.preview
        err = self.s.roi_error()
        self.message.setText(err)
        if pv is None:
            self.full.clear()
            self.roi.clear()
            return
        roi, n = self.s.c["roi"], self.s.c["ignore"]["mean_frames"]
        v = pv.valid
        self.full.shade_outside = (v["y0"], v["y1"], v["x0"], v["x1"]) if v else None
        self.full.set_box((roi["y0"], roi["y1"], roi["x0"], roi["x1"]))
        key = (roi["t0"], n)
        if key != self._full_key:
            self._full_key = key
            self.full_worker.submit(lambda: pv.mean_first_full(copy.deepcopy(roi), n), self._show_full)
        else:
            self.full.update()
        if err:
            self.roi.clear()
            return
        cfg, paths = copy.deepcopy(self.s.c), [p.copy() for p in self.s.paths]

        def work():
            return pv.mean_first(cfg["roi"], cfg["ignore"]["mean_frames"]), pv.context(cfg, paths)

        self.roi_worker.submit(work, self._show_roi)

    def _show_full(self, mean: np.ndarray) -> None:
        self.full_mean = mean
        v = self.s.preview.valid
        sub = mean if not v else mean[v["y0"]:v["y1"], v["x0"]:v["x1"]]
        lo, hi = np.percentile(sub, [1, 99])
        self.full.set_image(render.gray_rgb(mean, lo, hi))

    def _show_roi(self, res) -> None:
        mean, ctx = res
        lo, hi = np.percentile(mean, [1, 99])
        self.roi.set_image(render.gray_rgb(mean, lo, hi))
        self.roi.set_overlays([(render.mask_rgba(ctx["bg_mean"] < self.s.c["detect"]["bright_min_gl"], render.DIM, 90), 1.0),
                               (render.mask_rgba(ctx["ignore_mask"] > 0, (255, 150, 30), 110), 1.0)])

    def _paint_boundary_on_full(self, p: QtGui.QPainter) -> None:
        roi = self.s.c["roi"]
        pen = QtGui.QPen(PATH_COLOUR, 2)
        pen.setCosmetic(True)
        p.setPen(pen)
        for path in self.s.paths:
            p.drawPolyline([QPointF(c + roi["x0"] + 0.5, r + roi["y0"] + 0.5) for r, c in path])

    # ------------------------------------------------------------------ boundary
    def _toggle_draw(self, on: bool) -> None:
        self.roi.mode = "path" if on else "view"
        self.help.setVisible(on)
        self.roi.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)

    def _on_boundary(self) -> None:
        same = len(self.roi.paths) == len(self.s.paths) and all(a.shape == b.shape and np.allclose(a, b) for a, b in zip(self.roi.paths, self.s.paths))
        if not same:
            self.roi.set_paths(self.s.paths)
        n = len(self.s.paths)
        self.count.setText(f"<b>{n} boundary path{'s' if n != 1 else ''}</b>"
                           + ("" if self.s.boundary_saved else " — <span style='color:#c25a00'>not saved yet</span>"))
        self.note.setText(self.s.boundary_note)
        self.save_btn.setEnabled(n > 0 and not self.s.boundary_saved)
        self.full.update()
        self.refresh()

    def _save(self) -> None:
        out = self.s.save_boundary()
        if out:
            self.note.setText(f"saved {out}")

    def _hover(self, x: float, y: float) -> None:
        self.readout.setText(" " if np.isnan(x) else f"x {int(x)}  y {int(y)}   (box pixels; frame pixel x {int(x) + self.s.c['roi']['x0']}, "
                                                    f"y {int(y) + self.s.c['roi']['y0']})")
