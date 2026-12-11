"""The "Tracks" tab: the result of S2 and S3 as a video you can scrub, pause, zoom and click. Qt only.

Outlines coloured by track (or by detection pass), a tail behind each, a ring at each merge (green) and split (red). Click
an outline to follow it: its whole path is drawn and its numbers shown. Reads the stage files, so it shows the last run; the tab says
when the settings now differ from the ones that run used.
"""

from __future__ import annotations

from qtpy import QtGui, QtWidgets
from qtpy.QtCore import QPointF, Qt, QTimer

from ..poc import overlay
from .canvas import ImageCanvas
from .session import Session
from .tracks_data import COLOUR_MODES, TrackData


class TracksTab(QtWidgets.QWidget):
    def __init__(self, session: Session):
        super().__init__()
        self.s = session
        self.data: TrackData | None = None
        self.selected: int | None = None
        self.canvas = ImageCanvas()
        self.canvas.extras = self._paint_extras
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self._tick)

        self.play = QtWidgets.QPushButton("▶ Play")
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.label = QtWidgets.QLabel()
        self.colour = QtWidgets.QComboBox()
        for m, name in zip(COLOUR_MODES, ("colour by track", "colour by pass")):
            self.colour.addItem(name, m)
        self.tail = QtWidgets.QSpinBox()
        self.tail.setRange(0, 60)
        self.tail.setValue(10)
        self.tail.setPrefix("tail ")
        self.tail.setSuffix(" frames")
        self.events = QtWidgets.QCheckBox("merge / split rings")
        self.events.setChecked(True)
        self.fps = QtWidgets.QSpinBox()
        self.fps.setRange(1, 30)
        self.fps.setValue(10)
        self.fps.setSuffix(" fps")
        reload_btn = QtWidgets.QPushButton("Reload results")
        fit = QtWidgets.QPushButton("Fit")
        top = QtWidgets.QHBoxLayout()
        for w in (self.play, self.slider):
            top.addWidget(w, 0 if w is self.play else 1)
        top.addWidget(self.label)
        opts = QtWidgets.QHBoxLayout()
        for w in (self.colour, self.tail, self.events, self.fps):
            opts.addWidget(w)
        opts.addStretch(1)
        opts.addWidget(reload_btn)
        opts.addWidget(fit)
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.info = QtWidgets.QLabel("Click an outline to follow its track.")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.TextFormat.RichText)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(opts)
        lay.addWidget(self.message)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.info)

        self.play.clicked.connect(self._toggle_play)
        self.slider.valueChanged.connect(self._show)
        self.colour.currentIndexChanged.connect(self._show)
        self.tail.valueChanged.connect(self.canvas.update)
        self.events.toggled.connect(self.canvas.update)
        self.fps.valueChanged.connect(lambda v: self.timer.setInterval(int(1000 / v)))
        reload_btn.clicked.connect(self.reload)
        fit.clicked.connect(self.canvas.fit)
        self.canvas.clicked.connect(self._on_click)

    def showEvent(self, e):
        super().showEvent(e)
        if self.data is None:
            self.reload()

    def hideEvent(self, e):
        self.timer.stop()
        self.play.setText("▶ Play")
        super().hideEvent(e)

    def reload(self) -> None:
        self.selected = None
        try:
            self.data = TrackData(self.s.c)
        except FileNotFoundError as e:
            self.data = None
            self.message.setText(f"{e}")
            self.canvas.clear()
            return
        stale = [st for st in ("S2", "S3") if self.s.states()[st].state != "current"]
        self.message.setText("The settings now differ from those these results were made with (" + ", ".join(stale) + " out of date); run to refresh."
                             if stale else "")
        self.message.setStyleSheet("color: #c25a00;")
        self.slider.blockSignals(True)
        self.slider.setRange(0, self.data.n_frames - 1)
        self.slider.blockSignals(False)
        self._show()
        self.canvas.fit()

    def _show(self, *_) -> None:
        if self.data is None:
            return
        t = self.slider.value()
        self.label.setText(f"frame {t} / {self.data.n_frames - 1}  (source {self.data.t0 + t})")
        self.canvas.set_image(self.data.frame_rgb(t))
        self.canvas.set_overlays([(self.data.outlines(t, self.colour.currentData()), 1.0)])

    def _toggle_play(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("▶ Play")
        elif self.data is not None:
            self.timer.start()
            self.play.setText("❚❚ Pause")

    def _tick(self) -> None:
        self.slider.setValue((self.slider.value() + 1) % self.slider.maximum() if self.slider.maximum() else 0)

    def _on_click(self, x: float, y: float, _btn: int) -> None:
        if self.data is None:
            return
        self.selected = self.data.track_at(self.slider.value(), x, y)
        self.info.setText(self.data.describe(self.selected) if self.selected else "No track there.")
        self.canvas.update()

    def _paint_extras(self, p: QtGui.QPainter) -> None:
        if self.data is None:
            return
        t = self.slider.value()
        if self.tail.value():
            for rgb, pts in self.data.tails(t, self.tail.value()):
                pen = QtGui.QPen(QtGui.QColor(*rgb), 1)
                pen.setCosmetic(True)
                p.setPen(pen)
                p.drawPolyline([QPointF(x + 0.5, y + 0.5) for x, y in pts])
        if self.events.isChecked():
            for x, y, ty in self.data.rings(t):
                pen = QtGui.QPen(QtGui.QColor(*(overlay.MERGE_RGB if ty == "merge" else overlay.SPLIT_RGB)), 2)
                pen.setCosmetic(True)
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(x + 0.5, y + 0.5), 7, 7)
        if self.selected is not None and self.selected in self.data.per_track:
            pts = self.data.per_track[self.selected]
            pen = QtGui.QPen(QtGui.QColor(255, 255, 255), 2)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.drawPolyline([QPointF(x + 0.5, y + 0.5) for x, y in pts[:, [2, 1]]])
            here = pts[pts[:, 0] == t]
            if len(here):
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(here[0, 2] + 0.5, here[0, 1] + 0.5), 9, 9)
