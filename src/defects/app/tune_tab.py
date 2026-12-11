"""The "Tune detection" tab: one frame through the S2 chain with the current settings, redrawn when a setting, the frame or the boundary
changes. Left: the raw frame. Right: any step of the chain. Outlines on both. Qt only.

The computation runs in a thread pool and only the latest request is shown, so dragging a slider stays smooth. The numbers under the
images are what S2 would write for this frame; "mirror" is the same chain on the inverted frame, the project's false-alarm proxy (compact
bright-in-original spots cannot be defects), so a setting that raises mirror outlines as fast as real ones is mostly finding texture.
"""

from __future__ import annotations

import time

import numpy as np
from qtpy import QtWidgets
from qtpy.QtCore import QTimer, Qt

from . import render
from .asyncutil import Latest
from .canvas import ImageCanvas
from .session import Session

VIEWS = [("Blurred background", "blurred"), ("Blurred − raw", "diff"), ("After second blur", "smooth"), ("Score (z)", "z"), ("Above cutoff", "cut")]
DEBOUNCE_MS = 150


class TuneTab(QtWidgets.QWidget):
    def __init__(self, session: Session):
        super().__init__()
        self.s = session
        self.result = None
        self.worker = Latest(self)
        self.worker.error.connect(self._on_error)
        self.timer = QTimer(self, singleShot=True, interval=DEBOUNCE_MS)
        self.timer.timeout.connect(self._start)

        top = QtWidgets.QHBoxLayout()
        self.frame_slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.frame_spin = QtWidgets.QSpinBox()
        self.frame_label = QtWidgets.QLabel()
        top.addWidget(QtWidgets.QLabel("Frame"))
        top.addWidget(self.frame_slider, 1)
        top.addWidget(self.frame_spin)
        top.addWidget(self.frame_label)

        opts = QtWidgets.QHBoxLayout()
        self.view_combo = QtWidgets.QComboBox()
        for name, key in VIEWS:
            self.view_combo.addItem(name, key)
        self.view_combo.setCurrentIndex(1)
        self.pass_combo = QtWidgets.QComboBox()
        self.pass_combo.addItem("big-spot pass", "large")
        self.pass_combo.addItem("small-spot pass", "small")
        self.cb_kept = QtWidgets.QCheckBox("outlines")
        self.cb_kept.setChecked(True)
        self.cb_rej = QtWidgets.QCheckBox("rejected")
        self.cb_mirror = QtWidgets.QCheckBox("false-alarm check (−z)")
        self.cb_mirror.setChecked(True)
        self.cb_mirror.setToolTip("Run the chain on the inverted frame too: outlines found there are false alarms by construction.\n"
                                  "Costs about as much time again.")
        self.cb_mirror_show = QtWidgets.QCheckBox("show them")
        self.cb_mirror_show.setToolTip("Draw the false-alarm outlines (magenta)")
        self.cb_band = QtWidgets.QCheckBox("ignored band")
        self.cb_band.setChecked(True)
        self.cb_dim = QtWidgets.QCheckBox("dim area")
        self.cb_dim.setChecked(True)
        fit = QtWidgets.QPushButton("Fit")
        for w in (QtWidgets.QLabel("Right panel"), self.view_combo, self.pass_combo, self.cb_kept, self.cb_rej, self.cb_mirror, self.cb_mirror_show, self.cb_band, self.cb_dim):
            opts.addWidget(w)
        opts.addStretch(1)
        opts.addWidget(fit)

        self.left, self.right = ImageCanvas(), ImageCanvas()
        self.left.link(self.right)
        fit.clicked.connect(lambda: (self.left.fit(), self.right.fit()))
        split = QtWidgets.QSplitter()
        for title, cv in (("Raw frame", self.left), ("", self.right)):
            box = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            head = QtWidgets.QLabel(title)
            head.setStyleSheet("font-weight: bold;")
            lay.addWidget(head)
            lay.addWidget(cv, 1)
            if cv is self.right:
                self.right_title = head
            split.addWidget(box)

        self.stats = QtWidgets.QLabel()
        self.stats.setWordWrap(True)
        self.stats.setTextFormat(Qt.TextFormat.RichText)
        self.hover = QtWidgets.QLabel(" ")
        self.hover.setStyleSheet("color: gray;")
        self.info = QtWidgets.QLabel("Click an outline to see what the detector measured.")
        self.info.setWordWrap(True)
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color: #b00020;")

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(opts)
        lay.addWidget(self.message)
        lay.addWidget(split, 1)
        lay.addWidget(self.stats)
        lay.addWidget(self.info)
        lay.addWidget(self.hover)

        self.frame_slider.valueChanged.connect(self.frame_spin.setValue)
        self.frame_spin.valueChanged.connect(self.frame_slider.setValue)
        self.frame_spin.valueChanged.connect(self.schedule)
        for w in (self.cb_mirror,):
            w.toggled.connect(self.schedule)
        for w in (self.view_combo, self.pass_combo):
            w.currentIndexChanged.connect(self._render)
        for w in (self.cb_kept, self.cb_rej, self.cb_mirror_show, self.cb_band, self.cb_dim):
            w.toggled.connect(self._render)
        self.cb_mirror.toggled.connect(self.cb_mirror_show.setEnabled)
        for cv in (self.left, self.right):
            cv.hovered.connect(self._on_hover)
            cv.clicked.connect(self._on_click)
        session.cfgChanged.connect(self._on_cfg)
        session.boundaryChanged.connect(self.schedule)
        session.sourceChanged.connect(self._reset_range)
        self._reset_range()

    # ------------------------------------------------------------------ scheduling
    def _on_cfg(self, key: str) -> None:
        if key in ("roi.t0", "roi.t1", ""):
            self._reset_range()
        if key == "" or key.startswith(("detect.", "roi.", "ignore.gb_width_px")):
            self.schedule()

    def _reset_range(self) -> None:
        n = max(1, self.s.c["roi"]["t1"] - self.s.c["roi"]["t0"])
        for w in (self.frame_slider, self.frame_spin):
            w.blockSignals(True)
            w.setRange(0, n - 1)
            w.setValue(min(w.value(), n - 1))
            w.blockSignals(False)
        self.frame_label.setText(f"of {n}  (source frame {self.s.c['roi']['t0'] + self.frame_spin.value()})")
        self.schedule()

    def showEvent(self, e):
        super().showEvent(e)
        self.schedule()

    def schedule(self, *_) -> None:
        self.frame_label.setText(f"of {self.frame_slider.maximum() + 1}  (source frame {self.s.c['roi']['t0'] + self.frame_spin.value()})")
        if self.isVisible():
            self.timer.start()

    def _start(self) -> None:
        err = self.s.roi_error()
        self.message.setText(err)
        self.message.setVisible(bool(err))
        if err or self.s.preview is None:
            return
        import copy

        cfg, paths = copy.deepcopy(self.s.c), [p.copy() for p in self.s.paths]
        k, mirror, pv = self.frame_spin.value(), self.cb_mirror.isChecked(), self.s.preview
        t0 = time.time()

        def work():
            res = pv.run(cfg, k, paths, mirror)
            res.seconds = time.time() - t0
            return res

        self.stats.setText("<i>computing…</i>")
        self.worker.submit(work, self._on_result)

    def _on_error(self, err) -> None:
        self.message.setText(f"preview failed: {err}")
        self.message.setVisible(True)

    def _on_result(self, res) -> None:
        self.result = res
        self._render()

    # ------------------------------------------------------------------ drawing
    def _processed(self, r, mode: str, scale: str, lo: float, hi: float) -> np.ndarray:
        steps = r.scores["steps"][scale]
        thr = r.cfgs[scale]["detect"]["threshold_snr"]
        if mode == "blurred":
            return render.gray_rgb(steps["blurred"], lo, hi)
        if mode in ("diff", "smooth"):
            img = steps[mode]
            a, b = np.percentile(img, [1, 99.7])
            return render.gray_rgb(img, a, b)
        return render.gray_rgb(r.scores["z"][scale], -2.0, max(6.0, 2 * thr + 2))

    def _overlays(self, r, mode: str, scale: str) -> list:
        ov = []
        if self.cb_dim.isChecked():
            ov.append((render.mask_rgba(r.ctx["bg_mean"] < self.s.c["detect"]["bright_min_gl"], render.DIM, 90), 1.0))
        if self.cb_band.isChecked():
            ov.append((render.mask_rgba(r.ctx["ignore_mask"] > 0, render.BAND, 90), 1.0))
        if mode == "cut":
            thr = r.cfgs[scale]["detect"]["threshold_snr"]
            ov.append((render.mask_rgba(r.scores["z"][scale] >= thr, render.ORANGE, 150), 1.0))
        if self.cb_rej.isChecked():
            ov.append((render.outline_rgba(r.real["rejected"], render.REJECT, 200), 1.0))
        if self.cb_kept.isChecked():
            tab = r.real["table"]
            kept = tab[tab["kept"]]
            lab = r.real["kept"]
            ov.append((render.outline_rgba(lab, render.pass_colour_lut(kept, int(lab.max()) if lab.any() else 0)), 1.0))
        if self.cb_mirror_show.isChecked() and r.mirror is not None:
            ov.append((render.outline_rgba(r.mirror["kept"], render.MIRROR), 1.0))
        return ov

    def _render(self, *_) -> None:
        r = self.result
        if r is None:
            return
        mode, scale = self.view_combo.currentData(), self.pass_combo.currentData()
        lo, hi = np.percentile(r.frame, [1, 99])
        self.left.set_image(render.gray_rgb(r.frame, lo, hi))
        self.right.set_image(self._processed(r, mode, scale, lo, hi))
        ov = self._overlays(r, mode, scale)
        self.left.set_overlays(ov)
        self.right.set_overlays(ov)
        self.right_title.setText(f"{self.view_combo.currentText()} — {self.pass_combo.currentText()}")
        self.stats.setText(self._stats_html(r))

    def _stats_html(self, r) -> str:
        s = r.summary()
        rej = ", ".join(f"{k} {v}" for k, v in s["rejected"].items()) or "none"
        txt = (f"<b>{s['kept']} outlines</b> ({s['by_pass']['large']} big-spot + {s['by_pass']['small']} small-spot pass; "
               f"<span style='color:#2a78d6'>blue</span> / <span style='color:#eb6834'>orange</span>)")
        if "mirror_kept" in s:
            ratio = s["mirror_ratio"]
            txt += (f" &nbsp;·&nbsp; <span style='color:#d628a0'><b>mirror (−z): {s['mirror_kept']}</b></span> → "
                    f"<b>{ratio:.2f}</b> false alarms per outline")
        txt += f" &nbsp;·&nbsp; rejected: {rej} &nbsp;·&nbsp; median area {s['median_area']:.0f} px² &nbsp;·&nbsp; {r.seconds:.1f} s"
        return txt

    def _label_at(self, x: float, y: float):
        r = self.result
        if r is None:
            return None
        iy, ix = int(y), int(x)
        for key, kept in (("kept", True), ("rejected", False)):
            lab = int(r.real[key][iy, ix])
            if lab:
                row = r.real["table"][r.real["table"]["label"] == lab]
                if len(row):
                    return row.iloc[0], kept
        return None

    def _on_hover(self, x: float, y: float) -> None:
        r = self.result
        if r is None or np.isnan(x):
            self.hover.setText(" ")
            return
        iy, ix = int(y), int(x)
        z = r.scores["z"]
        self.hover.setText(f"x {ix}  y {iy}   raw {r.frame[iy, ix]:.0f}   score big {z['large'][iy, ix]:+.2f}  small {z['small'][iy, ix]:+.2f}   "
                           f"background {r.ctx['bg_mean'][iy, ix]:.0f} gl")

    def _on_click(self, x: float, y: float, _btn: int) -> None:
        hit = self._label_at(x, y)
        if hit is None:
            self.info.setText("No outline there.")
            return
        row, kept = hit
        what = "kept" if kept else f"rejected ({row['reject_reason']})"
        self.info.setText(f"<b>{what}</b> · {'big' if row['scale'] == 'large' else 'small'}-spot pass · peak score {row['depth']:.2f} · "
                          f"area {row['area']:.0f} px² · diameter {row['eq_diam']:.1f} px · elongation {row['elongation']:.1f} · "
                          f"background {row['bg_mean_gl']:.0f} gl ({row['brightness_class']}) · {row['gb_dist']:.0f} px from the boundary")
