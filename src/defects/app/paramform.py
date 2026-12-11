"""The parameter panel, generated from `params.PARAMS`: one row per parameter, grouped, searchable, with reset and modified marks. Qt only.

A row edits `AppConfig` directly and emits `changed(key)`; everything else (the live preview, the stage chips) listens to that. Rows whose
value differs from the loaded config are bold with a reset button. `refresh()` re-reads every value without emitting, for when the
config is replaced or another widget (the box on the ROI tab) changed a value.
"""

from __future__ import annotations

from qtpy import QtWidgets
from qtpy.QtCore import Qt, Signal

from . import params
from .appcfg import AppConfig

MODIFIED_COLOUR = "#c25a00"


def _fmt(v) -> str:
    if v is None:
        return "no limit"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


class _Number(QtWidgets.QWidget):
    """Spin box plus slider for an int or a float, kept in step. `valueChanged(value)` fires on user edits only."""

    valueChanged = Signal(object)

    def __init__(self, p: params.Param, integer: bool):
        super().__init__()
        self.integer = integer
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.spin = QtWidgets.QSpinBox() if integer else QtWidgets.QDoubleSpinBox()
        self.spin.setKeyboardTracking(False)
        self.spin.setFixedWidth(84)
        if not integer:
            self.spin.setDecimals(p.decimals)
        self.spin.setSingleStep(p.step or (1 if integer else 10 ** -p.decimals))
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimumWidth(60)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.set_range(p.lo, p.hi)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def set_range(self, lo, hi) -> None:
        self.lo, self.hi = lo, hi
        self.spin.blockSignals(True)
        self.spin.setRange(lo, hi)
        self.spin.blockSignals(False)
        step = self.spin.singleStep()
        self.ticks = max(1, round((hi - lo) / step))
        self.slider.blockSignals(True)
        self.slider.setRange(0, min(self.ticks, 4000))
        self.slider.blockSignals(False)
        self.slider.setVisible(self.ticks <= 4000)

    def _tick(self, v) -> int:
        return round((v - self.lo) / (self.hi - self.lo) * self.slider.maximum()) if self.hi > self.lo else 0

    def set_value(self, v) -> None:
        for w, f in ((self.spin, lambda: self.spin.setValue(v)), (self.slider, lambda: self.slider.setValue(self._tick(v)))):
            w.blockSignals(True)
            f()
            w.blockSignals(False)

    def value(self):
        return self.spin.value()

    def _from_spin(self, v) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(self._tick(v))
        self.slider.blockSignals(False)
        self.valueChanged.emit(int(v) if self.integer else float(v))

    def _from_slider(self, t) -> None:
        frac = t / self.slider.maximum() if self.slider.maximum() else 0
        v = self.lo + frac * (self.hi - self.lo)
        step = self.spin.singleStep()
        v = round(v / step) * step if step else v
        v = int(round(v)) if self.integer else round(v, self.spin.decimals())
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)
        self.valueChanged.emit(v)


class _Optional(QtWidgets.QWidget):
    """A number that can be switched off (None): a check box 'limit' and a spin box."""

    valueChanged = Signal(object)

    def __init__(self, p: params.Param):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.check = QtWidgets.QCheckBox("limit")
        self.spin = QtWidgets.QSpinBox() if p.integer else QtWidgets.QDoubleSpinBox()
        if not p.integer:
            self.spin.setDecimals(p.decimals)
        self.spin.setRange(p.lo, p.hi)
        self.spin.setKeyboardTracking(False)
        self.spin.setFixedWidth(96)
        lay.addWidget(self.check)
        lay.addWidget(self.spin)
        lay.addStretch(1)
        self.spin.setEnabled(False)
        self.check.toggled.connect(self._edited)
        self.spin.valueChanged.connect(self._edited)

    def _edited(self, *_) -> None:
        self.spin.setEnabled(self.check.isChecked())
        self.valueChanged.emit(self.value())

    def value(self):
        return None if not self.check.isChecked() else self.spin.value()

    def set_value(self, v) -> None:
        for w in (self.check, self.spin):
            w.blockSignals(True)
        self.check.setChecked(v is not None)
        if v is not None:
            self.spin.setValue(v)
        self.spin.setEnabled(v is not None)
        for w in (self.check, self.spin):
            w.blockSignals(False)


class _Pair(QtWidgets.QWidget):
    valueChanged = Signal(object)

    def __init__(self, p: params.Param):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.a, self.b = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for s in (self.a, self.b):
            s.setRange(int(p.lo), int(p.hi))
            s.setKeyboardTracking(False)
            s.valueChanged.connect(lambda *_: self.valueChanged.emit(self.value()))
            lay.addWidget(s)
        lay.insertWidget(1, QtWidgets.QLabel("to"))
        lay.addStretch(1)

    def value(self):
        return [self.a.value(), self.b.value()]

    def set_value(self, v) -> None:
        for s, x in ((self.a, v[0]), (self.b, v[1])):
            s.blockSignals(True)
            s.setValue(int(x))
            s.blockSignals(False)


class _Floats(QtWidgets.QLineEdit):
    valueChanged = Signal(object)

    def __init__(self):
        super().__init__()
        self.editingFinished.connect(self._done)

    def _parse(self):
        try:
            return [float(t) for t in self.text().replace(";", ",").split(",") if t.strip()]
        except ValueError:
            return None

    def _done(self) -> None:
        v = self._parse()
        self.setStyleSheet("" if v else "border: 1px solid #c00;")
        if v:
            self.valueChanged.emit([int(x) if float(x).is_integer() else x for x in v])

    def value(self):
        return self._parse()

    def set_value(self, v) -> None:
        self.setText(", ".join(f"{x:g}" for x in v))
        self.setStyleSheet("")


class _Path(QtWidgets.QWidget):
    valueChanged = Signal(object)

    def __init__(self):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QtWidgets.QLineEdit()
        btn = QtWidgets.QToolButton()
        btn.setText("…")
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)
        self.edit.editingFinished.connect(lambda: self.valueChanged.emit(self.edit.text().strip()))
        btn.clicked.connect(self._browse)

    def _browse(self) -> None:
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Raw video", self.edit.text(), "Video (*.avi *.mp4 *.mov *.mkv);;All files (*)")
        if f:
            self.edit.setText(f)
            self.valueChanged.emit(f)

    def value(self):
        return self.edit.text().strip()

    def set_value(self, v) -> None:
        self.edit.setText(str(v or ""))


class _Bool(QtWidgets.QCheckBox):
    valueChanged = Signal(object)

    def __init__(self):
        super().__init__()
        self.toggled.connect(lambda b: self.valueChanged.emit(bool(b)))

    def value(self):
        return self.isChecked()

    def set_value(self, v) -> None:
        self.blockSignals(True)
        self.setChecked(bool(v))
        self.blockSignals(False)


class _Choice(QtWidgets.QComboBox):
    valueChanged = Signal(object)

    def __init__(self, choices):
        super().__init__()
        self.addItems(list(choices))
        self.currentTextChanged.connect(lambda t: self.valueChanged.emit(t))

    def value(self):
        return self.currentText()

    def set_value(self, v) -> None:
        self.blockSignals(True)
        self.setCurrentText(str(v))
        self.blockSignals(False)


def make_editor(p: params.Param) -> QtWidgets.QWidget:
    return {"float": lambda: _Number(p, False), "int": lambda: _Number(p, True), "bool": _Bool, "choice": lambda: _Choice(p.choices),
            "optional": lambda: _Optional(p), "floats": _Floats, "intpair": lambda: _Pair(p), "path": _Path}[p.kind]()


class _Row:
    def __init__(self, p: params.Param, editor, label, reset, unit):
        self.p, self.editor, self.label, self.reset, self.unit = p, editor, label, reset, unit

    def widgets(self):
        return [w for w in (self.label, self.editor, self.reset, self.unit) if w is not None]


class _Section(QtWidgets.QWidget):
    """A collapsible group: a header button and a grid of rows."""

    def __init__(self, title: str):
        super().__init__()
        self.title = title
        self.head = QtWidgets.QToolButton()
        self.head.setStyleSheet("QToolButton { border: none; font-weight: bold; text-align: left; padding: 4px; }")
        self.head.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.head.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.head.setCheckable(True)
        self.head.setChecked(True)
        self.body = QtWidgets.QWidget()
        self.grid = QtWidgets.QGridLayout(self.body)
        self.grid.setContentsMargins(8, 0, 4, 6)
        self.grid.setColumnStretch(1, 1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.head)
        lay.addWidget(self.body)
        self.head.toggled.connect(self._toggle)
        self.set_count(0)

    def _toggle(self, on: bool) -> None:
        self.body.setVisible(on)
        self.head.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)

    def set_count(self, n_modified: int) -> None:
        self.head.setArrowType(Qt.ArrowType.DownArrow if self.head.isChecked() else Qt.ArrowType.RightArrow)
        self.head.setText(self.title + (f"   ({n_modified} changed)" if n_modified else ""))


class ParamForm(QtWidgets.QWidget):
    changed = Signal(str)

    def __init__(self, cfg: AppConfig, setter=None, parent=None):
        """`setter(key, value)` applies an edit (default: straight into `cfg`); the app passes `Session.set` so that moving the box also
        moves the drawn boundary and every tab hears about the change."""
        super().__init__(parent)
        self.cfg = cfg
        self._setter = setter or (lambda k, v: self.cfg.set(k, v))
        self.rows: dict[str, _Row] = {}
        self.sections: dict[str, _Section] = {}
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("search parameters…")
        self.search.setClearButtonEnabled(True)
        self.advanced = QtWidgets.QCheckBox("advanced")
        self.advanced.setToolTip("Also show the rarely changed settings")
        bar.addWidget(self.search, 1)
        bar.addWidget(self.advanced)
        outer.addLayout(bar)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        host = QtWidgets.QWidget()
        self.host_layout = QtWidgets.QVBoxLayout(host)
        self.host_layout.setContentsMargins(0, 0, 0, 0)
        self.host_layout.setSpacing(2)
        scroll.setWidget(host)
        outer.addWidget(scroll, 1)
        for group in params.GROUPS:
            sec = _Section(group)
            self.sections[group] = sec
            self.host_layout.addWidget(sec)
        for p in params.PARAMS:
            self._add_row(p)
        self.host_layout.addStretch(1)
        self.search.textChanged.connect(self._filter)
        self.advanced.toggled.connect(self._filter)
        self.refresh()
        self._filter()

    # ------------------------------------------------------------------ building
    def _add_row(self, p: params.Param) -> None:
        sec = self.sections[p.group]
        r = sec.grid.rowCount()
        label = QtWidgets.QLabel(p.label)
        label.setWordWrap(True)
        editor = make_editor(p)
        reset = QtWidgets.QToolButton()
        reset.setText("↺")
        reset.setToolTip("Back to the value the config had when it was loaded")
        reset.setAutoRaise(True)
        unit = QtWidgets.QLabel(p.unit)
        unit.setStyleSheet("color: gray;")
        sec.grid.addWidget(label, r, 0)
        sec.grid.addWidget(editor, r, 1)
        sec.grid.addWidget(unit, r, 2)
        sec.grid.addWidget(reset, r, 3)
        row = _Row(p, editor, label, reset, unit)
        self.rows[p.key] = row
        editor.valueChanged.connect(lambda v, k=p.key: self._edited(k, v))
        reset.clicked.connect(lambda _=False, k=p.key: self._reset(k))
        stage = f"{p.stage} ({params.STAGE_NAMES[p.stage]})"
        for w in (label, editor, unit):
            w.setToolTip(f"{p.help}\n\nConfig key: {p.key}\nChanging it reruns from stage {stage}.")

    # ------------------------------------------------------------------ behaviour
    def _edited(self, key: str, value) -> None:
        if value is None and self.rows[key].p.kind != "optional":
            return
        before = self.cfg.get(key)
        self._setter(key, value)
        if self.cfg.get(key) != before:
            self._style(key)
            self.changed.emit(key)

    def _reset(self, key: str) -> None:
        before = self.cfg.get(key)
        self._setter(key, self.cfg.baseline_value(key))
        if self.cfg.get(key) != before:
            self.refresh_key(key)
            self.changed.emit(key)

    def refresh_key(self, key: str) -> None:
        """Show the config's current value of one parameter (no `changed` signal)."""
        self.rows[key].editor.set_value(self.cfg.get(key))
        self._style(key)

    def set_config(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.refresh()

    def _style(self, key: str) -> None:
        row = self.rows[key]
        mod = self.cfg.is_modified(key)
        f = row.label.font()
        f.setBold(mod)
        row.label.setFont(f)
        row.label.setStyleSheet(f"color: {MODIFIED_COLOUR};" if mod else "")
        row.reset.setVisible(mod)
        row.label.setToolTip(f"{row.p.help}\n\nConfig key: {key}\nLoaded value: {_fmt(self.cfg.baseline_value(key))}"
                             f"\nChanging it reruns from stage {row.p.stage} ({params.STAGE_NAMES[row.p.stage]}).")
        for g, sec in self.sections.items():
            sec.set_count(sum(1 for r in self.rows.values() if r.p.group == g and self.cfg.is_modified(r.p.key)))

    def refresh(self) -> None:
        """Re-read every value from the config (no `changed` signals)."""
        for key, row in self.rows.items():
            row.editor.set_value(self.cfg.get(key))
            self._style(key)

    def set_limits(self, limits: dict[str, tuple[float, float]]) -> None:
        """New (lo, hi) for the numeric rows named in `limits` (the box coordinates depend on the stack)."""
        for key, (lo, hi) in limits.items():
            ed = self.rows[key].editor
            if isinstance(ed, _Number):
                ed.set_range(lo, hi)
                ed.set_value(self.cfg.get(key))

    def _filter(self, *_) -> None:
        text = self.search.text().strip().lower()
        show_adv = self.advanced.isChecked() or bool(text)
        shown = {g: 0 for g in self.sections}
        for row in self.rows.values():
            p = row.p
            ok = (show_adv or not p.advanced or self.cfg.is_modified(p.key)) and \
                 (not text or text in p.label.lower() or text in p.key.lower() or text in p.help.lower() or text in p.group.lower())
            for w in row.widgets():
                w.setVisible(ok and (w is not row.reset or self.cfg.is_modified(p.key)))
            shown[p.group] += ok
        for g, sec in self.sections.items():
            sec.setVisible(shown[g] > 0)

    def focus_key(self, key: str) -> None:
        """Scroll to a parameter and flash its label (used by the 'why is this stale' links)."""
        self.search.clear()
        row = self.rows[key]
        self.sections[row.p.group].head.setChecked(True)
        row.editor.setFocus()
