"""The app window: parameter panel on the left, the tabs in the middle, a strip of stage chips and a progress bar at the bottom. Qt only.

Runs are subprocesses (see `runs`): the pipeline stages S0-S4 via `python -m defects.poc.pipeline`, and stabilization of
the raw video via scripts/run_stabilize.py. A chip per stage shows whether its output exists and was made with the settings that are set
now (hover for which setting differs); click a chip to run from that stage, or to run only that stage. The process is started in its own
process group so Stop also ends the stages' worker pools.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
from pathlib import Path

from qtpy import QtGui, QtWidgets
from qtpy.QtCore import QProcess, Qt, QTimer

from .. import io
from . import params, runs, status
from .appcfg import AppConfig
from .paramform import ParamForm
from .log_tab import LogTab
from .roi_tab import RoiTab
from .session import Session
from .tracks_tab import TracksTab
from .tune_tab import TuneTab

MARKER = re.compile(r"^##### (S\d) #####")
CHIP_STYLE = {"current": ("●", "#1a7f37"), "stale": ("●", "#c25a00"), "missing": ("○", "#8a8a8a"), "running": ("◐", "#2a78d6")}
POC_STAGES = [s for s in params.STAGES if s != "ST"]


class NewProjectDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("New project from a raw video")
        form = QtWidgets.QFormLayout(self)
        self.video = QtWidgets.QLineEdit()
        browse = QtWidgets.QPushButton("Browse…")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.video, 1)
        row.addWidget(browse)
        self.clip = QtWidgets.QLineEdit()
        self.folder = QtWidgets.QLineEdit(str(Path.home() / "defect-projects"))
        form.addRow("Raw video", row)
        form.addRow("Name (clip id)", self.clip)
        form.addRow("Project folder", self.folder)
        form.addRow(QtWidgets.QLabel("Everything the pipeline writes goes under the project folder; the video is only read."))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        form.addRow(buttons)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        browse.clicked.connect(self._browse)

    def _browse(self) -> None:
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Raw video", "", "Video (*.avi *.mp4 *.mov *.mkv);;All files (*)")
        if f:
            self.video.setText(f)
            if not self.clip.text():
                self.clip.setText(re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(f).stem))

    def values(self) -> tuple[str, str, str]:
        return self.video.text().strip(), self.clip.text().strip(), self.folder.text().strip()


class Chip(QtWidgets.QToolButton):
    def __init__(self, stage: str, on_run):
        super().__init__()
        self.stage = stage
        self.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setAutoRaise(True)
        menu = QtWidgets.QMenu(self)
        if stage == "ST":
            menu.addAction("Stabilize the raw video…", lambda: on_run("ST", "ST"))
        else:
            last = POC_STAGES[-1]
            menu.addAction(f"Run from {stage} to {last}", lambda: on_run(stage, last))
            menu.addAction(f"Run only {stage}", lambda: on_run(stage, stage))
        self.setMenu(menu)

    def show_state(self, st: status.StageState, running: bool = False) -> None:
        sym, colour = CHIP_STYLE["running" if running else st.state]
        self.setText(f"{sym} {self.stage} {params.STAGE_NAMES[self.stage]}")
        self.setStyleSheet(f"QToolButton {{ color: {colour}; font-weight: bold; padding: 2px 6px; }} QToolButton::menu-indicator {{ image: none; }}")
        self.setToolTip({"current": "up to date", "stale": f"out of date — {st.why}", "missing": "no output yet"}[st.state] + ("\n(running)" if running else ""))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, cfg: AppConfig):
        super().__init__()
        self.session = Session(cfg)
        self.proc: QProcess | None = None
        self.proc_label = ""
        self.stage_running: str | None = None
        self.setWindowTitle("Defect lab")
        self.resize(1500, 950)

        self.form = ParamForm(cfg, setter=self.session.set)
        self.problems = QtWidgets.QLabel()
        self.problems.setWordWrap(True)
        self.problems.setTextFormat(Qt.TextFormat.RichText)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(4, 4, 4, 4)
        ll.addWidget(self.problems)
        ll.addWidget(self.form, 1)
        dock = QtWidgets.QDockWidget("Parameters", self)
        dock.setWidget(left)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        dock.setMinimumWidth(430)

        self.log = LogTab()
        self.tune, self.roi_tab = TuneTab(self.session), RoiTab(self.session)
        self.tracks = TracksTab(self.session)
        self.tabs = QtWidgets.QTabWidget()
        for w, name in ((self.tune, "Tune detection"), (self.roi_tab, "Region and boundary"), (self.tracks, "Tracks"), (self.log, "Log")):
            self.tabs.addTab(w, name)
        self.setCentralWidget(self.tabs)

        self.chips = {s: Chip(s, self.run_range) for s in params.STAGES}
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setRange(0, len(POC_STAGES))
        self.progress.setTextVisible(False)
        self.status_text = QtWidgets.QLabel("Ready")
        bar = self.statusBar()
        for s in params.STAGES:
            bar.addWidget(self.chips[s])
        bar.addWidget(self.progress)
        bar.addWidget(self.status_text, 1)

        self._menus()
        self.refresh_timer = QTimer(self, singleShot=True, interval=300)
        self.refresh_timer.timeout.connect(self.refresh_states)
        self.session.cfgChanged.connect(self._on_session_cfg)
        self.session.sourceChanged.connect(self._on_source)
        self.session.boundaryChanged.connect(self._boundary_changed)
        self._on_source()
        self.refresh_states()
        self._update_title()

    # ------------------------------------------------------------------ menus
    def _action(self, menu, text: str, slot, shortcut=None):
        """A menu entry as an explicit QAction: `addAction(text, slot, shortcut)` has a different argument order in PyQt6 and PySide6."""
        act = QtGui.QAction(text, self)
        if shortcut is not None:
            act.setShortcut(QtGui.QKeySequence(shortcut))
        act.triggered.connect(lambda _checked=False: slot())
        menu.addAction(act)
        return act

    def _menus(self) -> None:
        mb = self.menuBar()
        f = mb.addMenu("&File")
        self._action(f, "&Open config…", self.open_config, QtGui.QKeySequence.StandardKey.Open)
        self._action(f, "&Save config as…", self.save_config, QtGui.QKeySequence.StandardKey.Save)
        self._action(f, "&New project from a raw video…", self.new_project)
        f.addSeparator()
        self._action(f, "&Quit", self.close, QtGui.QKeySequence.StandardKey.Quit)
        r = mb.addMenu("&Run")
        self.act_stale = self._action(r, "Run what is out of date", self.run_stale, "Ctrl+R")
        self._action(r, f"Run all ({POC_STAGES[0]}–{POC_STAGES[-1]})", lambda: self.run_range(POC_STAGES[0], POC_STAGES[-1]))
        self._action(r, "Stabilize the raw video…", lambda: self.run_range("ST", "ST"))
        self.act_stop = self._action(r, "Stop", self.stop, "Ctrl+.")
        self.act_stop.setEnabled(False)
        h = mb.addMenu("&Help")
        self._action(h, "What is not in the parameter panel", self.about_fixed)

    def about_fixed(self) -> None:
        QtWidgets.QMessageBox.information(self, "Not in the panel", (params.__doc__ or "").split("Not in the table, because")[-1].strip().replace("\n", " "))

    # ------------------------------------------------------------------ config events
    def _update_title(self) -> None:
        p = self.session.cfg.path
        self.setWindowTitle(f"Defect lab — {self.session.c['clip_id']} — {p.name if p else 'unsaved config'}{' *' if self.session.cfg.dirty else ''}")

    def _on_session_cfg(self, key: str) -> None:
        if key == "":
            self.form.set_config(self.session.cfg)
        else:
            self.form.refresh_key(key)
        self.refresh_timer.start()
        self._update_title()
        self._show_problems()

    def _show_problems(self) -> None:
        items = self.session.cfg.problems()
        err = self.session.roi_error() if self.session.preview is not None else ""
        if err:
            items = items + [("error", err)]
        self.problems.setText("".join(f"<div style='color:{'#b00020' if lvl == 'error' else '#c25a00'}'>{'✖' if lvl == 'error' else '▲'} {msg}</div>"
                                      for lvl, msg in items))
        self.problems.setVisible(bool(items))

    def _on_source(self) -> None:
        self.form.set_limits(self.session.limits())
        self._show_problems()
        if self.session.preview is None:
            self.status_text.setText(self.session.source_message.split("\n")[0])

    def _boundary_changed(self) -> None:
        self.refresh_timer.start()

    def refresh_states(self) -> None:
        st = self.session.states()
        for s, chip in self.chips.items():
            chip.show_state(st[s], running=(s == self.stage_running))

    # ------------------------------------------------------------------ file actions
    def open_config(self) -> None:
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a POC config", str(io.REPO_ROOT / "configs"), "YAML (*.yaml *.yml)")
        if f and self._confirm_discard():
            self.session.replace(AppConfig.load(f))

    def save_config(self) -> None:
        start = self.session.cfg.path or (io.REPO_ROOT / "configs" / "poc_app.yaml")
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the settings as a config", str(start), "YAML (*.yaml *.yml)")
        if f:
            self.session.cfg.save(f)
            self.form.refresh()
            self._update_title()
            self.status_text.setText(f"saved {f}")

    def new_project(self) -> None:
        dlg = NewProjectDialog(self)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        video, clip, folder = dlg.values()
        try:
            template = AppConfig.load(io.REPO_ROOT / "configs" / "poc.yaml").cfg
            cfg = runs.new_project_config(template, clip, video, Path(folder) / clip)
        except Exception as e:  # noqa: BLE001 - shown
            QtWidgets.QMessageBox.warning(self, "New project", f"Could not set up the project: {e}")
            return
        self.session.replace(AppConfig(cfg, None))
        self.status_text.setText("New project: run “Stabilize” first, then choose the box on the Region tab.")

    def _confirm_discard(self) -> bool:
        if not (self.session.cfg.dirty or not self.session.boundary_saved):
            return True
        r = QtWidgets.QMessageBox.question(self, "Unsaved changes", "There are unsaved settings or boundary changes. Replace them?")
        return r == QtWidgets.QMessageBox.StandardButton.Yes

    def closeEvent(self, e):
        if self.proc is not None and self.proc.state() != QProcess.ProcessState.NotRunning:
            if QtWidgets.QMessageBox.question(self, "Run in progress", "A run is in progress. Stop it and quit?") != QtWidgets.QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.stop()
            self.proc.waitForFinished(3000)
        if not self.session.boundary_saved and self.session.paths:
            r = QtWidgets.QMessageBox.question(self, "Boundary not saved", "Save the drawn boundary before quitting?",
                                               QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No
                                               | QtWidgets.QMessageBox.StandardButton.Cancel)
            if r == QtWidgets.QMessageBox.StandardButton.Cancel:
                e.ignore()
                return
            if r == QtWidgets.QMessageBox.StandardButton.Yes:
                self.session.save_boundary()
        e.accept()

    # ------------------------------------------------------------------ running
    def run_stale(self) -> None:
        first = status.first_to_run(self.session.states())
        if first is None:
            self.status_text.setText("Everything is up to date.")
            return
        self.run_range(first, POC_STAGES[-1])

    def run_range(self, start: str, stop: str) -> None:
        if self.proc is not None and self.proc.state() != QProcess.ProcessState.NotRunning:
            self.status_text.setText("A run is already in progress.")
            return
        cfg = self.session.c
        if start == "ST":
            return self._run_stabilize()
        errors = [m for lvl, m in self.session.cfg.problems() if lvl == "error"]
        if errors:
            QtWidgets.QMessageBox.warning(self, "Cannot run", "Fix these settings first:\n\n• " + "\n• ".join(errors))
            return
        if start == "S0" and not self.session.source_path().exists():
            QtWidgets.QMessageBox.warning(self, "Cannot run", self.session.source_message)
            return
        if start in ("S0", "S1") and self.session.paths and not self.session.boundary_saved:
            self.session.save_boundary()
        if start in ("S0", "S1") and not (self.session.stage_dir("S1") / "gb_line.geojson").exists():
            QtWidgets.QMessageBox.warning(self, "Cannot run", "Draw the grain boundary first (Region and boundary tab), then save it.")
            self.tabs.setCurrentWidget(self.roi_tab)
            return
        cmd = runs.pipeline_command(runs.write_run_config(cfg), start, stop)
        self._start(cmd, f"{start}–{stop}" if start != stop else start, running_stage=start)

    def _run_stabilize(self) -> None:
        video = Path(str(self.session.cfg.get("source.video") or "")).expanduser()
        if not video.is_file():
            QtWidgets.QMessageBox.warning(self, "Stabilize", "Set “Raw video file” (parameter panel, Stabilization) to the AVI first.")
            return
        r = QtWidgets.QMessageBox.question(self, "Stabilize", "Stabilizing a full-length clip takes about 20 minutes and a few GiB of memory. "
                                           "It runs in the background; you can keep tuning meanwhile. Start?")
        if r != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        cmd = runs.stabilize_command(runs.write_stabilize_config(self.session.c))
        self._start(cmd, "stabilize", running_stage="ST")

    def _start(self, cmd: list[str], label: str, running_stage: str) -> None:
        self.proc, self.proc_label, self.stage_running = QProcess(self), label, running_stage
        self.proc.setWorkingDirectory(str(io.REPO_ROOT))
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self.log.append(f"\n$ {' '.join(cmd)}")
        if shutil.which("setsid"):                                  # own process group, so Stop reaches the worker pools too
            cmd = ["setsid", *cmd]
        self.proc.start(cmd[0], cmd[1:])
        self.act_stop.setEnabled(True)
        self.progress.setValue(0)
        self.status_text.setText(f"running {label}…")
        self.refresh_states()

    def _read(self) -> None:
        text = bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        for line in text.splitlines():
            self.log.append(line)
            m = MARKER.match(line)
            if m:
                self.stage_running = m.group(1)
                if m.group(1) in POC_STAGES:
                    self.progress.setValue(POC_STAGES.index(m.group(1)))
                self.status_text.setText(f"running {m.group(1)} {params.STAGE_NAMES.get(m.group(1), '')}…")
                self.refresh_states()

    def _finished(self, code: int, _status) -> None:
        ok = code == 0
        label, self.stage_running = self.proc_label, None
        self.act_stop.setEnabled(False)
        self.progress.setValue(self.progress.maximum() if ok else self.progress.value())
        self.status_text.setText(f"{label} finished" if ok else f"{label} stopped with exit code {code} — see the Log tab")
        self.log.append(f"[{label} {'finished' if ok else 'exit code ' + str(code)}]")
        if not ok:
            self.tabs.setCurrentWidget(self.log)
        if label == "stabilize":
            self.session.open_source()
        self.refresh_states()
        if self.tracks.isVisible():
            self.tracks.reload()
        self.roi_tab.refresh()

    def stop(self) -> None:
        if self.proc is not None and self.proc.state() != QProcess.ProcessState.NotRunning:
            try:
                os.killpg(self.proc.processId(), signal.SIGTERM)
            except ProcessLookupError:
                pass
            QTimer.singleShot(4000, self._kill_if_running)
            self.status_text.setText("stopping…")

    def _kill_if_running(self) -> None:
        if self.proc is not None and self.proc.state() != QProcess.ProcessState.NotRunning:
            try:
                os.killpg(self.proc.processId(), signal.SIGKILL)
            except ProcessLookupError:
                pass
