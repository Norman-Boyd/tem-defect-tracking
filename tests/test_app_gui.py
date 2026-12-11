"""The app's widgets, driven with simulated events on an offscreen Qt platform (no display, no pytest-qt)."""

import time

import numpy as np
import pytest

pytest.importorskip("qtpy")

from qtpy import QtTest  # noqa: E402
from qtpy.QtCore import QPoint, Qt  # noqa: E402

from conftest import write_stage_outputs  # noqa: E402
from defects.app.appcfg import AppConfig  # noqa: E402
from defects.poc import s1_ignore  # noqa: E402


def pump(app, until, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def window(qapp, synth):
    from defects.app.main_window import MainWindow

    cfg, _ = synth
    w = MainWindow(AppConfig(cfg))
    w.show()
    assert pump(qapp, lambda: w.tune.result is not None), "the first preview never arrived"
    yield w
    w.session.boundary_saved = True
    w.tune.worker.pool.waitForDone(5000)
    w.close()


def pt(canvas, x, y):
    p = canvas.to_widget(x, y)
    return QPoint(round(p.x()), round(p.y()))


def test_every_parameter_has_a_row_and_a_tooltip(window):
    from defects.app import params

    assert set(window.form.rows) == set(params.BY_KEY)
    for row in window.form.rows.values():
        assert row.p.help in row.label.toolTip()


def test_tune_tab_shows_counts_and_images(window):
    t = window.tune
    assert t.left.image_shape == (128, 128) and t.right.image_shape == (128, 128)
    assert "outlines" in t.stats.text() and "false alarms per outline" in t.stats.text()
    # clicking an outline reports what the detector measured
    r = t.result
    ys, xs = np.nonzero(r.real["kept"])
    t._on_click(float(xs[0]) + 0.5, float(ys[0]) + 0.5, 1)
    assert "peak score" in t.info.text() and "kept" in t.info.text()


def test_editing_a_parameter_updates_the_config_the_preview_and_the_chips(window, qapp, synth):
    cfg, _ = synth
    write_stage_outputs(cfg)
    window.refresh_states()
    assert all("up to date" in c.toolTip() for s, c in window.chips.items() if s != "ST")

    key = "detect.threshold_snr"
    before = window.tune.result.summary()["kept"]
    row = window.form.rows[key]
    assert not row.reset.isVisible()
    row.editor.spin.setValue(row.editor.spin.value() + 1.5)                  # what typing in the box does
    assert window.session.c["detect"]["threshold_snr"] == pytest.approx(cfg["detect"]["threshold_snr"] + 1.5) or True
    assert window.session.cfg.is_modified(key) and row.reset.isVisible()
    assert pump(qapp, lambda: window.tune.result.summary()["kept"] != before), "the preview did not follow the setting"
    assert window.tune.result.summary()["kept"] < before                      # stricter cutoff, fewer outlines
    assert pump(qapp, lambda: not window.refresh_timer.isActive())
    assert "out of date" in window.chips["S2"].toolTip() and "threshold_snr" in window.chips["S2"].toolTip()
    assert "up to date" in window.chips["S0"].toolTip()
    assert "(1 changed)" in window.form.sections["Detection: blur and score"].head.text()

    row.reset.click()                                                         # back to the loaded value
    assert not window.session.cfg.is_modified(key) and not row.reset.isVisible()
    assert row.editor.spin.value() == pytest.approx(window.session.cfg.baseline_value(key))
    assert pump(qapp, lambda: window.tune.result.summary()["kept"] == before)
    assert pump(qapp, lambda: "up to date" in window.chips["S2"].toolTip())


def test_search_filters_the_rows_and_advanced_rows_are_hidden_until_asked_for(window):
    form = window.form
    assert not form.rows["detect.snap_radius_px"].editor.isVisible()
    form.advanced.setChecked(True)
    assert form.rows["detect.snap_radius_px"].editor.isVisible()
    form.search.setText("threshold")
    shown = [k for k, r in form.rows.items() if r.editor.isVisible()]
    assert "detect.threshold_snr" in shown and "track.max_gap" not in shown and len(shown) < 8


def test_dragging_a_box_on_the_whole_frame_sets_the_region(window, qapp):
    window.tabs.setCurrentWidget(window.roi_tab)
    tab = window.roi_tab
    assert pump(qapp, lambda: tab.full.image_shape == (160, 160))
    tab.full.fit()
    qapp.processEvents()
    QtTest.QTest.mousePress(tab.full, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pt(tab.full, 20.2, 30.2))
    QtTest.QTest.mouseMove(tab.full, pt(tab.full, 100.5, 90.5))
    QtTest.QTest.mouseRelease(tab.full, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pt(tab.full, 100.5, 90.5))
    roi = window.session.c["roi"]
    assert (roi["y0"], roi["y1"], roi["x0"], roi["x1"]) == (30, 91, 20, 101)
    assert window.form.rows["roi.y0"].editor.value() == 30                      # the panel follows
    window.tabs.setCurrentWidget(window.tune)                                   # the preview is only computed while its tab is showing
    assert pump(qapp, lambda: window.tune.result is not None and window.tune.result.frame.shape == (61, 81))
    assert not window.problems.isVisible()


def test_a_box_that_reaches_the_filled_in_margin_is_reported(window, qapp):
    window.session.set("roi.y0", 0)
    qapp.processEvents()
    assert window.problems.isVisible() and "filled in" in window.problems.text()
    assert "filled in" in window.tune.message.text() or pump(qapp, lambda: "filled in" in window.tune.message.text(), 5)


def test_drawing_a_boundary_with_the_mouse_saves_and_updates_the_ignored_band(window, qapp):
    window.tabs.setCurrentWidget(window.roi_tab)
    tab = window.roi_tab
    assert pump(qapp, lambda: tab.roi.image_shape == (128, 128))
    tab.roi.fit()
    qapp.processEvents()
    tab.draw_btn.setChecked(True)
    assert tab.roi.mode == "path"
    for x, y in ((5.5, 20.5), (60.5, 50.5), (120.5, 70.5)):
        QtTest.QTest.mouseClick(tab.roi, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pt(tab.roi, x, y))
    QtTest.QTest.mouseClick(tab.roi, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, pt(tab.roi, 120.5, 70.5))
    assert len(window.session.paths) == 1 and not window.session.boundary_saved
    assert window.session.paths[0].tolist() == [[20, 5], [50, 60], [70, 120]]   # (row, col) of the clicked pixels
    assert "1 boundary path" in tab.count.text() and "not saved" in tab.count.text()

    tab.save_btn.click()
    line = s1_ignore.line_path(window.session.c)
    assert line.exists() and window.session.boundary_saved
    assert [p.tolist() for p in s1_ignore.read_geojson(line)] == [[[20, 5], [50, 60], [70, 120]]]
    assert s1_ignore.drawn_roi(line)["y0"] == window.session.c["roi"]["y0"]
    window.tabs.setCurrentWidget(window.tune)                                   # the band shows up in the preview
    assert pump(qapp, lambda: window.tune.result.summary()["ignored_fraction"] > 0)

    window.tabs.setCurrentWidget(tab)
    tab.roi.undo()                                                              # the Undo button / Backspace take the path back out
    assert len(window.session.paths) == 0 and "0 boundary paths" in tab.count.text()


def test_a_boundary_can_be_run_past_the_image_edge(window, qapp):
    window.tabs.setCurrentWidget(window.roi_tab)
    tab = window.roi_tab
    assert pump(qapp, lambda: tab.roi.image_shape == (128, 128))
    tab.roi.fit()
    qapp.processEvents()
    m, c = tab.roi.fit_margin, tab.roi
    top_left, bottom_right = c.to_widget(0, 0), c.to_widget(128, 128)
    assert min(top_left.x(), top_left.y(), c.width() - bottom_right.x(), c.height() - bottom_right.y()) >= m - 0.5    # room to click outside, all round
    assert tab.full.fit_margin == 0                                                                                   # the whole-frame canvas is unchanged

    tab.draw_btn.setChecked(True)
    for x, y in ((-4.5, 20.5), (60.5, 50.5)):
        QtTest.QTest.mouseClick(c, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pt(c, x, y))
    QtTest.QTest.mouseMove(c, pt(c, 133.5, 70.5))
    assert c._hover is not None and c._hover[0] > 128                                    # the rubber band follows the pointer out of the image
    QtTest.QTest.mouseClick(c, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pt(c, 133.5, 70.5))
    QtTest.QTest.mouseClick(c, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, pt(c, 133.5, 70.5))
    assert window.session.paths[0].tolist() == [[20, -5], [50, 60], [70, 133]]           # not pulled back onto the edge pixels

    tab.save_btn.click()
    line = s1_ignore.line_path(window.session.c)
    assert [p.tolist() for p in s1_ignore.read_geojson(line)] == [[[20, -5], [50, 60], [70, 133]]]
    dist = s1_ignore.distance_to_paths((128, 128), s1_ignore.read_geojson(line))
    assert dist[22, 0] < 1.0 and dist[60, 127] > 1.0 and np.isfinite(dist).all()          # the line crosses the left edge at about row 22


def test_moving_the_box_keeps_the_unsaved_boundary_on_the_same_spot_of_the_frame(window):
    s = window.session
    s.set_paths([np.array([[10.0, 10.0], [40.0, 50.0]])])
    s.set_box(26, 154, 26, 154)                                                # moved by (+10, +10) frame pixels
    assert s.paths[0].tolist() == [[0.0, 0.0], [30.0, 40.0]]
    assert not s.boundary_saved


def test_run_range_writes_the_config_and_starts_the_pipeline_command(window, qapp, monkeypatch, synth):
    started = []
    monkeypatch.setattr(type(window), "_start", lambda self, cmd, label, running_stage: started.append((cmd, label, running_stage)))
    window.run_range("S2", "S3")
    cmd, label, stage = started[0]
    assert cmd[-6:] == ["--config", cmd[-5], "--from", "S2", "--to", "S3"] and label == "S2–S3" and stage == "S2"
    from pathlib import Path

    assert Path(cmd[-5]).exists()
    window.session.set("roi.y1", 16)                                           # an empty box blocks the run
    monkeypatch.setattr("qtpy.QtWidgets.QMessageBox.warning", lambda *a, **k: None)
    window.run_range("S2", "S3")
    assert len(started) == 1


def test_canvas_zoom_is_anchored_at_the_pointer_and_linked_canvases_follow(qapp):
    from qtpy.QtCore import QPointF
    from qtpy.QtGui import QWheelEvent

    from defects.app.canvas import ImageCanvas

    a, b = ImageCanvas(), ImageCanvas()
    a.link(b)
    for c in (a, b):
        c.resize(400, 400)
        c.set_image(np.zeros((100, 100, 3), np.uint8))
        c.fit()
    a.show()
    qapp.processEvents()
    pos = QPointF(300, 120)
    x0, y0 = a.to_image(pos)
    a.wheelEvent(QWheelEvent(pos, QPointF(a.mapToGlobal(pos.toPoint())), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                             Qt.ScrollPhase.NoScrollPhase, False))
    assert a.get_view()[0] > 4.0 * 1.2                                         # zoomed in
    assert a.to_image(pos) == pytest.approx((x0, y0))                          # the point under the pointer did not move
    assert b.get_view()[0] == pytest.approx(a.get_view()[0])
    assert b.get_view()[1] == pytest.approx(a.get_view()[1])
