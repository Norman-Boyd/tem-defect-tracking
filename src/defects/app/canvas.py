"""ImageCanvas: a zoomable, pannable image with overlays, an editable polyline layer and a draggable box. Qt (through qtpy) only.

Image coordinates are pixels with the origin at the top-left corner of pixel (0, 0), so pixel (r, c) covers [c, c+1) x [r, r+1).
Boundary vertices use the project's convention (pixel centres at integer values, as in napari and defects.poc.s1_ignore): a click on
a pixel stores that pixel's (row, col), and it is drawn at the pixel's centre.

Modes (`mode`): "view" (drag to pan, click emits `clicked`), "path" (click adds a vertex; Enter, double-click or right-click finishes the
path; Backspace undoes; Esc drops the unfinished path) and "box" (drag a rectangle; emits `boxDragged`). The wheel zooms around the
pointer and the middle button pans in every mode. Two canvases can be kept in step with `link`.
"""

from __future__ import annotations

import math

import numpy as np
from qtpy import QtGui, QtWidgets
from qtpy.QtCore import QPointF, QRectF, Qt, Signal

PATH_COLOUR = QtGui.QColor(255, 176, 0)
BOX_COLOUR = QtGui.QColor(60, 200, 120)


def qimage(arr: np.ndarray) -> QtGui.QImage:
    """QImage that owns a copy of a uint8 H×W×3 (RGB) or H×W×4 (RGBA) array."""
    a = np.ascontiguousarray(arr, np.uint8)
    h, w, c = a.shape
    fmt = QtGui.QImage.Format.Format_RGB888 if c == 3 else QtGui.QImage.Format.Format_RGBA8888
    return QtGui.QImage(a.tobytes(), w, h, c * w, fmt).copy()


class ImageCanvas(QtWidgets.QWidget):
    viewChanged = Signal()
    hovered = Signal(float, float)                 # image x, y under the pointer; (nan, nan) when it leaves
    clicked = Signal(float, float, int)            # image x, y, Qt mouse button (view mode, a click that did not drag)
    pathsChanged = Signal()
    boxDragged = Signal(int, int, int, int)        # y0, y1, x0, x1 of the dragged box, whole pixels, clipped to the image

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(160, 160)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self._base: QtGui.QImage | None = None
        self._overlays: list[tuple[QtGui.QImage, float]] = []
        self._shape = (0, 0)
        self._scale, self._off, self._fitted = 1.0, QPointF(0, 0), True
        self.mode = "view"
        self.fit_margin = 0                        # widget pixels left free around the image when it is fitted (room to click outside it)
        self.paths: list[np.ndarray] = []          # finished boundaries, each N×2 (row, col)
        self._cur: list[tuple[int, int]] = []      # vertices of the unfinished path
        self.box: tuple[int, int, int, int] | None = None     # y0, y1, x0, x1 drawn as a rectangle
        self.box_editable = False
        self.shade_outside: tuple[int, int, int, int] | None = None   # y0, y1, x0, x1: everything outside is dimmed
        self.extras = None                         # callable(QPainter): draws in image coordinates, on top of the overlays
        self._hover: tuple[float, float] | None = None
        self._pan_from: QPointF | None = None
        self._press_at: QPointF | None = None
        self._drag_from: QPointF | None = None
        self._linked: list[ImageCanvas] = []
        self._syncing = False

    # ------------------------------------------------------------------ content
    def set_image(self, rgb: np.ndarray, keep_view: bool = True) -> None:
        """Show an H×W×3 uint8 image. The view is kept when the size is unchanged (and `keep_view`), else fitted."""
        shape = rgb.shape[:2]
        self._base = qimage(rgb)
        if shape != self._shape or not keep_view:
            self._shape, self._fitted = shape, True
        self.update()

    def set_overlays(self, overlays: list[tuple[np.ndarray, float]]) -> None:
        """Overlays on top of the image, each an H×W×4 uint8 RGBA array and an opacity 0-1, drawn in order."""
        self._overlays = [(qimage(a), op) for a, op in overlays]
        self.update()

    def clear(self) -> None:
        self._base, self._overlays, self._shape = None, [], (0, 0)
        self.update()

    @property
    def image_shape(self) -> tuple[int, int]:
        return self._shape

    # ------------------------------------------------------------------ view
    def _fit(self) -> None:
        h, w = self._shape
        if not h or not w:
            return
        m = 2 * self.fit_margin
        s = min(max(self.width() - m, 1) / w, max(self.height() - m, 1) / h)
        self._scale = max(s, 1e-3)
        self._off = QPointF((self.width() - w * self._scale) / 2, (self.height() - h * self._scale) / 2)
        self._fitted = True

    def fit(self) -> None:
        self._fit()
        self.update()
        self._emit_view()

    def to_image(self, p: QPointF) -> tuple[float, float]:
        return ((p.x() - self._off.x()) / self._scale, (p.y() - self._off.y()) / self._scale)

    def to_widget(self, x: float, y: float) -> QPointF:
        return QPointF(self._off.x() + x * self._scale, self._off.y() + y * self._scale)

    def get_view(self) -> tuple[float, tuple[float, float]]:
        """(pixels per image pixel, image point at the widget centre)."""
        return self._scale, self.to_image(QPointF(self.width() / 2, self.height() / 2))

    def set_view(self, scale: float, centre: tuple[float, float]) -> None:
        self._scale, self._fitted = scale, False
        self._off = QPointF(self.width() / 2 - centre[0] * scale, self.height() / 2 - centre[1] * scale)
        self.update()

    def link(self, other: "ImageCanvas") -> None:
        """Keep zoom and pan of the two canvases in step (both directions)."""
        self._linked.append(other)
        other._linked.append(self)

    def _emit_view(self) -> None:
        self.viewChanged.emit()
        if self._syncing:
            return
        for o in self._linked:
            o._syncing = True
            try:
                o.set_view(*self.get_view())
            finally:
                o._syncing = False

    def resizeEvent(self, e):
        if self._fitted:
            self._fit()
        super().resizeEvent(e)

    # ------------------------------------------------------------------ paths and box
    def set_paths(self, paths: list[np.ndarray]) -> None:
        self.paths = [np.asarray(p, float).copy() for p in paths]
        self._cur = []
        self.update()

    def finish_path(self) -> None:
        if len(self._cur) >= 2:
            self.paths.append(np.array(self._cur, float))
            self.pathsChanged.emit()
        self._cur = []
        self.update()

    def undo(self) -> None:
        if self._cur:
            self._cur.pop()
        elif self.paths:
            self.paths.pop()
            self.pathsChanged.emit()
        self.update()

    def clear_paths(self) -> None:
        self.paths, self._cur = [], []
        self.pathsChanged.emit()
        self.update()

    def set_box(self, box: tuple[int, int, int, int] | None) -> None:
        self.box = box
        self.update()

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(24, 24, 26))
        if self._base is None:
            p.setPen(QtGui.QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "nothing to show yet")
            return
        if self._fitted:
            self._fit()
        h, w = self._shape
        p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, self._scale < 1.0)
        p.translate(self._off)
        p.scale(self._scale, self._scale)
        p.drawImage(0, 0, self._base)
        for img, op in self._overlays:
            p.setOpacity(op)
            p.drawImage(0, 0, img)
        p.setOpacity(1.0)
        if self.shade_outside is not None:
            y0, y1, x0, x1 = self.shade_outside
            path = QtGui.QPainterPath()
            path.addRect(QRectF(0, 0, w, h))
            inner = QtGui.QPainterPath()
            inner.addRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            p.fillPath(path.subtracted(inner), QtGui.QColor(0, 0, 0, 140))
        if self.extras is not None:
            p.save()
            self.extras(p)
            p.restore()
        self._paint_paths(p)
        if self.box is not None:
            y0, y1, x0, x1 = self.box
            pen = QtGui.QPen(BOX_COLOUR, 2)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))

    def _paint_paths(self, p: QtGui.QPainter) -> None:
        pen = QtGui.QPen(PATH_COLOUR, 2)
        pen.setCosmetic(True)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for path in self.paths + ([np.array(self._cur, float)] if len(self._cur) >= 1 else []):
            pts = [QPointF(c + 0.5, r + 0.5) for r, c in path]
            if len(pts) >= 2:
                p.drawPolyline(pts)
            for q in pts:                                          # vertex markers of constant screen size
                m = p.worldTransform().map(q)
                p.save()
                p.resetTransform()
                p.setBrush(PATH_COLOUR)
                p.drawEllipse(m, 3, 3)
                p.restore()
        if self._cur and self._hover is not None and self.mode == "path":    # rubber band to the pointer
            r, c = self._cur[-1]
            dash = QtGui.QPen(PATH_COLOUR, 1, Qt.PenStyle.DashLine)
            dash.setCosmetic(True)
            p.setPen(dash)
            p.drawLine(QPointF(c + 0.5, r + 0.5), QPointF(self._hover[0], self._hover[1]))

    # ------------------------------------------------------------------ mouse and keys
    def _vertex(self, pos: QPointF) -> tuple[int, int]:
        """(row, col) of the pixel under the pointer. Not clipped to the image: a boundary has to be able to run past its edge
        (S1 measures distances inside the image only, whatever lies outside)."""
        x, y = self.to_image(pos)
        return int(math.floor(y)), int(math.floor(x))

    def wheelEvent(self, e):
        if self._base is None:
            return
        pos = e.position()
        f = 1.25 ** (e.angleDelta().y() / 120)
        new = min(max(self._scale * f, 0.05), 80.0)
        k = new / self._scale
        self._off = QPointF(pos.x() - (pos.x() - self._off.x()) * k, pos.y() - (pos.y() - self._off.y()) * k)
        self._scale, self._fitted = new, False
        self.update()
        self._emit_view()

    def mousePressEvent(self, e):
        self.setFocus()
        pos, btn = e.position(), e.button()
        if self._base is None:
            return
        if btn == Qt.MouseButton.MiddleButton or (btn == Qt.MouseButton.LeftButton and self.mode == "view"):
            self._pan_from, self._press_at = pos, pos
        elif btn == Qt.MouseButton.LeftButton and self.mode == "path":
            self._cur.append(self._vertex(pos))
            self.update()
        elif btn == Qt.MouseButton.RightButton and self.mode == "path":
            self.finish_path()
        elif btn == Qt.MouseButton.LeftButton and self.mode == "box" and self.box_editable:
            self._drag_from = pos

    def mouseDoubleClickEvent(self, e):
        if self.mode == "path" and e.button() == Qt.MouseButton.LeftButton:
            if self._cur:
                self._cur.pop()                                 # the double-click's first press already added this vertex
            self.finish_path()
        elif self.mode == "view" and e.button() == Qt.MouseButton.LeftButton:
            self.fit()

    def mouseMoveEvent(self, e):
        pos = e.position()
        x, y = self.to_image(pos)
        inside = 0 <= x < self._shape[1] and 0 <= y < self._shape[0]
        self._hover = (x, y) if inside or self.mode == "path" else None
        self.hovered.emit(*((x, y) if inside else (math.nan, math.nan)))
        if self._pan_from is not None:
            d = pos - self._pan_from
            self._off += d
            self._pan_from, self._fitted = pos, False
            self._emit_view()
        elif self._drag_from is not None:
            self.box = self._box_from(self._drag_from, pos)
        self.update()

    def _box_from(self, a: QPointF, b: QPointF) -> tuple[int, int, int, int]:
        (xa, ya), (xb, yb) = self.to_image(a), self.to_image(b)
        h, w = self._shape
        y0, y1 = sorted((min(max(math.floor(min(ya, yb)), 0), h - 1), min(max(math.ceil(max(ya, yb)), 1), h)))
        x0, x1 = sorted((min(max(math.floor(min(xa, xb)), 0), w - 1), min(max(math.ceil(max(xa, xb)), 1), w)))
        return int(y0), int(max(y1, y0 + 1)), int(x0), int(max(x1, x0 + 1))

    def mouseReleaseEvent(self, e):
        pos = e.position()
        if self._pan_from is not None:
            moved = (pos - self._press_at).manhattanLength() if self._press_at is not None else 0
            if moved < 4 and e.button() == Qt.MouseButton.LeftButton and self.mode == "view":
                x, y = self.to_image(pos)
                if 0 <= x < self._shape[1] and 0 <= y < self._shape[0]:
                    self.clicked.emit(x, y, int(e.button().value))
            self._pan_from = self._press_at = None
        elif self._drag_from is not None:
            self.box = self._box_from(self._drag_from, pos)
            self._drag_from = None
            self.boxDragged.emit(*self.box)
            self.update()

    def leaveEvent(self, e):
        self._hover = None
        self.hovered.emit(math.nan, math.nan)
        self.update()

    def keyPressEvent(self, e):
        k = e.key()
        if self.mode == "path" and k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_path()
        elif self.mode == "path" and k == Qt.Key.Key_Escape:
            self._cur = []
            self.update()
        elif self.mode == "path" and k == Qt.Key.Key_Backspace:
            self.undo()
        else:
            super().keyPressEvent(e)
