"""Run a function in a worker thread and deliver only the newest result to the GUI thread. Qt only.

`Latest.submit(fn, on_result)` starts `fn`; if another `submit` follows before `fn` finishes, the older result is dropped (so dragging a
slider cannot show an out-of-date picture). Exceptions come back through `on_error` (default: the `error` signal).
"""

from __future__ import annotations

from qtpy.QtCore import QObject, QRunnable, QThreadPool, Signal


class _Signals(QObject):
    done = Signal(int, object, object)          # generation, result, exception


class _Task(QRunnable):
    def __init__(self, gen: int, fn, signals: _Signals):
        super().__init__()
        self.gen, self.fn, self.signals = gen, fn, signals

    def run(self):
        try:
            res, err = self.fn(), None
        except Exception as e:  # noqa: BLE001 - handed to the caller
            res, err = None, e
        self.signals.done.emit(self.gen, res, err)


class Latest(QObject):
    error = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.pool.setExpiryTimeout(300)             # an idle worker thread exits after 0.3 s (the default is 30 s)
        self.gen = 0
        self._cb: dict[int, tuple] = {}
        self._signals = _Signals()
        self._signals.done.connect(self._done)

    def submit(self, fn, on_result, on_error=None) -> None:
        self.gen += 1
        self._cb = {self.gen: (on_result, on_error)}
        self.pool.start(_Task(self.gen, fn, self._signals))

    def _done(self, gen: int, res, err) -> None:
        cb = self._cb.pop(gen, None)
        if cb is None or gen != self.gen:
            return
        on_result, on_error = cb
        if err is not None:
            (on_error or self.error.emit)(err)
        else:
            on_result(res)
