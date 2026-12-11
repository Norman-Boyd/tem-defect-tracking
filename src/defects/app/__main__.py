"""Start the app: `python -m defects.app [--config configs/poc.yaml]`.

`--screenshots DIR` renders every tab to a PNG in DIR without a display and exits (how the pictures of the app are made, and a smoke test).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _pump(app, seconds: float, until=None) -> None:
    end = time.time() + seconds
    while time.time() < end and not (until is not None and until()):
        app.processEvents()
        time.sleep(0.02)


def screenshots(app, win, out: Path, frame: int = 60) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    win.show()
    win.tune.frame_spin.setValue(min(frame, win.tune.frame_spin.maximum()))
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        w = win.tabs.widget(i)
        _pump(app, 30, until=(lambda: win.tune.result is not None) if w is win.tune else (lambda: True))
        _pump(app, 1.5)
        path = out / f"app_{i}_{win.tabs.tabText(i).lower().replace(' ', '_')}.png"
        win.grab().save(str(path))
        written.append(path)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="POC config to start from (default: configs/poc.yaml)")
    ap.add_argument("--screenshots", metavar="DIR", default=None, help="save a picture of every tab into DIR and exit (no display needed)")
    args = ap.parse_args(argv)

    from . import qtenv

    qtenv.prepare(offscreen=bool(args.screenshots))
    from qtpy import QtWidgets

    from .. import io
    from .appcfg import AppConfig
    from .main_window import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("Defect lab")
    win = MainWindow(AppConfig.load(args.config or io.REPO_ROOT / "configs" / "poc.yaml"))
    if args.screenshots:
        for p in screenshots(app, win, Path(args.screenshots)):
            print(p)
        return 0
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
