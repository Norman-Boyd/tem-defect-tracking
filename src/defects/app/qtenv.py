"""Qt start-up that has to happen before Qt is imported: make the xcb platform plugin start under WSLg.

The app imports Qt through qtpy, which uses whichever binding the environment has (PyQt6 here, the one napari uses, so the two never mix).

Same three findings as scripts/draw_ignore.py (found by trial there): under Wayland Qt's EGL setup can segfault, so use xcb; Qt 6's xcb
plugin needs six libxcb-* libraries that the conda env has but nothing puts on the loader path, so they are loaded by name first;
anything the user already set in the environment is left alone. The app paints with Qt's raster engine, so it needs no OpenGL.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

XCB_LIBS = ["libxcb-cursor.so.0", "libxcb-icccm.so.4", "libxcb-image.so.0", "libxcb-keysyms.so.1", "libxcb-render-util.so.0", "libxcb-util.so.1"]


def prepare(offscreen: bool = False) -> None:
    """Call before importing Qt. `offscreen=True` renders without a display (tests, screenshots)."""
    if offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        return
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    if os.environ["QT_QPA_PLATFORM"] == "xcb":
        for name in XCB_LIBS:
            try:
                ctypes.CDLL(str(Path(sys.prefix) / "lib" / name), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass     # not in this env: either the system has it, or Qt will say what is missing
