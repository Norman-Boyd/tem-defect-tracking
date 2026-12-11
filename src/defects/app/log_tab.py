"""The "Log" tab: what the running stage prints. Qt only."""

from __future__ import annotations

from qtpy import QtGui, QtWidgets
from qtpy.QtCore import Qt


class LogTab(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.view = QtWidgets.QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(20000)
        self.view.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self.view.clear)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.view, 1)
        lay.addWidget(clear, 0, Qt.AlignmentFlag.AlignRight)

    def append(self, text: str) -> None:
        self.view.appendPlainText(text.rstrip("\n"))
