"""
LPSCam SDK Qt 6 UI package.
"""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from .main_window import LPSCamSDKWindow


def launch_app(*, initial_page: str = "preview") -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("LPSCam SDK")
    win = LPSCamSDKWindow(initial_page=initial_page)
    win.show()
    return int(app.exec())


__all__ = ["LPSCamSDKWindow", "launch_app"]
