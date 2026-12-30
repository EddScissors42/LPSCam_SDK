"""
LPSCam SDK Qt 6 UI package.
"""
from __future__ import annotations

import sys

import cv2
from PySide6.QtWidgets import QApplication

from .main_window import LPSCamSDKWindow


def launch_app(*, initial_page: str = "preview") -> int:
    cv2.setNumThreads(1)  # small pictures: waking OpenCV's thread pool costs more than it saves
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("LPSCam SDK")
    win = LPSCamSDKWindow(initial_page=initial_page)
    win.show()
    return int(app.exec())


__all__ = ["LPSCamSDKWindow", "launch_app"]
