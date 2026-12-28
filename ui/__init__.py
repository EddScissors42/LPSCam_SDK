"""
LPSCam SDK Qt 6 User Interface Package.
"""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from ui.main_window import LPSCamSDKWindow


def launch_app(*, force_setup: bool = False) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = LPSCamSDKWindow(auto_poll=True, force_setup=force_setup)
    window.show()
    return int(app.exec())


__all__ = ["LPSCamSDKWindow", "launch_app"]
