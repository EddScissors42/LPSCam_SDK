"""
Offscreen Qt 6 smoke & behavioral tests for LPSCam SDK UI:
- Window construction with PlayStation sidebar (Driver & Firmware + Camera Preview)
- Live Light/Dark theme switching without errors
- DriverPage visual state transitions (DISCONNECTED, DRIVER_MISSING, BOOTLOADER_UPLOADING, READY)
- PreviewPage frame transform (mirror + orientation 0/90/180/270) and mocked Start/Poll/Stop cycle
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtWidgets import QApplication  # noqa: E402

_APP = QApplication.instance() or QApplication([])


class _FakeUsbDev:
    def __init__(self):
        self.led_on = True
        self.led_calls = []

    def set_led(self, on: bool) -> bool:
        self.led_on = bool(on)
        self.led_calls.append(bool(on))
        return True


class _FakePS4Backend:
    def __init__(self, target_w=1280, target_h=800, target_fps=60, eye="right", **_kw):
        self.actual_width = target_w
        self.actual_height = target_h
        self.actual_fps = target_fps
        self.eye = eye
        self.usb_dev = _FakeUsbDev()
        self.started = False
        self.stopped = False
        self._delivered = False

    def start(self) -> bool:
        self.started = True
        return True

    def stop(self) -> None:
        self.stopped = True

    def set_eye(self, eye: str) -> None:
        self.eye = eye

    def read_frame(self, only_new: bool = False):
        if only_new and self._delivered:
            return None
        self._delivered = True
        frame = np.zeros((200, 320, 3), dtype=np.uint8)
        frame[:, :, 0] = 180
        frame[40:160, 80:240, 2] = 220
        return frame


class TestLPSCamSDKUI(unittest.TestCase):
    def _build_window(self, data_dir: str):
        from ui import LPSCamSDKWindow

        with mock.patch.dict(os.environ, {"LPSCAM_SDK_DATA_DIR": data_dir}):
            return LPSCamSDKWindow(auto_poll=False)

    def test_window_navigation_theme_and_driver_states(self):
        from ui.theme import PALETTE, PALETTE_DARK, PALETTE_LIGHT, is_dark_mode

        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td)
            try:
                self.assertEqual(win.stacked_view.count(), 2)
                self.assertEqual(win.stacked_view.currentIndex(), 0)

                # Switch to preview and back
                win.switch_page("preview", animate=False)
                self.assertEqual(win.stacked_view.currentIndex(), 1)
                win.switch_page("driver", animate=False)
                self.assertEqual(win.stacked_view.currentIndex(), 0)

                # All 4 hardware/driver states render cleanly
                states = [
                    (
                        {"state": "DISCONNECTED", "firmware_cached": False},
                        {"installed": False, "is_own": False, "firmware_present": False, "status_label": "Not installed"},
                        False,
                    ),
                    (
                        {"state": "DRIVER_MISSING", "firmware_cached": False},
                        {"installed": False, "is_own": False, "firmware_present": False, "status_label": "Not installed"},
                        True,
                    ),
                    (
                        {"state": "BOOTLOADER_UPLOADING", "firmware_cached": True},
                        {
                            "installed": True,
                            "is_own": True,
                            "firmware_present": True,
                            "driver_path": td,
                            "firmware_path": str(Path(td) / "firmware.bin"),
                            "status_label": "Installed (Legacy PSCam WinUSB)",
                        },
                        False,
                    ),
                    (
                        {"state": "READY", "firmware_cached": True},
                        {
                            "installed": True,
                            "is_own": True,
                            "firmware_present": True,
                            "driver_path": td,
                            "firmware_path": str(Path(td) / "firmware.bin"),
                            "status_label": "Installed (Legacy PSCam WinUSB)",
                        },
                        False,
                    ),
                ]
                for hw, drv, expect_quick_btn in states:
                    win._on_status_ready(hw, drv)
                    self.assertEqual(not win.driver_page.btn_quick_install.isHidden(), expect_quick_btn or (not drv["installed"]))

                # In READY state, preview button is enabled and driver quick install is hidden
                self.assertTrue(win.preview_page.btn_toggle_preview.isEnabled())
                self.assertTrue(win.driver_page.btn_quick_install.isHidden())
                self.assertTrue(win.driver_page.btn_uninstall_driver.isEnabled())

                # Live Light <-> Dark theme round-trip
                win.apply_theme(True)
                self.assertTrue(is_dark_mode())
                self.assertEqual(PALETTE["bg_window"], PALETTE_DARK["bg_window"])
                win.apply_theme(False)
                self.assertFalse(is_dark_mode())
                self.assertEqual(PALETTE["bg_window"], PALETTE_LIGHT["bg_window"])
            finally:
                win.close()

    def test_embedded_preview_lifecycle_and_frame_transforms(self):
        from ui.pages.preview_page import transform_preview_frame

        # Frame transform checks (90 deg swaps H/W, mirror flips horizontally)
        src = np.zeros((10, 20, 3), dtype=np.uint8)
        src[0, 0] = (10, 20, 30)
        mirrored = transform_preview_frame(src, mirror=True, orientation_deg=0)
        self.assertEqual(tuple(mirrored[0, -1]), (10, 20, 30))
        rot90 = transform_preview_frame(src, mirror=False, orientation_deg=90)
        self.assertEqual(rot90.shape, (20, 10, 3))

        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td)
            try:
                fake = _FakePS4Backend()
                win._backend = fake
                win._on_preview_start_done(True, "")
                self.assertEqual(win.preview_page.btn_toggle_preview.text(), "STOP PREVIEW")
                self.assertTrue(win.preview_page.chk_led.isEnabled())

                # Switch eye live
                win.preview_page.seg_eye.setCurrentIndex(2, emit=True)
                self.assertEqual(fake.eye, "sbs")

                # Poll one frame into CameraPreviewCanvas
                win._poll_preview_frame()
                self.assertIsNotNone(win.preview_page.canvas._qimage)
                self.assertFalse(win.preview_page.canvas._qimage.isNull())
                # Grab canvas pixmap offscreen to exercise paintEvent
                pm = win.preview_page.canvas.grab()
                self.assertFalse(pm.isNull())

                # Stop cleans up backend
                win.stop_preview()
                self.assertTrue(fake.stopped)
                self.assertIsNone(win._backend)
                self.assertEqual(win.preview_page.btn_toggle_preview.text(), "START PREVIEW")
            finally:
                win.close()


if __name__ == "__main__":
    unittest.main()
