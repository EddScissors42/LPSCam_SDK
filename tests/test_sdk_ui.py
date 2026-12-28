"""
Offscreen Qt 6 smoke & behavioral tests for LPSCam Camera Viewer UI:
- Opens directly on Camera Preview by default (index 0) and supports initial_page="driver"
- Instant auto-starting PreviewPage (no Start button, auto-start on ready, auto-stop on leave)
- Simplified DriverPage (no manual firmware actions, no in-app wizard, plain-language status, Light/Dark mode)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtWidgets import QApplication  # noqa: E402

_APP = QApplication.instance() or QApplication([])


def _pump_events_until(predicate, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _APP.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    _APP.processEvents()
    return bool(predicate())


class _FakeUsbDev:
    def __init__(self):
        self.led_on = True
        self.led_calls = []

    def set_led(self, on: bool) -> bool:
        self.led_on = bool(on)
        self.led_calls.append(bool(on))
        return True


class _FakePS4Backend:
    def __init__(self, target_w=1280, target_h=800, target_fps=60, eye="right", *, should_succeed=True, **_kw):
        self.actual_width = target_w
        self.actual_height = target_h
        self.actual_fps = target_fps
        self.eye = eye
        self.usb_dev = _FakeUsbDev()
        self.should_succeed = bool(should_succeed)
        self.started = False
        self.stopped = False
        self._delivered = False

    def start(self) -> bool:
        self.started = True
        return self.should_succeed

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
    def _build_window(self, data_dir: str, **kwargs):
        from ui import LPSCamSDKWindow

        kwargs.setdefault("auto_poll", False)
        with mock.patch.dict(os.environ, {"LPSCAM_SDK_DATA_DIR": data_dir}):
            return LPSCamSDKWindow(**kwargs)

    def test_preview_is_default_tab_and_driver_page_is_simplified(self):
        from ui.theme import PALETTE, PALETTE_DARK, PALETTE_LIGHT, is_dark_mode

        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td)
            try:
                # Default landing tab is Camera Preview (index 0); no Qt setup wizard
                self.assertEqual(win.stacked_view.count(), 2)
                self.assertEqual(win.stacked_view.currentIndex(), 0)
                self.assertEqual(win._active_page, "preview")
                self.assertFalse(hasattr(win, "setup_wizard"))

                # Simplified DriverPage: no manual Firmware Actions and no in-app wizard button
                self.assertFalse(hasattr(win.driver_page, "firmware_card"))
                self.assertFalse(hasattr(win.driver_page, "btn_download_firmware"))
                self.assertFalse(hasattr(win.driver_page, "btn_upload_firmware"))
                self.assertFalse(hasattr(win.driver_page, "btn_open_wizard"))

                # Switch to Driver tab (index 1) and test all 4 hardware/driver states
                win.switch_page("driver", animate=False)
                self.assertEqual(win.stacked_view.currentIndex(), 1)
                states = [
                    (
                        {"state": "DISCONNECTED", "connected": False, "firmware_cached": False},
                        {"installed": False, "is_own": False, "firmware_present": False},
                        True,
                    ),
                    (
                        {"state": "DRIVER_MISSING", "connected": True, "firmware_cached": False},
                        {"installed": False, "is_own": False, "firmware_present": False},
                        True,
                    ),
                    (
                        {"state": "BOOTLOADER_UPLOADING", "connected": True, "firmware_cached": True},
                        {
                            "installed": True,
                            "is_own": True,
                            "firmware_present": True,
                            "driver_path": td,
                        },
                        False,
                    ),
                    (
                        {"state": "READY", "connected": True, "firmware_cached": True},
                        {
                            "installed": True,
                            "is_own": True,
                            "firmware_present": True,
                            "driver_path": td,
                        },
                        False,
                    ),
                ]
                for hw, drv, expect_quick_btn in states:
                    win._on_status_ready(hw, drv)
                    self.assertEqual(not win.driver_page.btn_quick_install.isHidden(), expect_quick_btn)

                self.assertTrue(win.driver_page.btn_quick_install.isHidden())
                self.assertTrue(win.driver_page.btn_uninstall_driver.isEnabled())
                self.assertEqual(win.driver_page.btn_repair_driver.text(), "Repair")

                # Live Light <-> Dark theme round-trip
                win.apply_theme(True)
                self.assertTrue(is_dark_mode())
                self.assertEqual(PALETTE["bg_window"], PALETTE_DARK["bg_window"])
                win.apply_theme(False)
                self.assertFalse(is_dark_mode())
                self.assertEqual(PALETTE["bg_window"], PALETTE_LIGHT["bg_window"])
            finally:
                win.close()

            # Explicit initial_page="driver" opens directly on Driver tab
            win_drv = self._build_window(td, initial_page="driver")
            try:
                self.assertEqual(win_drv.stacked_view.currentIndex(), 1)
                self.assertEqual(win_drv._active_page, "driver")
            finally:
                win_drv.close()

    def test_instant_auto_start_preview_and_auto_stop_on_tab_leave(self):
        from ui.pages.preview_page import transform_preview_frame

        # Frame transform checks (90 deg swaps H/W, mirror flips horizontally)
        src = np.zeros((10, 20, 3), dtype=np.uint8)
        src[0, 0] = (10, 20, 30)
        mirrored = transform_preview_frame(src, mirror=True, orientation_deg=0)
        self.assertEqual(tuple(mirrored[0, -1]), (10, 20, 30))
        rot90 = transform_preview_frame(src, mirror=False, orientation_deg=90)
        self.assertEqual(rot90.shape, (20, 10, 3))

        created: list[_FakePS4Backend] = []

        def _factory(**kw):
            inst = _FakePS4Backend(**kw)
            created.append(inst)
            return inst

        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td, backend_factory=_factory)
            try:
                # No manual Start/Stop button on simplified PreviewPage
                self.assertFalse(hasattr(win.preview_page, "btn_toggle_preview"))

                # Already on Preview tab -> as soon as status reports READY, stream starts INSTANTLY
                win._on_status_ready(
                    {"state": "READY", "connected": True, "firmware_cached": True},
                    {"installed": True, "is_own": True, "firmware_present": True},
                )
                self.assertTrue(
                    _pump_events_until(lambda: win._backend is not None and win.timer_preview.isActive()),
                    "Preview backend did not auto-start when camera became READY on default Preview tab",
                )
                self.assertEqual(len(created), 1)
                fake = created[0]
                self.assertTrue(fake.started)
                self.assertTrue(win.preview_page.chk_led.isEnabled())
                self.assertTrue(win.preview_page.btn_retry.isHidden())

                # Switch eye live
                win.preview_page.seg_eye.setCurrentIndex(2, emit=True)
                self.assertEqual(fake.eye, "sbs")

                # Poll one frame into CameraPreviewCanvas and exercise paintEvent offscreen
                win._poll_preview_frame()
                self.assertIsNotNone(win.preview_page.canvas._qimage)
                self.assertFalse(win.preview_page.canvas._qimage.isNull())
                pm = win.preview_page.canvas.grab()
                self.assertFalse(pm.isNull())

                # Leaving Preview tab automatically stops and releases the camera
                win.switch_page("driver", animate=False)
                self.assertTrue(fake.stopped)
                self.assertIsNone(win._backend)
                self.assertFalse(win.timer_preview.isActive())
            finally:
                win.close()

    def test_preview_error_and_driver_missing_navigation(self):
        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td, backend_factory=lambda **kw: _FakePS4Backend(should_succeed=False, **kw))
            try:
                win._on_status_ready(
                    {"state": "READY", "connected": True, "firmware_cached": True},
                    {"installed": True, "is_own": True, "firmware_present": True},
                )
                self.assertTrue(
                    _pump_events_until(lambda: not win._is_starting_preview and not win.preview_page.btn_retry.isHidden()),
                    "Inline Retry button did not appear after failed preview open",
                )
                self.assertIsNone(win._backend)
                self.assertFalse(win.preview_page.btn_retry.isHidden())

                # DRIVER_MISSING shows Install Driver CTA that switches to Driver tab
                win._on_status_ready(
                    {"state": "DRIVER_MISSING", "connected": True, "firmware_cached": False},
                    {"installed": False, "is_own": False, "firmware_present": False},
                )
                win.preview_page.set_streaming_state(False, status_text="Waiting")
                self.assertFalse(win.preview_page.btn_go_driver.isHidden())
                win.preview_page.btn_go_driver.click()
                self.assertEqual(win._active_page, "driver")
            finally:
                win.close()


if __name__ == "__main__":
    unittest.main()
