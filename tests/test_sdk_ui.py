"""
Offscreen Qt 6 smoke & behavioral tests for LPSCam SDK UI:
- First-Start Windows-Installer-style Setup Wizard auto-launch & 3-step flow
- Simplified DriverPage (no manual firmware actions, plain-language status, Light/Dark mode)
- Instant auto-starting PreviewPage (no Start button, auto-start on tab enter, auto-stop on leave)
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

    def test_first_start_wizard_auto_launch_and_steps(self):
        from ui import LPSCamSDKWindow
        from ui.pages.setup_wizard import FirstStartWizardPage

        with tempfile.TemporaryDirectory() as td:
            # 1. Auto-opens Setup Wizard on first start when driver is NOT installed
            with (
                mock.patch.dict(os.environ, {"LPSCAM_SDK_DATA_DIR": td}),
                mock.patch("ui.main_window.PS4DriverInstaller.has_driver_store_package_fast", return_value=False),
                mock.patch("ui.main_window.find_ps4_device_paths", return_value=[]),
                mock.patch.object(LPSCamSDKWindow, "_probe_status_async", return_value=None),
            ):
                win_first = LPSCamSDKWindow(auto_poll=True)
                try:
                    self.assertTrue(win_first.is_wizard_open())
                    self.assertEqual(win_first.root_stack.currentIndex(), 1)
                    self.assertEqual(win_first.setup_wizard.step_stack.currentIndex(), FirstStartWizardPage.STEP_WELCOME)
                finally:
                    win_first.close()

            # 2. Opens main shell directly when driver IS already installed
            with (
                mock.patch.dict(os.environ, {"LPSCAM_SDK_DATA_DIR": td}),
                mock.patch("ui.main_window.PS4DriverInstaller.has_driver_store_package_fast", return_value=True),
                mock.patch.object(LPSCamSDKWindow, "_probe_status_async", return_value=None),
            ):
                win_ready = LPSCamSDKWindow(auto_poll=True)
                try:
                    self.assertFalse(win_ready.is_wizard_open())
                    self.assertEqual(win_ready.root_stack.currentIndex(), 0)
                finally:
                    win_ready.close()

            # 3. Full 3-step wizard walkthrough with --setup (`force_setup=True`)
            win = self._build_window(td, force_setup=True)
            try:
                wiz = win.setup_wizard
                self.assertTrue(win.is_wizard_open())
                self.assertEqual(wiz.btn_primary.text(), "Install Driver")
                self.assertEqual(wiz.btn_secondary.text(), "Skip for now")

                wiz.set_hardware_connected(True, "DRIVER_MISSING")
                self.assertIn("detected", wiz.lbl_hint_text.text().lower())
                wiz.set_hardware_connected(False, "DISCONNECTED")

                # Step 1: Installing progress ticks
                wiz.show_installing()
                self.assertEqual(wiz.step_stack.currentIndex(), FirstStartWizardPage.STEP_INSTALLING)
                self.assertFalse(wiz.btn_primary.isEnabled())
                for pct, label in (
                    (25, "Installing WinUSB..."),
                    (75, "Preparing firmware..."),
                    (92, "Checking camera..."),
                    (100, "Done!"),
                ):
                    wiz.set_install_progress(pct, label)
                    self.assertEqual(wiz.progress_bar.value(), pct)

                # Step 2 (Error branch)
                wiz.show_finish(False, "UAC cancelled")
                self.assertEqual(wiz.step_stack.currentIndex(), FirstStartWizardPage.STEP_FINISH)
                self.assertEqual(wiz.btn_primary.text(), "Try Again")
                self.assertEqual(wiz.btn_secondary.text(), "Skip for now")

                # Step 2 (Success branch) -> Open Camera Preview exits wizard onto Preview tab
                wiz.show_finish(True, "Driver and firmware installed.")
                self.assertEqual(wiz.btn_primary.text(), "Open Camera Preview")
                self.assertEqual(wiz.btn_secondary.text(), "Open Driver Manager")
                wiz._handle_primary_clicked()
                self.assertFalse(win.is_wizard_open())
                self.assertEqual(win._active_page, "preview")
            finally:
                win.close()

    def test_simplified_driver_page_no_firmware_actions_and_theme(self):
        from ui.theme import PALETTE, PALETTE_DARK, PALETTE_LIGHT, is_dark_mode

        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td)
            try:
                # Simplified UI: no manual Firmware Actions card/buttons
                self.assertFalse(hasattr(win.driver_page, "firmware_card"))
                self.assertFalse(hasattr(win.driver_page, "btn_download_firmware"))
                self.assertFalse(hasattr(win.driver_page, "btn_upload_firmware"))
                self.assertTrue(hasattr(win.driver_page, "btn_open_wizard"))

                # All 4 hardware/driver states render cleanly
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

                # Guided Setup Wizard button opens wizard cleanly
                win.driver_page.btn_open_wizard.click()
                self.assertTrue(win.is_wizard_open())
                win.close_setup_wizard(target_page="driver", animate=False)
                self.assertFalse(win.is_wizard_open())

                # Live Light <-> Dark theme round-trip
                win.apply_theme(True)
                self.assertTrue(is_dark_mode())
                self.assertEqual(PALETTE["bg_window"], PALETTE_DARK["bg_window"])
                win.apply_theme(False)
                self.assertFalse(is_dark_mode())
                self.assertEqual(PALETTE["bg_window"], PALETTE_LIGHT["bg_window"])
            finally:
                win.close()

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

                # Hardware READY -> switching to Preview starts stream INSTANTLY
                win._on_status_ready(
                    {"state": "READY", "connected": True, "firmware_cached": True},
                    {"installed": True, "is_own": True, "firmware_present": True},
                )
                win.switch_page("preview", animate=False)
                self.assertTrue(
                    _pump_events_until(lambda: win._backend is not None and win.timer_preview.isActive()),
                    "Preview backend did not auto-start when entering Preview tab",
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

    def test_preview_error_shows_inline_retry_without_popup(self):
        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td, backend_factory=lambda **kw: _FakePS4Backend(should_succeed=False, **kw))
            try:
                win._on_status_ready(
                    {"state": "READY", "connected": True, "firmware_cached": True},
                    {"installed": True, "is_own": True, "firmware_present": True},
                )
                win.switch_page("preview", animate=False)
                self.assertTrue(
                    _pump_events_until(lambda: not win._is_starting_preview and not win.preview_page.btn_retry.isHidden()),
                    "Inline Retry button did not appear after failed preview open",
                )
                self.assertIsNone(win._backend)
                self.assertFalse(win.preview_page.btn_retry.isHidden())

                # DRIVER_MISSING shows Install Driver CTA when idle
                win._on_status_ready(
                    {"state": "DRIVER_MISSING", "connected": True, "firmware_cached": False},
                    {"installed": False, "is_own": False, "firmware_present": False},
                )
                win.preview_page.set_streaming_state(False, status_text="Waiting")
                self.assertFalse(win.preview_page.btn_go_driver.isHidden())
            finally:
                win.close()


if __name__ == "__main__":
    unittest.main()
