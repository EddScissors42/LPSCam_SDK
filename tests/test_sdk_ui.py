"""
Offscreen Qt 6 smoke & behavioral tests for LPSCam Camera Viewer UI:
- 3-tab sidebar: Camera Preview (default, index 0), Body Tracking (index 1), Camera Driver (index 2)
- Brand subtitle "for PlayStation©Camera" and no Dark Mode toggle in sidebar
- Instant auto-starting PreviewPage (0% AI/ONNX) and dedicated on-demand BodyPage
- Simplified DriverPage (no manual firmware actions, plain-language status)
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
    via_service = True

    def __init__(
        self,
        target_w=1280,
        target_h=800,
        target_fps=60,
        eye="right",
        *,
        should_succeed=True,
        body_succeed=True,
        **_kw,
    ):
        self.actual_width = target_w
        self.actual_height = target_h
        self.actual_fps = target_fps
        self.eye = eye
        self.usb_dev = _FakeUsbDev()
        self.should_succeed = bool(should_succeed)
        self.body_succeed = bool(body_succeed)
        self.started = False
        self.stopped = False
        self.body_enabled = False
        self.body_calls: list[bool] = []
        self._frame_seq = 0

    def start(self) -> bool:
        self.started = True
        return self.should_succeed

    def stop(self) -> None:
        self.stopped = True

    def set_eye(self, eye: str) -> None:
        self.eye = eye

    def enable_body_tracking(self, enabled: bool) -> bool:
        self.body_calls.append(bool(enabled))
        if enabled and not self.body_succeed:
            return False
        self.body_enabled = bool(enabled)
        return True

    def read_frame(self, only_new: bool = False):
        self._frame_seq += 1
        frame = np.zeros((200, 320, 3), dtype=np.uint8)
        frame[:, :, 0] = 180
        frame[40:160, 80:240, 2] = 220
        return frame

    def read_body_frame(self, only_new: bool = False):
        if not self.body_enabled:
            return None
        lm = np.zeros((33, 5), dtype=np.float32)
        lm[:, 0] = 0.5
        lm[:, 1] = np.linspace(0.2, 0.9, 33)
        lm[:, 3] = 0.95
        lm[:, 4] = 0.95
        return {
            "seq": self._frame_seq,
            "flags": 0x06,
            "skalitz_active": True,
            "timestamp_us": 1000,
            "source_video_seq": self._frame_seq,
            "tracked_mask": 1,
            "active_body_clients": 1,
            "provider_id": 2,
            "provider": "DirectML",
            "inference_ms": 6.5,
            "bodies": [
                {
                    "slot": 0,
                    "body_id": 1,
                    "presence_score": 0.96,
                    "depth_source": "Stereo",
                    "center_x_m": 0.0,
                    "center_y_m": 0.0,
                    "depth_m": 2.15,
                    "bbox": (0.3, 0.15, 0.7, 0.9),
                    "energy_raw": 0.4,
                    "energy_norm": 0.42,
                    "landmarks": lm,
                    "world_landmarks": np.zeros((33, 3), dtype=np.float32),
                }
            ],
        }

    def read_silhouette_mask(self, only_new: bool = False):
        if not self.body_enabled:
            return None
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[40:210, 100:220] = 1
        return mask


class TestLPSCamSDKUI(unittest.TestCase):
    def _build_window(self, data_dir: str, **kwargs):
        from ui import LPSCamSDKWindow

        kwargs.setdefault("auto_poll", False)
        with mock.patch.dict(os.environ, {"LPSCAM_SDK_DATA_DIR": data_dir}):
            return LPSCamSDKWindow(**kwargs)

    def test_sidebar_branding_tabs_and_simplified_driver_page(self):
        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td)
            try:
                # 3 tabs: Camera Preview (0), Body Tracking (1), Camera Driver (2)
                self.assertEqual(win.stacked_view.count(), 3)
                self.assertEqual(win.stacked_view.currentIndex(), 0)
                self.assertEqual(win._active_page, "preview")

                # Subtitle & Dark Mode toggle removed
                self.assertEqual(win.lbl_brand_sub.text(), "for PlayStation©Camera")
                self.assertFalse(hasattr(win, "chk_dark_mode"))
                self.assertFalse(hasattr(win, "setup_wizard"))

                # Simplified DriverPage
                self.assertFalse(hasattr(win.driver_page, "firmware_card"))
                self.assertFalse(hasattr(win.driver_page, "btn_download_firmware"))
                self.assertFalse(hasattr(win.driver_page, "btn_upload_firmware"))
                self.assertFalse(hasattr(win.driver_page, "btn_open_wizard"))

                # Switch to Driver tab (index 2) and test all 4 hardware/driver states
                win.switch_page("driver", animate=False)
                self.assertEqual(win.stacked_view.currentIndex(), 2)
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
                        {"installed": True, "is_own": True, "firmware_present": True, "driver_path": td},
                        False,
                    ),
                    (
                        {"state": "READY", "connected": True, "firmware_cached": True},
                        {"installed": True, "is_own": True, "firmware_present": True, "driver_path": td},
                        False,
                    ),
                ]
                for hw, drv, expect_quick_btn in states:
                    win._on_status_ready(hw, drv)
                    self.assertEqual(not win.driver_page.btn_quick_install.isHidden(), expect_quick_btn)

                self.assertTrue(win.driver_page.btn_quick_install.isHidden())
                self.assertTrue(win.driver_page.btn_uninstall_driver.isEnabled())
                self.assertEqual(win.driver_page.btn_repair_driver.text(), "Repair")
            finally:
                win.close()

            # Explicit initial_page="body" and "driver"
            win_body = self._build_window(td, initial_page="body")
            try:
                self.assertEqual(win_body.stacked_view.currentIndex(), 1)
                self.assertEqual(win_body._active_page, "body")
            finally:
                win_body.close()

            win_drv = self._build_window(td, initial_page="driver")
            try:
                self.assertEqual(win_drv.stacked_view.currentIndex(), 2)
                self.assertEqual(win_drv._active_page, "driver")
            finally:
                win_drv.close()

    def test_preview_and_dedicated_body_tracking_tab_lifecycle(self):
        from ui.pages.body_page import render_body_overlay
        from ui.pages.preview_page import transform_preview_frame

        # Frame transform checks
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
                self.assertFalse(hasattr(win.preview_page, "btn_toggle_preview"))

                # Hardware READY on Camera Preview -> starts video with 0% body tracking
                win._on_status_ready(
                    {"state": "READY", "connected": True, "firmware_cached": True},
                    {"installed": True, "is_own": True, "firmware_present": True},
                )
                self.assertTrue(
                    _pump_events_until(lambda: win._backend is not None and win.timer_preview.isActive()),
                    "Preview backend did not auto-start",
                )
                fake = created[0]
                self.assertTrue(fake.started)
                self.assertFalse(fake.body_enabled)
                self.assertEqual(fake.body_calls, [])

                # Poll one pure preview frame
                win._poll_preview_frame()
                self.assertIsNotNone(win.preview_page.canvas._qimage)
                self.assertFalse(win.preview_page.canvas.grab().isNull())

                # Enter Body Tracking tab -> activates on-demand body tracking automatically
                win.switch_page("body", animate=False)
                self.assertEqual(win.stacked_view.currentIndex(), 1)
                self.assertTrue(
                    _pump_events_until(lambda: win._body_tracking_active and fake.body_enabled),
                    "Body tracking did not activate automatically on Body Tracking tab",
                )

                # Poll frame on Body Tracking tab -> draws skeleton + silhouette + depth radar and updates telemetry pills
                win._poll_preview_frame()
                self.assertIn("Skalitz", win.body_page.pill_provider.text())
                self.assertIn("DirectML", win.body_page.pill_provider.text())
                self.assertIn("Bodies: 1", win.body_page.pill_bodies.text())
                self.assertIn("2.15 m · Stereo", win.body_page.pill_depth.text())
                self.assertTrue(win.body_page.show_depth_radar_enabled())
                self.assertIsNotNone(win.body_page.canvas._qimage)
                self.assertFalse(win.body_page.canvas.grab().isNull())

                # Direct render_body_overlay check (must NOT copy raw RGB camera pixels!)
                bright_red = np.full((200, 320, 3), (0, 0, 255), dtype=np.uint8)
                over = render_body_overlay(
                    bright_red,
                    fake.read_body_frame(),
                    fake.read_silhouette_mask(),
                    show_skeleton=True,
                    show_silhouette=True,
                    mirror=True,
                )
                self.assertEqual(over.shape, (200, 320, 3))
                # Corner background pixel must remain dark studio navy, NOT bright red from RGB
                self.assertLess(int(over[2, 2, 2]), 40)

                # Leave Body Tracking back to Camera Preview -> disables body tracking immediately (keeps video)
                win.switch_page("preview", animate=False)
                self.assertFalse(win._body_tracking_active)
                self.assertFalse(fake.body_enabled)
                self.assertIsNotNone(win._backend)

                # Switch to Camera Driver -> stops video and releases backend
                win.switch_page("driver", animate=False)
                self.assertTrue(fake.stopped)
                self.assertIsNone(win._backend)
                self.assertFalse(win.timer_preview.isActive())
            finally:
                win.close()

    def test_close_while_body_enable_in_flight_does_not_crash(self):
        import threading

        gate = threading.Event()
        entered = threading.Event()

        class _SlowBodyBackend(_FakePS4Backend):
            def enable_body_tracking(self, enabled: bool) -> bool:
                if enabled:
                    entered.set()
                    gate.wait(timeout=2.0)
                    return False
                return True

            def stop(self) -> None:
                gate.set()
                super().stop()

        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td, initial_page="body", backend_factory=lambda **kw: _SlowBodyBackend(**kw))
            win._on_status_ready(
                {"state": "READY", "connected": True, "firmware_cached": True},
                {"installed": True, "is_own": True, "firmware_present": True},
            )
            self.assertTrue(_pump_events_until(lambda: entered.is_set(), timeout_s=2.0))
            # Close window while LPSCamBodyEnable is still blocked inside enable_body_tracking(True)
            win.close()
            _APP.processEvents()
            self.assertTrue(win._is_closing)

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
