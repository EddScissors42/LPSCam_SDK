"""
Offscreen Qt 6 smoke & behavioral tests for LPSCam Preview UI:
- "Components" sidebar with one tab per page: Camera Preview (default), Body Tracking, Room Setup, Diagnostics
- Brand subtitle "for PlayStation©Camera" and no Dark Mode toggle in sidebar
- Instant auto-starting PreviewPage (0% AI/ONNX) and dedicated on-demand BodyPage
- "..." settings button on the version row sliding the whole window to a full-window Settings page
  (General = read-only PS4 Camera driver status, About; "<" / Esc slides back; no install / repair /
  uninstall in the UI: that is only done by LPSCam SDK Setup)
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import threading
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
        # Never reach the real PS4 Camera / LPSCamService from UI tests
        kwargs.setdefault("backend_factory", lambda **kw: _FakePS4Backend(**kw))
        kwargs.setdefault("diagnostics_probe", lambda: {})
        with mock.patch.dict(os.environ, {"LPSCAM_SDK_DATA_DIR": data_dir}):
            return LPSCamSDKWindow(**kwargs)

    def test_sidebar_components_header_and_settings_page(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QPushButton, QToolButton

        with tempfile.TemporaryDirectory() as td:
            # Fake backend: READY states below auto-start the preview, which must never open the real camera
            win = self._build_window(td, backend_factory=lambda **kw: _FakePS4Backend(**kw))
            try:
                # One page and one sidebar card per component; no Camera Driver page
                self.assertEqual(win.stacked_view.count(), 4)
                self.assertEqual(list(win._nav_cards), ["preview", "body", "room", "diagnostics"])
                self.assertEqual(win.stacked_view.currentIndex(), 0)
                self.assertEqual(win._active_page, "preview")
                self.assertEqual(win.lbl_nav_hdr.text(), "Components")
                self.assertFalse(hasattr(win, "card_driver"))
                self.assertFalse(hasattr(win, "driver_page"))

                # Subtitle & Dark Mode toggle removed
                self.assertEqual(win.lbl_brand_sub.text(), "for PlayStation©Camera")
                self.assertFalse(hasattr(win, "chk_dark_mode"))
                self.assertFalse(hasattr(win, "setup_wizard"))

                # "..." settings button shares the row with the version label
                self.assertGreaterEqual(win.sidebar_footer_row.indexOf(win.lbl_version), 0)
                self.assertGreaterEqual(win.sidebar_footer_row.indexOf(win.btn_settings_menu), 0)
                self.assertFalse(win.btn_settings_menu.icon().isNull())
                self.assertEqual(win.btn_settings_menu.toolTip(), "Settings")

                # Root stack: 0 = shell (sidebar + components), 1 = full-window Settings page
                self.assertEqual(win.root_stack.count(), 3)
                self.assertIs(win.root_stack.widget(0), win.main_shell)
                self.assertIs(win.root_stack.widget(1), win.settings_page)
                self.assertEqual(win.root_stack.currentIndex(), 0)
                self.assertTrue(win.main_shell.isAncestorOf(win.sidebar_frame))
                self.assertFalse(win.settings_page.isAncestorOf(win.sidebar_frame))
                self.assertFalse(hasattr(win, "settings_popover"))
                self.assertFalse((ROOT_DIR / "ui" / "settings_popover.py").exists())

                pop = win.settings_page
                self.assertEqual(pop.TAB_ORDER, ("general", "about"))
                self.assertEqual(pop.btn_tab_general.text().strip(), "General")
                self.assertEqual(pop.btn_tab_about.text().strip(), "About")
                self.assertEqual(pop.btn_back.toolTip(), "Back")
                self.assertIn("LPSCam SDK Setup", pop.lbl_footnote.text())
                states = [
                    (
                        {"state": "DISCONNECTED", "connected": False, "firmware_cached": False},
                        {"installed": False, "is_own": False, "firmware_present": False},
                        "Driver: Not Installed",
                        "Camera: Disconnected",
                    ),
                    (
                        {"state": "DRIVER_MISSING", "connected": True, "firmware_cached": False},
                        {"installed": False, "is_own": False, "firmware_present": False},
                        "Driver: Not Installed",
                        "Camera: Needs Driver",
                    ),
                    (
                        {"state": "BOOTLOADER_UPLOADING", "connected": True, "firmware_cached": True},
                        {"installed": True, "is_own": True, "firmware_present": True, "driver_path": td},
                        "Driver: Ready",
                        "Camera: Connected",
                    ),
                    (
                        {"state": "READY", "connected": True, "firmware_cached": True},
                        {"installed": True, "is_own": True, "firmware_present": False, "status_label": "Installed"},
                        "Driver: Ready (Firmware Pending)",
                        "Camera: Connected",
                    ),
                ]
                for hw, drv, drv_text, hw_text in states:
                    win._on_status_ready(hw, drv)
                    self.assertEqual(pop.pill_driver.text(), drv_text)
                    self.assertEqual(pop.pill_hardware.text(), hw_text)
                    if hw["state"] == "DRIVER_MISSING":
                        self.assertIn("LPSCam SDK Setup", pop.lbl_hw_subtitle.text())

                # Read-only: no install / repair / uninstall controls anywhere in the UI
                for attr in (
                    "btn_uninstall_driver",
                    "btn_repair_driver",
                    "btn_quick_install",
                    "progress_box",
                    "btn_ps4_repair",
                    "btn_ps4_uninstall",
                ):
                    self.assertFalse(hasattr(pop, attr), attr)
                    self.assertFalse(hasattr(win, attr), attr)
                forbidden = re.compile(r"install|repair|uninstall", re.IGNORECASE)
                buttons = win.findChildren(QPushButton) + win.findChildren(QToolButton)
                self.assertIn(pop.btn_refresh, buttons)
                for btn in buttons:
                    self.assertIsNone(forbidden.search(btn.text()), btn.text())
                    self.assertIsNone(forbidden.search(btn.toolTip()), btn.toolTip())

                # Clicking "..." slides the whole window to Settings > General and refreshes the status
                with mock.patch.object(win, "_probe_status_async") as probe:
                    win.btn_settings_menu.click()
                    probe.assert_called_with(use_cache=False)
                self.assertTrue(_pump_events_until(lambda: win.root_stack.currentIndex() == 1))
                self.assertTrue(win._settings_open)
                self.assertEqual(pop.active_tab, "general")
                self.assertEqual(pop.tab_stack.currentIndex(), 0)
                self.assertEqual(win._active_page, "preview")

                # Refresh button re-probes off the UI thread
                with mock.patch.object(win, "_probe_status_async") as probe:
                    pop.btn_refresh.click()
                    probe.assert_called_with(use_cache=False)

                # About tab: app name + version
                from version import VERSION_STRING

                pop.btn_tab_about.click()
                self.assertTrue(_pump_events_until(lambda: pop.tab_stack.currentIndex() == 1))
                self.assertEqual(pop.active_tab, "about")
                self.assertEqual(pop.about_header.lbl_title.text(), "LPSCam Preview")
                self.assertIn(VERSION_STRING, pop.about_header.lbl_subtitle.text())

                # Back button slides back to the shell on the same component page
                pop.btn_back.click()
                self.assertTrue(_pump_events_until(lambda: win.root_stack.currentIndex() == 0))
                self.assertFalse(win._settings_open)
                self.assertEqual(win.stacked_view.currentIndex(), 0)

                # Reopening always lands on General; Esc also goes back
                with mock.patch.object(win, "_probe_status_async"):
                    win.btn_settings_menu.click()
                self.assertTrue(_pump_events_until(lambda: win.root_stack.currentIndex() == 1))
                self.assertEqual(pop.active_tab, "general")
                QTest.keyClick(pop, Qt.Key.Key_Escape)
                self.assertTrue(_pump_events_until(lambda: win.root_stack.currentIndex() == 0))
                self.assertFalse(win._settings_open)
            finally:
                win.close()

            # Explicit initial_page="body"; the removed "driver" id falls back to Camera Preview
            win_body = self._build_window(td, initial_page="body")
            try:
                self.assertEqual(win_body.stacked_view.currentIndex(), 1)
                self.assertEqual(win_body._active_page, "body")
            finally:
                win_body.close()

            win_drv = self._build_window(td, initial_page="driver")
            try:
                self.assertEqual(win_drv.stacked_view.currentIndex(), 0)
                self.assertEqual(win_drv._active_page, "preview")
            finally:
                win_drv.close()

    def test_readout_of_several_people_fits_the_smallest_window(self):
        from PySide6.QtWidgets import QApplication

        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td, initial_page="body")
            try:
                win.resize(win.minimumSize())
                win.show()
                page = win.body_page
                for places in ((0, 1), (0, 1, 2, 3), (0, 2, 3)):
                    page.update_body_metrics({"provider": "CPU", "inference_ms": 31.4, "bodies": [
                        {"slot": s, "depth_m": 2.35 + 0.2 * s, "depth_source": "Stereo", "energy_norm": (1.0, 0.0, 0.57, 1.0)[s]} for s in places]})
                    for _ in range(3):
                        QApplication.processEvents()
                    for pill in (page.pill_bodies, page.pill_depth, page.pill_energy):
                        self.assertGreaterEqual(pill.width(), pill.sizeHint().width(), pill.text())
                # the n-th number is player n; nobody in place 2
                self.assertEqual(page.pill_bodies.text(), "Bodies: 3")
                self.assertIn(" · –", page.pill_depth.text())
                self.assertEqual(page.pill_energy.text(), "Energy: 100 · – · 57 · 100%")
                # who only watches has no skeleton: the page says so, as long as it lasts
                for n, text in ((1, "1 person watching: dance to join."), (2, "2 people watching: dance to join."), (0, "The skeleton a game gets.")):
                    page.update_body_metrics({"bodies": [], "watching": n})
                    self.assertEqual(page.lbl_sub.text(), text)
                page.update_body_metrics({"bodies": [], "watching": 2})
                page.set_active_state(False)
                self.assertEqual(page.lbl_sub.text(), "The skeleton a game gets.")
            finally:
                win.close()

    def test_ui_has_no_driver_install_calls(self):
        ui_dir = ROOT_DIR / "ui"
        self.assertFalse((ui_dir / "pages" / "driver_page.py").exists())
        banned = ("install_or_repair_driver", "uninstall_own_driver", "PS4FirmwareManager.ensure_firmware")
        for path in ui_dir.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for token in banned:
                self.assertNotIn(token, text, f"{path.relative_to(ROOT_DIR)} references {token}")

    def test_more_icon_draws_three_dots(self):
        from ui.icons import generate_more_icon_pil

        normal, hover = generate_more_icon_pil(size=(18, 18), scale=4, dark_mode=False)
        for img in (normal, hover):
            self.assertEqual(img.mode, "RGBA")
            self.assertEqual(img.size, (72, 72))
            alpha = np.array(img)[:, :, 3]
            cy = 36
            for fx in (0.22, 0.50, 0.78):
                self.assertGreater(int(alpha[cy, int(72 * fx)]), 0)
            for gap_x in (int(72 * 0.36), int(72 * 0.64)):
                self.assertEqual(int(alpha[cy, gap_x]), 0)
        self.assertNotEqual(normal.getpixel((36, 36)), hover.getpixel((36, 36)))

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
                # Corner background pixel must remain dark grey, NOT bright red from RGB
                self.assertLess(int(over[2, 2, 2]), 50)
                self.assertEqual(over[2, 2, 0], over[2, 2, 2])

                # Leave Body Tracking back to Camera Preview -> disables body tracking (off the UI thread), keeps video
                win.switch_page("preview", animate=False)
                self.assertFalse(win._body_tracking_active)
                self.assertTrue(_pump_events_until(lambda: not fake.body_enabled))
                self.assertEqual(fake.body_calls[-1], False)
                self.assertIsNotNone(win._backend)

                # Opening Settings keeps the backend alive (only frame polling pauses); Back resumes it
                with mock.patch.object(win, "_probe_status_async"):
                    win.btn_settings_menu.click()
                self.assertTrue(_pump_events_until(lambda: win.root_stack.currentIndex() == 1))
                self.assertIs(win._backend, fake)
                self.assertFalse(fake.stopped)
                self.assertFalse(win.timer_preview.isActive())
                win.settings_page.btn_back.click()
                self.assertTrue(_pump_events_until(lambda: win.root_stack.currentIndex() == 0))
                self.assertIs(win._backend, fake)
                self.assertTrue(win.timer_preview.isActive())
                self.assertEqual(win._active_page, "preview")

                # Settings opened from Body Tracking keeps body tracking up and returns to Body Tracking
                win.switch_page("body", animate=False)
                self.assertTrue(_pump_events_until(lambda: win._body_tracking_active and fake.body_enabled))
                with mock.patch.object(win, "_probe_status_async"):
                    win._open_settings_page()
                self.assertTrue(_pump_events_until(lambda: win.root_stack.currentIndex() == 1))
                self.assertTrue(win._body_tracking_active)
                self.assertTrue(fake.body_enabled)
                win._close_settings_page()
                self.assertTrue(_pump_events_until(lambda: win.root_stack.currentIndex() == 0))
                self.assertEqual(win.stacked_view.currentIndex(), 1)
                self.assertTrue(win.timer_preview.isActive())
                win.switch_page("preview", animate=False)
                self.assertTrue(_pump_events_until(lambda: not fake.body_enabled))

                # stop_preview releases the backend
                win.stop_preview()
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

    def test_preview_error_and_driver_missing_message(self):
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
                self.assertFalse(hasattr(win.preview_page, "btn_go_driver"))
                self.assertEqual(win.preview_page.pill_stream.text(), "Driver Needed")
                self.assertIn("Setup", win.preview_page.canvas._placeholder_sub)
                self.assertEqual(win._active_page, "preview")
            finally:
                win.close()

    def test_stop_during_preview_start_does_not_orphan_backend(self):
        """F8: the worker must not publish self._backend; a superseded start is released on the UI thread."""
        gate = threading.Event()
        created: list[_FakePS4Backend] = []

        class _SlowStartBackend(_FakePS4Backend):
            def start(self) -> bool:
                self.started = True
                gate.wait(timeout=2.0)
                return True

        def _factory(**kw):
            inst = (_SlowStartBackend if not created else _FakePS4Backend)(**kw)
            created.append(inst)
            return inst

        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td, backend_factory=_factory)
            try:
                win._hw_status = {"state": "READY"}
                win.start_preview()
                self.assertTrue(_pump_events_until(lambda: bool(created) and created[0].started))
                # UI thread stops while the worker is still inside backend.start()
                win.stop_preview()
                gate.set()
                self.assertTrue(_pump_events_until(lambda: created[0].stopped), "Orphaned backend was never stopped")
                self.assertIsNone(win._backend)

                # A fresh start is not blocked by a leaked backend
                win.start_preview()
                self.assertTrue(_pump_events_until(lambda: win._backend is not None and win.timer_preview.isActive()))
                self.assertIs(win._backend, created[-1])
                self.assertIsNot(win._backend, created[0])
            finally:
                gate.set()
                win.close()

    def test_body_tracking_disable_does_not_block_ui_thread(self):
        """F9: ENABLE_BODY(0) is a blocking pipe call and must run off the Qt UI thread."""
        gate = threading.Event()
        disable_entered = threading.Event()

        class _SlowDisableBackend(_FakePS4Backend):
            def enable_body_tracking(self, enabled: bool) -> bool:
                if not enabled:
                    disable_entered.set()
                    gate.wait(timeout=3.0)
                return super().enable_body_tracking(enabled)

        backends: list[_FakePS4Backend] = []

        def _factory(**kw):
            inst = _SlowDisableBackend(**kw)
            backends.append(inst)
            return inst

        with tempfile.TemporaryDirectory() as td:
            win = self._build_window(td, initial_page="body", backend_factory=_factory)
            try:
                win._on_status_ready(
                    {"state": "READY", "connected": True, "firmware_cached": True},
                    {"installed": True, "is_own": True, "firmware_present": True},
                )
                self.assertTrue(_pump_events_until(lambda: win._body_tracking_active, timeout_s=3.0))

                t0 = time.monotonic()
                win.switch_page("preview", animate=False)
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 1.0, "switch_page blocked on enable_body_tracking(False)")
                self.assertFalse(win._body_tracking_active)
                self.assertTrue(disable_entered.wait(timeout=2.0))
                gate.set()
                self.assertTrue(_pump_events_until(lambda: not backends[0].body_enabled))
                self.assertEqual(backends[0].body_calls, [True, False])
            finally:
                gate.set()
                win.close()


if __name__ == "__main__":
    unittest.main()
