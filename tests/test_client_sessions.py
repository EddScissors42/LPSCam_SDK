"""Sessions of the Python client: service start-up, stream end, stale results, and the window around them. No camera."""
from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from lpscam_sdk import diagnostics as diag
from lpscam_sdk import frame_streamer, service_client
from lpscam_sdk.service_client import AutoPS4CameraBackend, LPSCamServiceBackend
from tests.test_diagnostics import by_key, good_facts
from tests.test_sdk_ui import _FakePS4Backend, _pump_events_until


class _Direct:
    """Stands in for PS4CameraBackend."""

    started = 0

    def __init__(self, **_kw):
        self.buf = np.zeros((4, 4, 3), np.uint8)

    def start(self) -> bool:
        type(self).started += 1
        return True

    def stop(self) -> None:
        pass

    def read_frame(self, only_new=False):
        return self.buf

    def read_stereo_frames(self, only_new=False):
        return {"left_bgr": self.buf, "right_bgr": self.buf, "seq": 1}


class TestAutoBackend(unittest.TestCase):
    def setUp(self) -> None:
        _Direct.started = 0
        p = mock.patch.object(service_client, "PS4CameraBackend", _Direct)
        # LPSCamServiceBackend uses its eye names
        _Direct._normalize_eye = staticmethod(frame_streamer.PS4CameraBackend._normalize_eye)
        p.start()
        self.addCleanup(p.stop)

    def test_waits_for_a_service_that_is_starting(self):
        """Camera just plugged in: taking it directly would lock the games (and body tracking) out."""
        answers = [False, False, True]
        cam = AutoPS4CameraBackend()
        with mock.patch.object(LPSCamServiceBackend, "start", lambda _self: answers.pop(0)), \
                mock.patch.object(AutoPS4CameraBackend, "_service_is_coming", staticmethod(lambda: True)), \
                mock.patch.object(service_client.PS4FirmwareManager, "has_valid_firmware", staticmethod(lambda: True)):
            self.assertTrue(cam.start())
        self.assertTrue(cam.via_service)
        self.assertEqual((_Direct.started, answers), (0, []))

    def test_opens_directly_without_a_service_and_gives_the_same_types(self):
        cam = AutoPS4CameraBackend()
        with mock.patch.object(LPSCamServiceBackend, "start", lambda _self: False), \
                mock.patch.object(AutoPS4CameraBackend, "_service_is_coming", staticmethod(lambda: False)):
            t0 = time.monotonic()
            self.assertTrue(cam.start())
            self.assertLess(time.monotonic() - t0, 1.0)
        self.assertFalse(cam.via_service)
        left, right = cam.read_stereo_frames()
        self.assertEqual((left.shape, right.shape), ((4, 4, 3), (4, 4, 3)))
        self.assertIsNot(cam.read_frame(), cam._active.buf)   # the caller may keep it

    def test_stop_ends_the_wait(self):
        cam = AutoPS4CameraBackend()
        with mock.patch.object(LPSCamServiceBackend, "start", lambda _self: False), \
                mock.patch.object(AutoPS4CameraBackend, "_service_is_coming", staticmethod(lambda: True)), \
                mock.patch.object(service_client.PS4FirmwareManager, "has_valid_firmware", staticmethod(lambda: True)):
            threading.Timer(0.2, cam.stop).start()
            t0 = time.monotonic()
            self.assertFalse(cam.start())
            self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(_Direct.started, 0)

    def test_old_results_are_not_repeated_for_ever(self):
        cam = LPSCamServiceBackend()
        cam._last_t["body"] = time.monotonic()
        self.assertEqual(cam._repeat("body", {"seq": 2}, 0.3), {"seq": 2})
        cam._last_t["body"] -= 1.0
        self.assertIsNone(cam._repeat("body", {"seq": 2}, 0.3))

    def test_eye_names_are_the_ones_of_the_direct_backend(self):
        for name, want in (("LEFT", "left"), ("stereo", "sbs"), ("right_eye", "right"), ("SBS", "sbs")):
            self.assertEqual(LPSCamServiceBackend(eye=name).eye, want)


class TestDirectStream(unittest.TestCase):
    def test_stream_ends_when_reconnecting_is_off(self):
        cam = frame_streamer.PS4CameraBackend(auto_reconnect=False)
        cam.usb_dev = mock.Mock(is_open=True)
        calls = []
        cam._run_single_session = lambda: calls.append(1)
        cam.running = True
        cam.thread = threading.Thread(target=cam._iso_stream_loop, daemon=True)
        cam.thread.start()
        cam.thread.join(2.0)
        self.assertFalse(cam.thread.is_alive())
        self.assertEqual(calls, [1])
        self.assertFalse(cam.running)

    def test_settings_survive_a_reconnection(self):
        cam = frame_streamer.PS4CameraBackend(anti_motion_blur=False)
        cam.usb_dev = mock.Mock()
        cam.usb_dev.open.return_value = True
        self.assertTrue(cam._open_device())
        cam.usb_dev.set_anti_motion_blur.assert_called_once_with(False)


class TestDiagnosticsTexts(unittest.TestCase):
    def test_one_cause_is_one_problem(self):
        """No driver, no firmware or no monitor: the service that cannot run because of it is not a second fault."""
        for changes in (
            {"hardware": {"state": "DRIVER_MISSING"}, "driver": {"installed": False, "firmware_present": True}, "usb": {"superspeed": False}},
            {"hardware": {"state": "BOOTLOADER_UPLOADING"}, "usb": {"superspeed": False}},
            {"monitor": "stopped"},
        ):
            checks = by_key(diag.quick_checks(good_facts(service=None, **changes)))
            self.assertEqual(checks["service"].status, diag.INFO, changes)
            self.assertIn(checks["usb"].status, (diag.INFO, diag.OK), changes)
        self.assertEqual(by_key(diag.quick_checks(good_facts(service=None)))["service"].status, diag.FAIL)

    def test_the_dll_that_games_load(self):
        for state, want in (("same", diag.OK), ("unknown", diag.OK), ("different", diag.WARN), ("missing", diag.FAIL)):
            self.assertEqual(by_key(diag.quick_checks(good_facts(system_dll=state)))["dll"].status, want)

    def test_report_hides_a_profile_with_an_apostrophe(self):
        home = r"C:\Users\Joana D'Arc"
        with mock.patch.dict(os.environ, {"USERPROFILE": home, "USERNAME": "Joana D'Arc"}):
            text = diag.sanitize(home + "\\x.log and " + home.replace("\\", "/").lower() + "/y.log")
        self.assertNotIn("arc", text.lower())
        self.assertEqual(text.count("%USERPROFILE%"), 2)


class TestWindow(unittest.TestCase):
    READY = ({"state": "READY", "connected": True, "firmware_cached": True},
             {"installed": True, "is_own": True, "firmware_present": True})

    def _window(self, td: str, factory):
        from ui import LPSCamSDKWindow

        with mock.patch.dict(os.environ, {"LPSCAM_SDK_DATA_DIR": td}):
            win = LPSCamSDKWindow(auto_poll=False, backend_factory=factory, diagnostics_probe=lambda: {})
        self.addCleanup(win.close)
        win.show()
        win._on_status_ready(*self.READY)
        self.assertTrue(_pump_events_until(lambda: win._backend is not None and win.timer_preview.isActive()))
        return win

    def test_minimized_window_does_no_work(self):
        with tempfile.TemporaryDirectory() as td:
            win = self._window(td, lambda **kw: _FakePS4Backend(**kw))
            win.switch_page("body", animate=False)
            fake = win._backend
            self.assertTrue(_pump_events_until(lambda: win._body_tracking_active))
            win.showMinimized()
            self.assertTrue(_pump_events_until(lambda: not fake.body_enabled), "body tracking still on")
            self.assertFalse(win.timer_preview.isActive())
            self.assertIs(win._backend, fake)
            win.showNormal()
            self.assertTrue(_pump_events_until(lambda: fake.body_enabled and win._body_tracking_active))
            self.assertTrue(win.timer_preview.isActive())

    def test_silent_stream_is_reported_and_opened_again(self):
        made = []

        class _Quiet(_FakePS4Backend):
            def read_frame(self, only_new=False):
                return None if self is made[0] else super().read_frame(only_new)

        def factory(**kw):
            made.append(_Quiet(**kw))
            return made[-1]

        with tempfile.TemporaryDirectory() as td:
            win = self._window(td, factory)
            win.timer_preview.stop()
            win._last_data_t = time.monotonic() - 2.5
            win._poll_preview_frame()
            self.assertEqual(win.preview_page.pill_stream.text(), "No picture")
            win._last_data_t = time.monotonic() - 6.5
            win._poll_preview_frame()
            self.assertTrue(_pump_events_until(lambda: len(made) == 2 and win._backend is made[1]))
            self.assertTrue(made[0].stopped)

    def test_refused_led_command_puts_the_switch_back(self):
        with tempfile.TemporaryDirectory() as td:
            win = self._window(td, lambda **kw: _FakePS4Backend(**kw))
            chk = win.preview_page.chk_led
            was = chk.isChecked()
            win._backend.usb_dev.set_led = lambda on: False
            chk.setChecked(not was)
            self.assertTrue(_pump_events_until(lambda: chk.isChecked() == was))


if __name__ == "__main__":
    unittest.main()
