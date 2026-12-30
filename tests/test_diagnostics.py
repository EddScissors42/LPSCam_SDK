"""
Diagnostics of LPSCam Preview: check rules (pure), report privacy, stream statistics, the test session and the page.
Never opens the real camera or service: facts and backends are fakes.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lpscam_sdk import diagnostics as diag  # noqa: E402
from lpscam_sdk import usb_speed  # noqa: E402

PTS_PERIOD = 2_498_792  # ticks per frame of the real camera at 60 FPS


def good_facts(**changes) -> dict:
    facts = {
        "hardware": {"state": "READY", "firmware_cached": True},
        "driver": {"installed": True, "firmware_present": True, "status_label": "Installed (Legacy PSCam WinUSB)"},
        "usb": {"superspeed": True, "superspeed_capable": True},
        "monitor": "running",
        "service": {"service_running": True, "active_clients": 0},
        "api_version": 3,
        "service_exe": True,
        "service_version": "LPSCamService v0.3.0",
        "runtime_rc": 0,
        "runtime_text": "OK: onnxruntime 1.24.4, OrtApi v17 available.",
    }
    facts.update(changes)
    return facts


def by_key(checks) -> dict:
    return {c.key: c for c in checks}


def video_samples(n=480, *, lost_at=(), missed_at=(), pts0=0xFFFFFFFF - 5 * PTS_PERIOD):
    """60 FPS samples; `lost_at`: a camera frame the service never got; `missed_at`: a published frame not read."""
    out, seq, pts, t = [], 100, pts0, 0.0
    for i in range(n):
        gap = 1 + (i in lost_at) + (i in missed_at)
        seq += diag.SEQ_PER_FRAME * (1 + (i in missed_at))
        pts = (pts + PTS_PERIOD * gap) & 0xFFFFFFFF
        t += gap / 60.0
        out.append((seq, pts, t))
    return out


class TestQuickChecks(unittest.TestCase):
    def test_healthy_system_is_all_ok(self):
        checks = diag.quick_checks(good_facts())
        self.assertEqual({c.status for c in checks}, {diag.OK})
        self.assertEqual(diag.overall_status(checks), diag.OK)
        self.assertEqual(len({c.key for c in checks}), len(checks))

    def test_each_problem_is_named(self):
        cases = [
            ({"hardware": {"state": "DRIVER_MISSING"}, "driver": {"installed": False, "firmware_present": True}}, "driver", diag.FAIL),
            ({"hardware": {"state": "BOOTLOADER_UPLOADING"}}, "camera", diag.WARN),
            ({"driver": {"installed": True, "firmware_present": False}}, "firmware", diag.WARN),
            ({"usb": {"superspeed": False, "superspeed_capable": True}}, "usb", diag.FAIL),
            ({"usb": None}, "usb", diag.INFO),
            ({"monitor": "missing"}, "monitor", diag.FAIL),
            ({"monitor": "stopped"}, "monitor", diag.FAIL),
            ({"monitor": "unknown"}, "monitor", diag.INFO),
            ({"service": None}, "service", diag.FAIL),
            ({"api_version": None}, "dll", diag.FAIL),
            ({"api_version": 2}, "dll", diag.WARN),
            ({"service_exe": False}, "onnx", diag.FAIL),
            ({"runtime_rc": 3, "runtime_text": "ERROR: onnxruntime.dll could not be loaded"}, "onnx", diag.FAIL),
            ({"runtime_rc": None, "runtime_text": "no answer in 15 s"}, "onnx", diag.FAIL),
        ]
        for changes, key, status in cases:
            with self.subTest(changes=changes):
                check = by_key(diag.quick_checks(good_facts(**changes)))[key]
                self.assertEqual(check.status, status)
                if status == diag.FAIL and key != "onnx":
                    self.assertTrue(check.hint, "a problem must say what to do")

    def test_unplugged_camera_does_not_blame_the_service(self):
        checks = by_key(diag.quick_checks(good_facts(hardware={"state": "DISCONNECTED"}, usb=None, service=None)))
        self.assertEqual(checks["camera"].status, diag.FAIL)
        self.assertEqual(checks["service"].status, diag.INFO)
        self.assertEqual(checks["usb"].status, diag.SKIP)

    def test_problems_come_first(self):
        checks = diag.problems_first(diag.quick_checks(good_facts(api_version=2, usb={"superspeed": False})))
        self.assertEqual([c.key for c in checks[:3]], ["usb", "dll", "camera"])

    def test_failed_probes_do_not_crash(self):
        self.assertEqual(diag.overall_status(diag.quick_checks({})), diag.FAIL)


class TestStreamStatistics(unittest.TestCase):
    def test_clean_stream_with_camera_clock_wrap(self):
        v = diag.summarize_video(video_samples())
        self.assertAlmostEqual(v["fps"], 60.0, delta=0.1)
        self.assertEqual((v["lost"], v["missed"]), (0, 0))

    def test_lost_and_missed_frames_are_told_apart(self):
        v = diag.summarize_video(video_samples(lost_at={50, 90, 200}, missed_at={120, 300}))
        self.assertEqual((v["lost"], v["missed"]), (3, 2))

    def test_no_camera_clock(self):
        v = diag.summarize_video([(s, 0, t) for s, _p, t in video_samples()])
        self.assertIsNone(v["lost"])
        self.assertIsNone(diag.summarize_video([]))

    def test_inference_prefers_frames_with_a_body(self):
        rows = [(2 * i, i * 33_333, 4.0 if i % 2 else 20.0, 0 if i % 2 else 1) for i in range(60)]
        b = diag.summarize_bodies(rows)
        self.assertAlmostEqual(b["rate_hz"], 30.0, delta=0.1)
        self.assertEqual((b["inference_ms"], b["with_body"], b["max_bodies"]), (20.0, True, 1))
        empty = diag.summarize_bodies([(2 * i, i * 33_333, 0.0, 0) for i in range(60)])
        self.assertIsNone(empty["inference_ms"])
        self.assertFalse(empty["with_body"])

    def _result(self, fps=60.0, lost=0, p95=18.0, rate=30.0, ms=12.0, **kw):
        video = {"fps": fps, "target_fps": 60.0, "frames": 480, "missed": 0, "lost": lost, "interval_ms": 16.7,
                 "interval_p95_ms": p95, "seconds": 8.0}
        body = {"rate_hz": rate, "inference_ms": ms, "inference_p95_ms": ms * 1.2, "with_body": True, "max_bodies": 1}
        return diag.StreamResult(started=True, via_service=True, provider="CPU", luma=120.0,
                                 **{"video": video, "body": body, **kw})

    def test_stream_rules(self):
        self.assertEqual({c.status for c in diag.stream_checks(self._result())}, {diag.OK})
        for kw, key, status in (
            ({"fps": 50.0}, "video", diag.WARN),
            ({"fps": 30.0}, "video", diag.FAIL),
            ({"lost": 10}, "video", diag.WARN),
            ({"p95": 40.0}, "jitter", diag.WARN),
            ({"luma": 20.0}, "light", diag.WARN),
            ({"rate": 24.0}, "body", diag.WARN),
            ({"rate": 10.0}, "body", diag.FAIL),
            ({"ms": 40.0}, "body", diag.WARN),
            ({"body": None, "body_error": "Body tracking did not start."}, "body", diag.FAIL),
            ({"via_service": False}, "body", diag.SKIP),
            ({"video": None}, "video", diag.FAIL),
        ):
            with self.subTest(kw=kw):
                res = self._result(**{k: v for k, v in kw.items() if k not in ("luma", "via_service")})
                for k in ("luma", "via_service"):
                    if k in kw:
                        setattr(res, k, kw[k])
                self.assertEqual(by_key(diag.stream_checks(res))[key].status, status)
        self.assertEqual(diag.stream_checks(diag.StreamResult(cancelled=True))[0].status, diag.SKIP)
        self.assertEqual(diag.stream_checks(diag.StreamResult(error="busy"))[0].status, diag.FAIL)

    def test_cpu_is_not_a_warning(self):
        body = by_key(diag.stream_checks(self._result()))["body"]
        self.assertEqual(body.status, diag.OK)
        self.assertIn("CPU", body.detail)


class FakeBackend:
    """60 FPS camera with one body at 30 Hz, on the real clock."""

    via_service = True

    def __init__(self, *, start_ok=True, **_kw):
        self.start_ok = start_ok
        self.stopped = 0
        self.last_frame_meta = None
        self._t0 = 0.0
        self._frame = self._body = 0

    def start(self):
        self._t0 = time.perf_counter()
        return self.start_ok

    def stop(self):
        self.stopped += 1

    def enable_body_tracking(self, _on):
        return True

    def read_frame(self, only_new=False):
        n = int((time.perf_counter() - self._t0) * 60)
        if n <= self._frame:
            return None
        self._frame = n
        self.last_frame_meta = {"seq": 2 * n, "uvc_pts": (n * PTS_PERIOD) & 0xFFFFFFFF, "timestamp_us": n * 16667}
        return np.full((80, 128, 3), 90, np.uint8)

    def read_body_frame(self, only_new=False):
        n = int((time.perf_counter() - self._t0) * 30)
        if n <= self._body:
            return None
        self._body = n
        return {"seq": 2 * n, "timestamp_us": n * 33333, "inference_ms": 11.0, "bodies": [{}], "provider": "CPU"}


class TestStreamEdgeCases(unittest.TestCase):
    def test_camera_restart_is_not_a_clock_wrap(self):
        """The camera clock starts again when the service reopens the stream: only the real gap counts as lost."""
        # Clock below half, above half, and about to wrap by itself (there a short gap cannot be told apart)
        for before, gaps in ((200 * PTS_PERIOD, (0.6, 2.5)), (1100 * PTS_PERIOD, (0.6, 2.5)), (1500 * PTS_PERIOD, (2.5,))):
            for gap_s in gaps:
                with self.subTest(before=before, gap_s=gap_s):
                    first = [(2 * i, (before + i * PTS_PERIOD) & 0xFFFFFFFF, i / 60.0) for i in range(200)]
                    second = [(400 + 2 * i, (i + 3) * PTS_PERIOD, 199 / 60.0 + gap_s + i / 60.0) for i in range(200)]
                    v = diag.summarize_video(first + second)
                    self.assertEqual(v["restarts"], 1)
                    self.assertAlmostEqual(v["lost"], gap_s * 60.0 - 1, delta=1)
                    video = diag.stream_checks(diag.StreamResult(started=True, via_service=True, video=v))[0]
                    self.assertNotEqual(video.status, diag.OK)
                    self.assertIn("restarted 1x", video.detail)

    def test_slower_mode_chosen_by_another_app(self):
        class Slow(FakeBackend):
            def read_frame(self, only_new=False):
                n = int((time.perf_counter() - self._t0) * 30)
                if n <= self._frame:
                    return None
                self._frame = n
                self.last_frame_meta = {"seq": 2 * n, "uvc_pts": 2 * n * PTS_PERIOD, "timestamp_us": n * 33333, "fps": 30}
                return np.full((80, 128, 3), 90, np.uint8)

        res = diag.run_stream_test(lambda **_k: Slow(), warmup_s=0.1, measure_s=1.0)
        self.assertEqual(res.video["target_fps"], 30.0)
        self.assertGreater(res.video["fps"] / 30.0, 0.8)
        res.video["fps"] = 30.0
        video = diag.stream_checks(res)[0]
        self.assertEqual(video.status, diag.OK)
        self.assertIn("Another app", video.detail)


class TestStreamSession(unittest.TestCase):
    def test_measures_and_closes(self):
        fake = FakeBackend()
        seen = []
        res = diag.run_stream_test(lambda **_k: fake, warmup_s=0.1, measure_s=0.7, progress=lambda f, _t: seen.append(f))
        self.assertEqual(fake.stopped, 1)
        self.assertAlmostEqual(res.video["fps"], 60.0, delta=6.0)
        self.assertAlmostEqual(res.body["rate_hz"], 30.0, delta=4.0)
        self.assertAlmostEqual(res.luma, 90.0, delta=1.0)
        self.assertEqual(res.provider, "CPU")
        self.assertEqual(seen, sorted(seen))

    def test_closes_after_failure_cancel_and_exception(self):
        bad = FakeBackend(start_ok=False)
        self.assertTrue(diag.run_stream_test(lambda **_k: bad).error)
        self.assertEqual(bad.stopped, 1)

        fake, cancel = FakeBackend(), threading.Event()
        threading.Timer(0.15, cancel.set).start()
        t0 = time.perf_counter()
        self.assertTrue(diag.run_stream_test(lambda **_k: fake, cancel=cancel).cancelled)
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertEqual(fake.stopped, 1)

        broken = FakeBackend()
        broken.read_frame = mock.Mock(side_effect=OSError("gone"))
        self.assertIn("gone", diag.run_stream_test(lambda **_k: broken).error)
        self.assertEqual(broken.stopped, 1)


class TestReport(unittest.TestCase):
    def test_report_has_results_and_no_personal_data(self):
        facts = good_facts(monitor="missing")
        log = [r"loaded C:\Users\Maria Silva\AppData\x.dll",
               r"\\?\usb#vid_05a9&pid_058b&mi_00#7&1a2b3c&0&0000#{guid}",
               "host MARIA-PC user mariasilva ok"]
        env = {"USERNAME": "mariasilva", "COMPUTERNAME": "MARIA-PC"}
        with mock.patch.dict(os.environ, env):
            text = diag.build_report(facts, diag.quick_checks(facts), app_version="LPSCam SDK v9", log_lines=log)
        for secret in ("Maria", "mariasilva", "MARIA-PC", "7&1a2b3c"):
            self.assertNotIn(secret, text)
        self.assertIn("LPSCam SDK v9", text)
        self.assertIn("[FAIL] LPSCamMonitor", text)
        self.assertIn("vid_05a9&pid_058b", text)

    def test_camera_node_is_found_without_its_functions(self):
        ids = (r"USB\VID_05A9&PID_058B&MI_00\7&1", r"USB\VID_05A9&PID_0580\5&2", r"USB\VID_05A9&PID_058B\6&3")
        self.assertEqual(usb_speed._find_camera_instance(ids), ids[2])
        self.assertIsNone(usb_speed._find_camera_instance((r"USB\VID_1234&PID_058B\1",)))


class TestDiagnosticsPage(unittest.TestCase):
    def setUp(self):
        from PySide6.QtWidgets import QApplication

        self.app = QApplication.instance() or QApplication([])

    def _pump(self, predicate, timeout_s=3.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not predicate():
            self.app.processEvents()
            time.sleep(0.005)
        return bool(predicate())

    def _page(self, probe=good_facts, factory=None):
        from ui.pages import DiagnosticsPage

        page = DiagnosticsPage(probe=probe, backend_factory=factory or (lambda **_k: FakeBackend()), warmup_s=0.05, measure_s=0.4)
        self.addCleanup(page.shutdown)
        return page

    def test_opening_checks_without_the_camera(self):
        factory = mock.Mock()
        page = self._page(factory=factory)
        self.assertFalse(page.btn_copy.isEnabled())
        page.enter()
        self.assertTrue(self._pump(lambda: page.checks))
        factory.assert_not_called()
        self.assertEqual(page.pill_summary.text(), "Everything looks good")
        page.btn_copy.click()
        self.assertIn("[ OK ] USB port", self.app.clipboard().text())

    def test_full_check_and_cancel(self):
        backends = []

        def factory(**_k):
            backends.append(FakeBackend())
            return backends[-1]

        page = self._page(factory=factory)
        released = []
        page.camera_released.connect(lambda: released.append(1))
        page.btn_run.click()
        self.assertEqual(page.btn_run.text(), "Cancel")
        self.assertTrue(self._pump(lambda: any(c.key == "video" for c in page.checks)))
        self.assertEqual((backends[0].stopped, len(released), page.is_camera_busy()), (1, 1, False))
        self.assertEqual(page.btn_run.text(), "Run Full Check")

        page.measure_s = 30.0
        page.btn_run.click()
        self.assertTrue(self._pump(page.is_camera_busy))
        page.btn_run.click()
        self.assertFalse(page.is_running())
        self.assertTrue(self._pump(lambda: len(released) == 2))
        self.assertEqual(backends[1].stopped, 1)

    def test_window_hands_the_camera_over_and_back(self):
        from tests.test_sdk_ui import _FakePS4Backend
        from ui import LPSCamSDKWindow

        created = []

        def factory(**kw):
            created.append(_FakePS4Backend(**kw) if len(created) != 1 else FakeBackend())
            return created[-1]

        win = LPSCamSDKWindow(auto_poll=False, backend_factory=factory, diagnostics_probe=good_facts)
        try:
            win._on_status_ready({"state": "READY"}, {"installed": True})
            self.assertTrue(self._pump(lambda: win._backend is not None))
            win.switch_page("diagnostics", animate=False)
            self.assertTrue(created[0].stopped)
            self.assertIsNone(win._backend)
            win._on_status_ready({"state": "READY"}, {"installed": True})
            self.assertEqual(len(created), 1, "Diagnostics must not keep the camera on")

            win.diagnostics_page.measure_s = 30.0
            win.diagnostics_page.btn_run.click()
            self.assertTrue(self._pump(win.diagnostics_page.is_camera_busy))
            win.switch_page("preview", animate=False)
            self.assertTrue(self._pump(lambda: win._backend is not None))
            self.assertEqual(created[1].stopped, 1)
            self.assertIs(win._backend, created[2])

            win.switch_page("diagnostics", animate=False)
            win.diagnostics_page.btn_run.click()
            self.assertTrue(self._pump(win.diagnostics_page.is_camera_busy))
        finally:
            t0 = time.perf_counter()
            win.close()
            self.assertLess(time.perf_counter() - t0, 1.5)


if __name__ == "__main__":
    unittest.main()
