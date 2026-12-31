"""
3D view and Inspector of the Body Tracking page, and `read_kinect_frame` (LPSCam_ReadKinectBodies in Python).
Offscreen, on made-up bodies; the contract test uses LPSCamService.exe in synthetic mode with a private IPC namespace.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import sys
import time
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from lpscam_sdk import service_client as sc  # noqa: E402
from tests.test_multi_body import _SyntheticService  # noqa: E402
from tests.test_native_service import _ensure_native_built  # noqa: E402
from tests.test_sdk_ui import _FakePS4Backend, _pump_events_until  # noqa: E402
from ui import body_inspector as bi  # noqa: E402
from ui import orbit_view as ov  # noqa: E402
from ui.kinect_look import BONE_INFERRED_BGR, BONE_TRACKED_BGR, KINECT_BONES  # noqa: E402

_APP = QApplication.instance() or QApplication([])

# Standing person, left hand up and forward (+X = the dancer's left, Z = distance, metres)
_POSE = {
    0: (0, -.05, 2.5), 1: (0, .25, 2.5), 20: (0, .5, 2.5), 2: (0, .56, 2.5), 3: (0, .72, 2.48),
    4: (.18, .47, 2.5), 5: (.33, .62, 2.35), 6: (.36, .85, 2.2), 7: (.37, .92, 2.17), 21: (.37, .99, 2.15), 22: (.33, .92, 2.15),
    8: (-.18, .47, 2.5), 9: (-.27, .22, 2.52), 10: (-.3, -.02, 2.45), 11: (-.3, -.1, 2.43), 23: (-.3, -.17, 2.42), 24: (-.26, -.1, 2.4),
    12: (.09, -.08, 2.5), 13: (.12, -.5, 2.46), 14: (.13, -.9, 2.52), 15: (.14, -.95, 2.4),
    16: (-.09, -.08, 2.5), 17: (-.12, -.5, 2.48), 18: (-.13, -.9, 2.54), 19: (-.14, -.95, 2.42),
}  # fmt: skip


def kinect_body(slot=0, dx=0.0, dz=0.0) -> dict:
    joints = np.array([_POSE[i] for i in range(25)], np.float32) + np.float32((dx, 0, dz))
    q = np.zeros((25, 4), np.float32)
    q[:, 3] = 1.0
    return {"slot": slot, "tracking_id": slot + 1, "depth_source": "Stereo", "presence_score": 0.9, "energy_raw": 1.0,
            "energy_norm": 0.4, "joints": joints, "tracking_state": np.full(25, 2, np.int32),
            "confidence": np.full(25, 0.9, np.float32), "uv": np.zeros((25, 2), np.float32), "orientations": q}


def count(img, bgr) -> int:
    return int((img == np.array(bgr, np.uint8)).all(axis=2).sum())


class TestOrbitView(unittest.TestCase):
    def test_presets(self):
        view = ov.OrbitView()
        view.target[:] = 0.0
        view.pitch = 0.0
        pts = np.array([(0, 0, 0), (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5)], float)
        px, depth = view.project(pts, 960, 600)
        np.testing.assert_allclose(px[0], (480, 300), atol=1e-6)
        self.assertGreater(px[1][0], 480)
        self.assertLess(px[2][1], 300, "up is up")
        np.testing.assert_allclose(px[3], (480, 300), atol=1e-6)
        self.assertGreater(depth[3], depth[0], "far from the camera is far in the front view")
        view.set_preset("side")
        view.pitch = 0.0
        px, _ = view.project(pts, 960, 600)
        self.assertGreater(abs(px[3][0] - 480), 80, "depth is visible from the side")
        self.assertAlmostEqual(px[1][0], 480, delta=1e-6)
        view.set_preset("top")
        px, _ = view.project(pts, 960, 600)
        self.assertGreater(abs(px[3][1] - 300), 80, "depth is vertical from the top")
        self.assertLess(abs(px[2][1] - 300), 40)

    def test_limits_and_reset(self):
        view = ov.OrbitView()
        for _ in range(100):
            view.orbit(90, 90)
            view.zoom(1)
        self.assertLessEqual(abs(view.yaw), math.pi)
        self.assertEqual((view.pitch, view.dist), (1.45, 0.8))
        view.zoom(-100)
        self.assertEqual(view.dist, 9.0)
        view.reset()
        self.assertEqual((view.yaw, view.pitch, view.dist), (*ov.PRESETS["front"], view.HOME_DIST))

    def test_near_side_follows_the_mouse(self):
        view = ov.OrbitView()
        near = view.target + np.array((0.0, 0.0, -0.5))
        before = view.project(near, 960, 600)[0][0]
        view.orbit(60, 60)
        after = view.project(near, 960, 600)[0][0]
        self.assertGreater(after[0], before[0] + 20)
        self.assertGreater(after[1], before[1] + 20)

    def test_quaternion_axes(self):
        np.testing.assert_allclose(ov.quat_axes((0, 0, 0, 1)), np.eye(3), atol=1e-12)
        h = math.sqrt(0.5)
        np.testing.assert_allclose(ov.quat_axes((0, 0, h, h)), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), atol=1e-12)
        np.testing.assert_allclose(ov.quat_axes((h, 0, 0, h)), ((1, 0, 0), (0, 0, 1), (0, -1, 0)), atol=1e-12)


class TestScene(unittest.TestCase):
    def test_states_and_bad_joints(self):
        body = kinect_body()
        img = ov.SkeletonScene().render([body])
        self.assertGreater(count(img, BONE_TRACKED_BGR), 300)
        self.assertEqual(count(img, BONE_INFERRED_BGR), 0)
        body["tracking_state"][[5, 6]] = 1
        self.assertGreater(count(ov.SkeletonScene().render([body]), BONE_INFERRED_BGR), 50)
        body["tracking_state"][:] = 0
        img = ov.SkeletonScene().render([body])
        self.assertEqual(count(img, BONE_TRACKED_BGR) + count(img, BONE_INFERRED_BGR), 0)
        body = kinect_body()
        body["joints"][:] = np.nan
        ov.SkeletonScene().render([body, kinect_body(1)])  # must not raise
        ov.SkeletonScene().render([], axes=True)

    def test_mirror_matches_the_2d_view(self):
        """The left hand (+X) is on the right half when mirrored, like a mirror and like the 2D view."""
        body = kinect_body()
        body["tracking_state"][:] = 0
        body["tracking_state"][[4, 5, 6, 7]] = 2
        for mirror, side in ((True, 1), (False, -1)):
            img = ov.SkeletonScene().render([body], mirror=mirror)
            xs = np.nonzero((img == np.array(BONE_TRACKED_BGR, np.uint8)).all(axis=2))[1]
            self.assertGreater(side * (xs.mean() - img.shape[1] / 2), 30)

    def test_axes_toggle(self):
        off, on = (ov.SkeletonScene().render([kinect_body()], axes=a) for a in (False, True))
        for color in ov.AXIS_COLORS_BGR:
            self.assertGreater(count(on, color), count(off, color) + 20)

    def test_draw_time(self):
        scene, bodies = ov.SkeletonScene(), [kinect_body(i, (i - 1.5) * 0.7) for i in range(4)]
        times = []
        for _ in range(30):
            t = time.perf_counter()
            scene.render(bodies, axes=True)
            times.append(time.perf_counter() - t)
        self.assertLess(min(times), 0.016)  # the best run: the others also measure what else the PC is doing


def body_frame(seq, ts_us, bodies=((0, 0.5, 1.5),), ms=20.0) -> dict:
    return {"seq": seq, "timestamp_us": ts_us, "inference_ms": ms,
            "bodies": [{"slot": s, "energy_norm": n, "energy_raw": r} for s, n, r in bodies]}


class TestInspector(unittest.TestCase):
    def test_sparkline_history_scale_and_gaps(self):
        line = bi.Sparkline("AI time", " ms", min_span=33.0)
        for i in range(600):
            line.add(i / 30.0, None if 550 < i < 560 else 12.0)
        self.assertLessEqual(line.points[-1][0] - line.points[0][0], bi.HISTORY_S)
        self.assertEqual(line.top(), 33.0)
        line.add(20.0, 100.0)
        self.assertAlmostEqual(line.top(), 110.0)
        self.assertEqual(line.text(math.nan), "--")
        line.resize(160, 60)
        line._hover_x = 80.0
        self.assertFalse(line.grab().isNull())
        line.clear()
        self.assertFalse(line.grab().isNull())

    def test_interval_and_rate_ignore_frames_the_window_skipped(self):
        panel = bi.BodyInspector()
        seq, ts = 10, 1_000_000
        panel.add_body_frame(body_frame(seq, ts), 0.0)
        self.assertTrue(math.isnan(panel.charts["interval_ms"].points[-1][1]))
        for i in range(1, 40):
            step = 3 if i % 5 == 0 else 1
            seq, ts = seq + 2 * step, ts + 33_333 * step
            panel.add_body_frame(body_frame(seq, ts), ts / 1e6 - 1.0)
        self.assertAlmostEqual(panel.charts["interval_ms"].points[-1][1], 33.333, places=2)
        self.assertAlmostEqual(panel.charts["rate_hz"].points[-1][1], 30.0, places=1)
        self.assertEqual(panel.charts["energy_norm"].points[-1][1], 50.0)
        panel.add_body_frame(body_frame(2, 5), 3.0)  # service restarted
        self.assertTrue(math.isnan(panel.charts["interval_ms"].points[-1][1]))

    def test_player_choice_and_table(self):
        panel = bi.BodyInspector()
        frame = {"bodies": [kinect_body(1, dx=0.5)]}
        panel.set_kinect_frame(frame, 0.0)
        self.assertEqual(panel.table.item(0, 1).text(), "--", "P1 is not there")
        panel.seg_player.setCurrentIndex(1, emit=True)
        frame["bodies"][0]["tracking_state"][6] = 1
        panel.set_kinect_frame(frame, 0.01)
        row = [panel.table.item(6, c).text() for c in range(6)]
        self.assertEqual(row, ["WristLeft", "0.86", "0.85", "2.20", "0.90", "Inferred"])
        frame["bodies"][0]["joints"][6, 0] = 9.0
        panel.set_kinect_frame(frame, 0.1)
        self.assertEqual(panel.table.item(6, 1).text(), "0.86", "5 updates per second at most")
        panel.set_kinect_frame(frame, 0.3)
        self.assertEqual(panel.table.item(6, 1).text(), "9.00")
        panel.add_body_frame(body_frame(2, 5, bodies=((0, 0.5, 1.0),)), 0.4)
        self.assertTrue(math.isnan(panel.charts["energy_raw"].points[-1][1]), "P2 has no reading")


class _KinectFake(_FakePS4Backend):
    supports_kinect_bodies = True
    kinect_reads = 0

    def read_kinect_frame(self, only_new=False):
        self.kinect_reads += 1
        return {"seq": self._frame_seq, "bodies": [kinect_body()]} if self.body_enabled else None


class TestWindow(unittest.TestCase):
    def _window(self, cls=_KinectFake):
        from ui import LPSCamSDKWindow

        made = []

        def factory(**kw):
            made.append(cls(**kw))
            return made[-1]

        win = LPSCamSDKWindow(auto_poll=False, backend_factory=factory, diagnostics_probe=lambda: {}, initial_page="body")
        self.addCleanup(win.close)
        win._on_status_ready({"state": "READY"}, {"installed": True})
        self.assertTrue(_pump_events_until(lambda: win._body_tracking_active))
        return win, made[0]

    def test_kinect_frames_only_while_needed(self):
        win, fake = self._window()
        page = win.body_page
        _pump_events_until(lambda: False, 0.15)
        self.assertEqual(fake.kinect_reads, 0)
        page.seg_view.setCurrentIndex(1, emit=True)
        self.assertTrue(_pump_events_until(lambda: "drag to turn" in page.canvas._overlay_badge))
        self.assertFalse(page.view_bar.isHidden())
        self.assertTrue(page.chk_skeleton.isHidden(), "a layer of the 2D view")
        self.assertFalse(page.chk_room.isHidden())
        self.assertFalse(page.chk_mirror.isHidden())
        page.seg_view.setCurrentIndex(0, emit=True)
        self.assertTrue(page.view_bar.isHidden())
        self.assertFalse(page.chk_skeleton.isHidden())
        self.assertTrue(page.chk_room.isHidden())
        _pump_events_until(lambda: False, 0.05)
        reads = fake.kinect_reads
        _pump_events_until(lambda: False, 0.15)
        self.assertEqual(fake.kinect_reads, reads)
        self.assertIsNone(win._last_kinect_frame)

        page.chk_inspector.setChecked(True)
        self.assertTrue(page.controls_card.isHidden())
        self.assertTrue(_pump_events_until(lambda: page.inspector.table.item(6, 5).text() == "Tracked"))
        self.assertTrue(_pump_events_until(lambda: len(page.inspector.charts["energy_norm"].points) > 3))
        page.chk_inspector.setChecked(False)
        self.assertFalse(page.controls_card.isHidden())
        win.switch_page("room", animate=False)
        reads = fake.kinect_reads
        _pump_events_until(lambda: False, 0.15)
        self.assertEqual(fake.kinect_reads, reads)

    def test_mouse(self):
        win, _fake = self._window()
        page, view = win.body_page, win.body_page.scene.view

        def mouse(kind, x, y, button=Qt.MouseButton.LeftButton):
            pos = QPointF(x, y)
            QApplication.sendEvent(page.canvas, QMouseEvent(kind, pos, page.canvas.mapToGlobal(pos), button, button,
                                                            Qt.KeyboardModifier.NoModifier))

        def drag():
            mouse(QEvent.Type.MouseButtonPress, 100, 100)
            mouse(QEvent.Type.MouseMove, 200, 130)
            mouse(QEvent.Type.MouseButtonRelease, 200, 130)

        home = (view.yaw, view.pitch, view.dist)
        drag()
        self.assertEqual((view.yaw, view.pitch, view.dist), home, "the 2D view does not turn")
        page.seg_view.setCurrentIndex(1, emit=True)
        drag()
        self.assertAlmostEqual(view.yaw, home[0] - 0.8)
        self.assertAlmostEqual(view.pitch, home[1] + 0.24)
        pos = QPointF(50, 50)
        QApplication.sendEvent(page.canvas, QWheelEvent(pos, page.canvas.mapToGlobal(pos), QPoint(), QPoint(0, 120),
                                                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                                        Qt.ScrollPhase.NoScrollPhase, False))
        self.assertAlmostEqual(view.dist, home[2] * 0.88)
        mouse(QEvent.Type.MouseButtonDblClick, 50, 50)
        self.assertEqual((view.yaw, view.pitch, view.dist), home)
        page.btn_views["side"].click()
        self.assertEqual(view.yaw, ov.PRESETS["side"][0])

    def test_view_buttons_show_keyboard_focus(self):
        win, _fake = self._window()
        win.body_page.seg_view.setCurrentIndex(1, emit=True)
        win.show()
        win.activateWindow()
        self.assertTrue(_pump_events_until(win.isActiveWindow))
        btn = win.body_page.btn_views["side"]
        win.setFocus()
        before = btn.grab().toImage()
        btn.setFocus(Qt.FocusReason.TabFocusReason)
        self.assertTrue(btn.hasFocus())
        self.assertNotEqual(btn.grab().toImage(), before)

    def test_old_dll(self):
        win, _fake = self._window(_FakePS4Backend)
        win.body_page.seg_view.setCurrentIndex(1, emit=True)
        self.assertTrue(_pump_events_until(lambda: "API v3" in win.body_page.canvas._overlay_badge))
        win.body_page.chk_inspector.setChecked(True)
        self.assertTrue(_pump_events_until(lambda: len(win.body_page.inspector.charts["energy_norm"].points) > 3))


class TestKinectFrameContract(unittest.TestCase):
    def test_struct_sizes(self):
        self.assertEqual([ctypes.sizeof(t) for t in (sc._LPSCamKinectFrame, sc._LPSCamKinectBody, sc._LPSCamKinectJoint)],
                         [7664, 1264, 32])

    @unittest.skipUnless(os.name == "nt", "Native Windows runtime tests only run on Windows")
    def test_same_frames_as_read_body_frame(self):
        with _SyntheticService(_ensure_native_built(), ["--test-synthetic-bodies=2"]) as svc:
            self.assertTrue(svc.cam.supports_kinect_bodies)
            svc.frames(5.0, until=lambda bf: bf["tracked_mask"] == 0b11)
            pairs = []
            deadline = time.monotonic() + 5.0
            while len(pairs) < 10 and time.monotonic() < deadline:
                bf = svc.cam.read_body_frame(only_new=True)
                kf = svc.cam.read_kinect_frame(only_new=True) if bf is not None else None
                if kf is not None and kf["seq"] == bf["seq"]:
                    pairs.append((bf, kf))
                time.sleep(0.003)
        self.assertEqual(len(pairs), 10, "both readers must see the same frames")
        for bf, kf in pairs:
            self.assertEqual((kf["timestamp_us"], kf["tracked_mask"], kf["provider"]),
                             (bf["timestamp_us"], bf["tracked_mask"], bf["provider"]))
            self.assertEqual([(b["slot"], b["tracking_id"]) for b in kf["bodies"]],
                             [(b["slot"], b["body_id"]) for b in bf["bodies"]])
            for kb, lb in zip(kf["bodies"], bf["bodies"], strict=True):
                self.assertAlmostEqual(kb["energy_norm"], lb["energy_norm"], places=5)
                self.assertTrue(np.isfinite(kb["joints"]).all())
                self.assertTrue(set(kb["tracking_state"].tolist()) <= {0, 1, 2})
                np.testing.assert_allclose(kb["uv"][7], lb["landmarks"][15, :2], atol=0.12)
                np.testing.assert_allclose(np.linalg.norm(kb["orientations"], axis=1)[1:], 1.0, atol=1e-3)
                # The green axis of a joint lies along the bone that ends in it
                for parent, child in ((4, 5), (8, 9), (0, 1)):
                    self.assertIn((parent, child), KINECT_BONES)
                    bone = kb["joints"][child] - kb["joints"][parent]
                    axis = ov.quat_axes(kb["orientations"][child])[1]
                    self.assertGreater(float(axis @ bone) / float(np.linalg.norm(bone)), 0.999)


if __name__ == "__main__":
    unittest.main()
