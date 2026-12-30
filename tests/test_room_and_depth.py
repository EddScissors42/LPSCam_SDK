"""
Room Setup (placement advice, map) and the Depth view of Camera Preview, on synthetic bodies and stereo pictures.
Never opens the real camera or service.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.test_sdk_ui import _FakePS4Backend, _pump_events_until  # noqa: E402
from ui import room_view as rv  # noqa: E402
from ui import stereo_view as sv  # noqa: E402

_APP = QApplication.instance() or QApplication([])


def body(z=2.8, x=0.0, *, slot=0, nose_v=0.30, ankle_v=0.90, ankle_conf=0.9, source="Stereo") -> dict:
    lm = np.zeros((33, 5), np.float32)
    lm[:, 3] = 0.95
    lm[0, 1] = nose_v
    for i in (27, 28):
        lm[i, 1], lm[i, 3] = ankle_v, ankle_conf
    return {"slot": slot, "body_id": 1, "depth_m": z, "center_x_m": x, "landmarks": lm, "depth_source": source}


class TestAdvice(unittest.TestCase):
    def test_zone_limits(self):
        for z, key in ((0.8, "too_close"), (1.79, "too_close"), (1.81, "tight"), (2.19, "tight"), (2.21, "good"),
                       (3.59, "good"), (3.61, "too_far"), (0.0, "nobody"), (float("nan"), "nobody")):
            with self.subTest(z=z):
                self.assertEqual(rv.body_advice(body(z)).key, key)

    def test_feet_side_arms(self):
        self.assertEqual(rv.body_advice(body(ankle_v=0.995)).key, "legs")
        self.assertEqual(rv.body_advice(body(ankle_conf=0.15)).key, "legs", "guessed legs are legs out of view")
        self.assertEqual(rv.body_advice(body(nose_v=0.10)).key, "arms")
        limit = rv.HALF_WIDTH_PER_M * 2.8 - rv.ARM_REACH_M
        self.assertEqual(rv.body_advice(body(x=limit - 0.02)).key, "good")
        right, left = rv.body_advice(body(x=limit + 0.02)), rv.body_advice(body(x=-limit - 0.02))
        self.assertEqual((right.key, left.key), ("side", "side"))
        self.assertIn("your right", right.text)
        self.assertIn("your left", left.text)

    def test_room_picks_the_worst_body_then_the_light(self):
        two = [body(slot=0), body(1.2, slot=1)]
        adv = rv.room_advice(two, luma=10.0)
        self.assertEqual(adv.key, "too_close:1")
        self.assertTrue(adv.text.startswith("P2: "))
        self.assertEqual(rv.room_advice([body()], luma=10.0), rv.LOW_LIGHT)
        self.assertEqual(rv.room_advice([body()], luma=120.0), rv.GOOD)
        self.assertEqual(rv.room_advice([], luma=None), rv.NOBODY)

    def test_advice_does_not_flicker(self):
        hold = rv.AdviceHold(0.5)
        close = rv.body_advice(body(1.0))
        self.assertEqual(hold.update(close, 0.0), rv.NOBODY)
        self.assertEqual(hold.update(close, 0.4), rv.NOBODY)
        self.assertEqual(hold.update(close, 0.6), close)
        for i in range(20):  # alternating: the shown advice stays
            self.assertEqual(hold.update(rv.GOOD if i % 2 else close, 0.7 + i * 0.1), close)
        closer = rv.body_advice(body(0.9))
        self.assertEqual(hold.update(closer, 3.0).text, closer.text, "same advice keeps its number fresh")

    def test_map_is_mirrored_and_in_metres(self):
        w = rv.RoomMapWidget()
        w.resize(560, 330)
        cam, two, side = w.to_screen(0, 0), w.to_screen(0, 2), w.to_screen(1, 2)
        self.assertGreater(two.y(), cam.y())
        self.assertLess(side.x(), two.x(), "right of the raw picture = left of the mirrored map")
        self.assertAlmostEqual(two.x() - side.x(), (two.y() - cam.y()) / 2.0, places=3)
        for i in range(200):
            w.set_bodies([body(2.0 + i * 0.01), body(9.0, 5.0, slot=3)], i / 30.0)
        self.assertLessEqual(len(w._trails[0]), 62)
        self.assertFalse(w.grab().isNull())
        w.set_bodies([], 100.0)
        self.assertEqual(w._trails, {})


def stereo_pair(depth_m=2.0, v_offset=0.0, seed=1):
    """Textured wall at depth_m: the left lens sees it d pixels further left and v_offset pixels lower."""
    rng = np.random.default_rng(seed)
    big = cv2.GaussianBlur(rng.integers(0, 255, (900, 1500), np.uint8), (0, 0), 3.0)
    big = cv2.normalize(big, None, 20, 235, cv2.NORM_MINMAX)
    d = sv.STEREO_FB_1280 / depth_m

    def view(dx, dy):
        m = np.float32([[1, 0, 100 + dx], [0, 1, 50 + dy]])
        return cv2.cvtColor(cv2.warpAffine(big, m, (1280, 800), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), cv2.COLOR_GRAY2BGR)

    return view(0.0, 0.0), view(d, -v_offset)  # right, left


class TestDepth(unittest.TestCase):
    def test_distance_and_vertical_offset(self):
        for depth, offset in ((1.0, 0.0), (2.0, -2.5), (3.5, 6.0)):
            with self.subTest(depth=depth):
                right, left = stereo_pair(depth, offset)
                measured = sv.vertical_offset_px(right, left)
                self.assertAlmostEqual(measured, offset, delta=0.4)
                z = sv.compute_depth(right, left, measured)
                self.assertGreater((z > 0).mean(), 0.7)
                # The matcher rounds towards whole pixels: up to 0.3 px here, 5% of the distance at 3.5 m
                fb = sv.STEREO_FB_1280 / 4.0
                self.assertAlmostEqual(fb / float(np.median(z[z > 0])), fb / depth, delta=0.3)

    def test_swapped_lenses_do_not_look_right(self):
        right, left = stereo_pair(2.0)
        self.assertIsNone(sv.vertical_offset_px(left, right))

    def test_plain_wall_is_unknown(self):
        flat = np.full((800, 1280, 3), 128, np.uint8)
        self.assertIsNone(sv.vertical_offset_px(flat, flat))
        self.assertLess((sv.compute_depth(flat, flat) > 0).mean(), 0.05)

    def test_verdict(self):
        self.assertEqual(sv.lens_verdict(1.2, 0.02, 0.6)[0], "ok")
        self.assertEqual(sv.lens_verdict(-6.0, 0.02, 0.6)[0], "warn")
        self.assertIn("Left lens", sv.lens_verdict(1.0, -0.4, 0.6)[1])
        self.assertIn("Right lens", sv.lens_verdict(1.0, 0.4, 0.6)[1])
        self.assertEqual(sv.lens_verdict(None, 0.0, 0.0)[0], "warn")

    def test_colours_and_legend(self):
        z = np.zeros((sv.GRID_H, sv.GRID_W), np.float32)
        z[:, :100], z[:, 100:200] = 0.7, 4.5
        img = sv.colorize_depth(z, sv.GRID_W, sv.GRID_H)
        self.assertGreater(int(img[5, 50, 2]), int(img[5, 50, 0]), "near is red")
        self.assertGreater(int(img[5, 150, 0]), int(img[5, 150, 2]), "far is blue")
        self.assertEqual(tuple(img[5, 250]), sv.EMPTY_BGR)
        for size in ((960, 600), (600, 960), (120, 60)):
            sv.draw_depth_legend(sv.colorize_depth(z, *size))


class _StereoFake(_FakePS4Backend):
    pair = None
    reads = 0

    def read_stereo_frames(self, only_new=False):
        self.reads += 1
        time.sleep(0.005)
        right, left = type(self).pair
        return left, right


class TestWindow(unittest.TestCase):
    def setUp(self):
        from ui import LPSCamSDKWindow

        _StereoFake.pair = stereo_pair(2.0)
        self.created = []

        def factory(**kw):
            self.created.append(_StereoFake(**kw))
            return self.created[-1]

        self.win = LPSCamSDKWindow(auto_poll=False, backend_factory=factory, diagnostics_probe=lambda: {})
        self.addCleanup(self.win.close)
        # Opening Settings asks for the state of the real camera: an unplugged one would stop the fake stream
        probe = mock.patch.object(self.win, "_probe_status_async")
        probe.start()
        self.addCleanup(probe.stop)
        self.win._on_status_ready({"state": "READY"}, {"installed": True})
        self.assertTrue(_pump_events_until(lambda: self.win._backend is not None))

    def test_room_shares_the_body_session(self):
        win, fake = self.win, self.created[0]
        win.switch_page("body", animate=False)
        self.assertTrue(_pump_events_until(lambda: win._body_tracking_active))
        win.switch_page("room", animate=False)
        self.assertTrue(win._body_tracking_active)
        self.assertTrue(_pump_events_until(lambda: "2.15 m Stereo" in win.room_page.pill_players.text()))
        self.assertTrue(_pump_events_until(lambda: win.room_page.pill_light.text() != "Light: --"))
        win.switch_page("body", animate=False)
        self.assertEqual(fake.body_calls, [True], "no restart between the two body pages")
        win.switch_page("diagnostics", animate=False)
        self.assertTrue(fake.stopped)

        win.switch_page("room", animate=False)  # straight from a stopped camera
        self.assertTrue(_pump_events_until(lambda: win._body_tracking_active))
        self.assertTrue(self.created[1].body_enabled)
        win.switch_page("preview", animate=False)
        self.assertTrue(_pump_events_until(lambda: not self.created[1].body_enabled))

    def test_room_says_what_is_going_on(self):
        win, title = self.win, lambda: self.win.room_page.map._title
        win.switch_page("diagnostics", animate=False)
        gate = threading.Event()
        self.addCleanup(gate.set)
        real_start = _StereoFake.start
        with mock.patch.object(_StereoFake, "start", lambda fake: gate.wait(5) and real_start(fake)):
            win.preview_page.seg_eye.setCurrentIndex(1, emit=True)  # Left
            win.switch_page("preview", animate=False)
            win.switch_page("room", animate=False)
            self.assertIn("Starting", title())
            win.switch_page("preview", animate=False)
            gate.set()
            self.assertTrue(_pump_events_until(lambda: win._backend is not None))
        self.assertEqual(win._backend.eye, "left", "the lens of the page that is open now")
        win._on_status_ready({"state": "DISCONNECTED"}, {})
        win.switch_page("room", animate=False)
        self.assertIn("Connect", win.room_page.map._subtitle)
        win._on_status_ready({"state": "DRIVER_MISSING"}, {})
        self.assertEqual(title(), "Camera Driver Missing")
        self.assertIn("Setup again", win.room_page.map._subtitle)
        win._on_status_ready({"state": "DISCONNECTED"}, {})
        self.assertIn("Connect", win.room_page.map._subtitle)

    def test_long_message_is_not_cut(self):
        room = rv.RoomMapWidget()
        room.resize(572, 260)
        room.set_message("Unavailable", "Make sure your PlayStation 4 Camera is plugged into a USB 3.0 port and not in use "
                         "by another application. Then close the other camera programs and try again.")
        img = room.grab().toImage()
        ink = [x for x in range(4, 568) for y in range(125, 220) if img.pixelColor(x, y).lightness() > 90]
        self.assertGreater(min(ink), 23)
        self.assertLess(max(ink), 548)

    def test_room_shows_errors(self):
        win = self.win
        self.created[0].body_succeed = False
        win.switch_page("room", animate=False)
        self.assertTrue(_pump_events_until(lambda: win.room_page.pill_state.text() == "Unavailable"))
        self.assertFalse(win.room_page.btn_retry.isHidden())
        self.created[0].body_succeed = True
        win.room_page.btn_retry.click()
        self.assertTrue(_pump_events_until(lambda: win._body_tracking_active))

    def test_depth_view_lifecycle(self):
        from ui.pages.preview_page import DEPTH_INDEX

        win, fake = self.win, self.created[0]
        page = win.preview_page
        self.assertEqual(fake.reads, 0)
        page.seg_eye.setCurrentIndex(DEPTH_INDEX, emit=True)
        self.assertEqual(fake.eye, "right")
        self.assertTrue(_pump_events_until(lambda: "Lenses match" in page.pill_stream.text(), 4.0))
        self.assertIn("DEPTH", page.canvas._overlay_badge)

        def stays_quiet():
            n = fake.reads
            _pump_events_until(lambda: False, 0.25)
            return fake.reads == n

        win._open_settings_page()
        self.assertTrue(stays_quiet())
        win._close_settings_page()
        self.assertTrue(_pump_events_until(lambda: win._depth_worker is not None))
        win.switch_page("body", animate=False)
        self.assertTrue(stays_quiet())
        win.switch_page("preview", animate=False)
        self.assertIsNotNone(win._depth_worker, "Depth is still selected")
        page.seg_eye.setCurrentIndex(0, emit=True)
        self.assertTrue(stays_quiet())
        page.seg_eye.setCurrentIndex(DEPTH_INDEX, emit=True)
        win.stop_preview()
        self.assertIsNone(win._depth_worker)
        self.assertTrue(stays_quiet())


if __name__ == "__main__":
    unittest.main()
