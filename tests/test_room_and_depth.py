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
from ui import orbit_view as ov  # noqa: E402
from ui import room_cloud as rc  # noqa: E402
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


class TestRoomCloud(unittest.TestCase):
    WALL = np.full((rc.CLOUD_H, rc.CLOUD_W), 3.0, np.float32)

    @staticmethod
    def _mask() -> np.ndarray:
        mask = np.zeros((240, 320), np.uint8)
        mask[60:200, 140:180] = 1
        return mask

    def test_finer_grid_measures_the_same_distance(self):
        right, left = stereo_pair(2.0)
        cloud = rc.RoomCloud()
        self.assertEqual(len(cloud.update(right, left, 0.0, None).room), 0, "one reading is not enough")
        for _ in range(3):
            pts = cloud.update(right, left, 0.0, None)
        self.assertGreater(len(pts.room), 0.6 * rc.CLOUD_W * rc.CLOUD_H)
        self.assertAlmostEqual(float(np.median(pts.room[:, 2])), 2.0, delta=0.06)

    def test_points_are_in_kinect_space(self):
        cloud = rc.RoomCloud()
        for _ in range(4):
            pts = cloud.add(self.WALL, None)
        self.assertEqual(len(pts.room), self.WALL.size)
        half_w, half_h = 640 / 815 * 3.0, 400 / 815 * 3.0
        first, last = pts.room[0], pts.room[-1]      # top left and bottom right of the raw picture
        np.testing.assert_allclose(first, (half_w, half_h, 3.0), atol=0.02)
        np.testing.assert_allclose(last, (-half_w, -half_h, 3.0), atol=0.02)
        self.assertEqual(pts.room.dtype, np.float32)

    def test_player_is_live_and_never_learned(self):
        cloud, mask = rc.RoomCloud(), self._mask()
        for _ in range(6):
            cloud.add(self.WALL, None)
        z = self.WALL.copy()
        player = cv2.resize(mask, (rc.CLOUD_W, rc.CLOUD_H), interpolation=cv2.INTER_NEAREST) > 0
        z[player] = 2.0
        z[60:70, 140:150] = 3.0                      # the wall, seen between an arm and the body
        for _ in range(20):
            pts = cloud.add(z, mask)
        np.testing.assert_allclose(pts.person[:, 2], 2.0)
        self.assertLess(len(pts.person), int(player.sum()))
        self.assertEqual(len(pts.room), self.WALL.size, "the wall behind the player is remembered")
        np.testing.assert_allclose(pts.room[:, 2], 3.0)
        self.assertEqual(len(cloud.add(self.WALL, None).person), 0)

    def test_touching_players_have_their_own_distance(self):
        z, mask = self.WALL.copy(), np.zeros((240, 320), np.uint8)
        mask[60:200, 100:140] = 1
        mask[90:200, 140:170] = 2
        big = cv2.resize(mask, (rc.CLOUD_W, rc.CLOUD_H), interpolation=cv2.INTER_NEAREST)
        z[big == 1] = 1.6
        z[big == 2] = 2.6
        person = rc.RoomCloud().add(z, mask).person[:, 2]
        self.assertEqual([int((np.abs(person - d) < 0.01).sum()) for d in (1.6, 2.6)], [int((big == n).sum()) for n in (1, 2)])

    def test_near_dots_cover_far_ones(self):
        z = self.WALL.copy()
        z[70:130, 120:200] = 1.5                     # a board in front of the wall
        cloud = rc.RoomCloud()
        for _ in range(4):
            pts = cloud.add(z, None)
        near = pts.room[:, 2] < 2.0
        colors = np.where(near, 0xFF0000FF, 0xFF00FF00).astype(np.uint32)
        scene = ov.SkeletonScene()
        scene.view.target[:] = (0.0, 0.0, 2.2)
        scene.view.orbit(-60, 0)
        both, alone = np.zeros((2, 600, 960, 4), np.uint8)
        scene._draw_points(both, pts.room, colors)
        scene._draw_points(alone, pts.room[near], colors[near])
        board = alone.any(axis=2)
        self.assertGreater(int(board.sum()), 5000)
        np.testing.assert_array_equal(both[board], alone[board])

    def test_view_follows_a_player_who_walks_far(self):
        cloud, scene = rc.RoomCloud(), ov.SkeletonScene()
        for _ in range(4):
            pts = cloud.add(self.WALL, None)

        def body(x, z):
            joints = np.zeros((25, 3), np.float32)
            joints[:] = (x, -0.1, z)
            joints[3, 1], joints[list(ov.FEET), 1] = 0.75, -1.0
            return {"slot": 0, "joints": joints, "tracking_state": np.full(25, 2), "orientations": np.zeros((25, 4))}

        scene.render([body(1.2, 4.0)], cloud=pts)
        start = scene.view.target.copy()
        for _ in range(60):
            scene.render([body(0.9, 3.8)], cloud=pts)
        np.testing.assert_array_equal(scene.view.target, start)      # small moves leave the room still
        for i in range(90):
            k = min(1.0, i / 50)
            scene.render([body(0.9 * (1 - k), 3.8 - 1.6 * k)], cloud=pts)
        self.assertLess(float(np.linalg.norm(scene.view.target - (0.0, -0.1, 2.2))), 0.12)
        at = scene.view.target.copy()
        scene.render([body(0.4, 2.2)], cloud=pts)
        np.testing.assert_array_equal(scene.view.target, at)
        scene.set_preset("side")
        scene.render([body(0.4, 2.2)], cloud=pts)
        np.testing.assert_allclose(scene.view.target, (0.4, -0.1, 2.2), atol=1e-6)

    def test_room_changes_and_is_forgotten(self):
        cloud = rc.RoomCloud()
        for _ in range(40):
            cloud.add(self.WALL, None)
        chair = self.WALL.copy()
        chair[100:150, 50:100] = 2.0
        for _ in range(25):
            pts = cloud.add(chair, None)
        self.assertAlmostEqual(float(np.sort(pts.room[:, 2])[1000]), 2.0, places=3)
        for _ in range(cloud.MAX_HITS * cloud.FORGET_EVERY):
            pts = cloud.add(np.zeros_like(self.WALL), None)
        self.assertEqual(len(pts.room), 0)

    def test_drawn_with_the_skeleton_and_kept_between_frames(self):
        cloud, scene = rc.RoomCloud(), ov.SkeletonScene()
        for _ in range(4):
            pts = cloud.add(self.WALL, None)
        plain = scene.render(())
        first = scene.render((), cloud=pts)
        self.assertGreater(int((first != plain).any(axis=2).sum()), 50_000)
        with mock.patch.object(scene, "_draw_points") as draw:
            np.testing.assert_array_equal(scene.render((), cloud=pts), first)
            draw.assert_not_called()
            scene.view.orbit(30, 0)
            scene.render((), cloud=pts)
            self.assertEqual(draw.call_count, 2)
        np.testing.assert_array_equal(ov.SkeletonScene().render(()), plain)

    def test_mirror_turns_the_room_with_the_skeleton(self):
        cloud, z = rc.RoomCloud(), np.zeros_like(self.WALL)
        z[80:120, 20:60] = 3.0                       # on the left of the raw picture = +X
        for _ in range(4):
            pts = cloud.add(z, None)
        for mirror, right_side in ((True, True), (False, False)):
            scene = ov.SkeletonScene()
            diff = (scene.render((), cloud=pts, mirror=mirror) != scene.render((), mirror=mirror)).any(axis=2)
            self.assertEqual(float(np.nonzero(diff)[1].mean()) > diff.shape[1] / 2, right_side)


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

    def test_room_points_run_only_in_the_3d_view(self):
        win, fake = self.win, self.created[0]
        page = win.body_page
        win.switch_page("body", animate=False)
        self.assertTrue(_pump_events_until(lambda: win._body_tracking_active))
        page.chk_room.setChecked(True)
        self.assertIsNone(win._depth_worker, "2D")
        page.seg_view.setCurrentIndex(1, emit=True)
        self.assertTrue(_pump_events_until(lambda: win._room_points is not None and len(win._room_points.room) > 1000, 6.0))

        def stopped():
            n = fake.reads
            _pump_events_until(lambda: False, 0.3)
            return fake.reads == n and win._room_points is None

        page.chk_room.setChecked(False)
        self.assertTrue(stopped())
        page.chk_room.setChecked(True)
        self.assertEqual(win._depth_kind, "room")
        win.switch_page("room", animate=False)
        self.assertTrue(stopped())
        win.switch_page("body", animate=False)
        self.assertEqual(win._depth_kind, "room")
        win._open_settings_page()
        self.assertTrue(stopped())
        win._close_settings_page()
        self.assertEqual(win._depth_kind, "room")
        win.stop_preview()
        self.assertTrue(stopped())

    def test_camera_button(self):
        win = self.win
        ready = ({"state": "READY"}, {"installed": True})

        def stays_off():
            win._on_status_ready(*ready)             # what the probe does every 1.2 s
            _pump_events_until(lambda: False, 0.15)
            return win._backend is None and not win._is_starting_preview

        self.assertEqual(win.btn_camera.text(), "Turn Camera Off")
        win.btn_camera.click()
        self.assertTrue(self.created[0].stopped)
        self.assertEqual(win.btn_camera.text(), "Turn Camera On")
        self.assertEqual(win.preview_page.pill_stream.text(), "Off")
        self.assertTrue(stays_off())
        self.assertEqual(win.preview_page.canvas._placeholder_title, "Camera Off")
        for page_id in ("body", "room", "diagnostics", "preview"):
            win.switch_page(page_id, animate=False)
            self.assertTrue(stays_off(), page_id)
        self.assertEqual(win.body_page.canvas._placeholder_title, "Camera Off")
        self.assertEqual(win.room_page.map._title, "Camera Off")
        win._on_retry_body()
        win.preview_page.cb_preset.setCurrentIndex(1)
        self.assertTrue(stays_off())
        self.assertEqual(len(self.created), 1)

        win.switch_page("body", animate=False)
        win.btn_camera.click()
        self.assertTrue(_pump_events_until(lambda: win._body_tracking_active))
        self.assertEqual((len(self.created), win.btn_camera.text()), (2, "Turn Camera Off"))
        win.switch_page("preview", animate=False)
        self.assertTrue(_pump_events_until(lambda: "FPS" in win.preview_page.pill_stream.text()))

    def test_camera_button_ends_a_full_check(self):
        win, page = self.win, self.win.diagnostics_page
        win.switch_page("diagnostics", animate=False)
        page.warmup_s = page.measure_s = 5.0
        page._probe = lambda: {"hardware": {"state": "READY"}}
        page.btn_run.click()
        self.assertTrue(_pump_events_until(page.is_camera_busy))
        self.assertTrue(_pump_events_until(lambda: len(self.created) == 2))
        win.btn_camera.click()
        self.assertTrue(_pump_events_until(lambda: self.created[1].stopped and not page.is_camera_busy(), 1.5))
        self.assertFalse(page.btn_run.isEnabled())
        self.assertIsNone(win._backend)
        win.btn_camera.click()
        self.assertTrue(page.btn_run.isEnabled())

    def test_no_body_data_keeps_the_message_and_forgets_the_points(self):
        from ui import main_window as mw

        win, fake = self.win, self.created[0]
        win.switch_page("body", animate=False)
        self.assertTrue(_pump_events_until(lambda: win._body_tracking_active))
        win.body_page.chk_room.setChecked(True)
        win.body_page.seg_view.setCurrentIndex(1, emit=True)
        self.assertTrue(_pump_events_until(lambda: win._room_points is not None))
        nothing = mock.Mock(return_value=None)
        with mock.patch.object(mw, "_NO_DATA_AFTER_S", 0.2), mock.patch.multiple(
                fake, read_body_frame=nothing, read_silhouette_mask=nothing):
            self.assertTrue(_pump_events_until(lambda: win._no_data_shown))
            reads = fake.reads
            _pump_events_until(lambda: False, 0.5)
            self.assertEqual(fake.reads, reads)
            self.assertTrue(win.body_page.canvas._placeholder_title)
            self.assertIsNone(win._room_points)
        self.assertTrue(_pump_events_until(lambda: win._room_points is not None))
        self.assertEqual(len(self.created), 1, "it came back by itself")

    def test_depth_view_without_pictures_starts_the_camera_again(self):
        from ui import main_window as mw
        from ui.pages.preview_page import DEPTH_INDEX

        win = self.win
        win.preview_page.seg_eye.setCurrentIndex(DEPTH_INDEX, emit=True)
        self.assertTrue(_pump_events_until(lambda: "Lenses match" in win.preview_page.pill_stream.text(), 4.0))
        with mock.patch.object(mw, "_NO_DATA_AFTER_S", 0.3), mock.patch.object(mw, "_RESTART_AFTER_S", 0.8):
            win._depth_worker._read = lambda: None
            self.assertTrue(_pump_events_until(lambda: win.preview_page.pill_stream.text() == "No picture"))
            self.assertTrue(_pump_events_until(lambda: len(self.created) == 2))
        self.assertTrue(_pump_events_until(lambda: "Lenses match" in win.preview_page.pill_stream.text(), 4.0))

    def test_camera_button_while_the_camera_is_starting(self):
        win = self.win
        win.stop_preview()
        gate = threading.Event()
        self.addCleanup(gate.set)
        entered = threading.Event()

        def start(_fake):
            entered.set()
            gate.wait(5)

        with mock.patch.object(_StereoFake, "start", start):
            win.start_preview()
            self.assertTrue(_pump_events_until(entered.is_set))
            win.btn_camera.click()
            gate.set()
            self.assertTrue(_pump_events_until(lambda: self.created[1].stopped))
        self.assertEqual(len(self.created), 2)
        self.assertIsNone(win._backend)
        self.assertEqual(win.preview_page.canvas._placeholder_title, "Camera Off")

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
