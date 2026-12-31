"""
End-to-end parity of SkalitzPipelineCpp with the per-frame order of the Python PlayerSlotState, without images.

Every ported stage that needs no picture runs in both engines on the same pose stream: leg completion, hand anchor,
height scale, depth gain, camera pitch, learned body, left/right guards, IMM filter, latency prediction, body fit,
rest depth, jitter radius, coasting over a dropout and the blend back. Room placement and image stages have their own tests.
"""
from __future__ import annotations

import math
import os
import random
from types import SimpleNamespace
import unittest
from unittest import mock

from tests.test_port_root_tracker import _legacy
from tests.test_skalitz_parity import K2LM, _dancing_sequence, _run_cli, _run_cli_feed, parity_exe

DT = 1.0 / 30.0
JOINTS = range(4, 20)


def _swap_arms(p):
    for a in range(11, 23, 2):
        p[a], p[a + 1] = p[a + 1], p[a]


def _stream(n: int, seed: int, waist_up: bool = False):
    """[(tracked, dt, 33 x (x, y, z, conf))]: a dance with hidden arms and legs, a left/right flip and dropouts."""
    rng = random.Random(seed)
    out = []
    for t, pose in enumerate(_dancing_sequence(n, seed, jitter=0.003)):
        p = [list(j) for j in pose]
        for face in range(11):              # Python's head is ears + nose, the C++ filter uses the nose
            p[face] = list(p[0])
        for wrist, fingers in ((15, (17, 19, 21)), (16, (18, 20, 22))):
            for f in fingers:               # Python's hand is the palm centre: make it the index tip
                p[f] = list(p[19 if wrist == 15 else 20])
        if 60 <= t < 75:
            for j in (13, 15, 17, 19, 21):
                p[j][3] = 0.28
        if 95 <= t < 110:
            for j in (25, 27, 29, 31):
                p[j][3] = 0.10
        if waist_up:                        # hips and legs below the picture the whole time
            for j in range(23, 33):
                p[j][3] = 0.05
        if 130 <= t < 134:
            _swap_arms(p)
        c = [0.5 * (p[23][k] + p[24][k]) for k in range(3)]
        for j in p:
            for k in range(3):
                j[k] -= c[k]
        tracked = not (160 <= t < 164 or 200 <= t < 224)
        out.append((tracked, DT * rng.choice((0.9, 1.0, 1.1)), p))
    return out


def _norm(j):
    return 0.5 + 0.22 * j[0], 0.50 - 0.40 * j[1]


class TestPipelinePort(unittest.TestCase):
    def _compare(self, seed: int, latency_ms, waist_up: bool = False):
        exe = parity_exe()
        mod = _legacy("skalitz.engine.player_slot")
        if mod is None:
            self.skipTest("LegacyPSCam_Sensor not available")
        import numpy as np

        stream = _stream(300, seed, waist_up)
        nums = [len(stream), -1.0 if latency_ms is None else latency_ms]
        for tracked, dt, p in stream:
            nums += [1.0 if tracked else 0.0, dt]
            for j in p:
                nums += [*j[:3], *_norm(j), j[3]]
        frames = _run_cli_feed(exe, "--feed-pipeline", nums)["frames"]

        st = mod.PlayerSlotState(0, cfg={"camera_mode": "pscam", "ps4_velocity_lead_ms": 0.0})
        st.body_cache.estimate_monocular_room_z = lambda *_a, **_k: 2.2   # room depth is compared elsewhere
        st._estimated_end_to_end_latency_ms = lambda *_a: latency_ms      # the work time of the machine is not
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        worst, compared = 0.0, 0
        for t, ((tracked, dt, p), cpp) in enumerate(zip(stream, frames, strict=True)):
            if not tracked:
                st._dt_since_detection += dt
                # The PS4 Camera session always runs Python's multi-player coasting settings
                ok, *_ = st.person_lock.coast(dt, 1280, 800, max_ms_override=450.0, damping_override=0.70)
                self.assertEqual(bool(cpp["tracked"]), ok, f"coasting t={t}")
                if not ok:
                    st.reset_transient()
                continue
            f32 = [[float(np.float32(x)) for x in j] for j in p]
            world = [SimpleNamespace(x=j[0], y=-j[1], z=j[2]) for j in f32]
            norm = [SimpleNamespace(x=float(np.float32(_norm(j)[0])), y=float(np.float32(_norm(j)[1])), z=0.0,
                                    visibility=f[3], presence=f[3]) for j, f in zip(p, f32, strict=True)]
            dt_eff, _ = st._consume_pending_dt(dt)
            raw = st._build_raw_skeleton(mod._LandmarkReader(world, norm, 1280, 800), dt_eff)
            anchored = st._anchor_and_calibrate(raw, norm, False)
            space, _ = st._to_kinect_space(anchored, None, None, norm, 1280, 800, dt_eff, False)
            st._observe_body_cache(space, norm, image, dt_eff)
            got = st._smooth_skeleton(space, None, latency_ms, dt_eff)
            # Published through the coasting filter: 3-frame blend back after a dropout
            pixels = [(640, 400, 0.95)] * 25
            got, *_ = st.person_lock.record_valid_frame(got, pixels, None, dt=dt)
            self.assertAlmostEqual(cpp["scale"], st.calibrator.scale, delta=1e-6, msg=f"scale t={t}")
            hip = [0.5 * (got[12][k] + got[16][k]) for k in range(3)]
            w = cpp["w"]
            hip_c = [0.5 * (w[23][k] + w[24][k]) for k in range(3)]
            for j in JOINTS:
                a = [got[j][k] - hip[k] for k in range(3)]
                b = [w[K2LM[j]][k] - hip_c[k] for k in range(3)]
                b[0] = -b[0]
                d = math.dist(a, b)
                compared += 1
                worst = max(worst, d)
                self.assertLess(d, 2e-5, f"joint {j} t={t}: python {a} c++ {b}")
        self.assertGreater(compared, 4000)
        self.assertTrue(any(not f["tracked"] for f in frames), "the long dropout must expire the coasting")
        print(f"[pipeline] seed {seed} latency {latency_ms}: worst {worst:.2e} m over {compared} joints")

    def test_pose_stream_without_prediction(self):
        self._compare(3, None)

    def test_pose_stream_with_full_prediction(self):
        self._compare(7, 60.0)

    def test_waist_up_framing(self):
        self._compare(5, None, waist_up=True)

    def test_leg_depth_stage(self):
        """leg_depth (new here): deeper legs, everything above the hips untouched."""
        nums = [240, -1.0]
        for _tracked, dt, p in _stream(240, 11):
            nums += [1.0, dt]
            for j in p:
                nums += [*j[:3], *_norm(j), j[3]]
        off = _run_cli_feed(parity_exe(), "--feed-pipeline", nums)["frames"]
        with mock.patch.dict(os.environ, {"LPSCAM_FEED_LEG_DEPTH": "1"}):
            on = _run_cli_feed(parity_exe(), "--feed-pipeline", nums)["frames"]

        def depth(frames, joint, hip):
            return [f["w"][joint][2] - f["w"][hip][2] for f in frames[30:]]

        for hip, leg in ((23, (25, 27, 31)), (24, (26, 28, 32))):
            for joint in leg:
                a, b = depth(off, joint, hip), depth(on, joint, hip)
                gain = sum(x * y for x, y in zip(a, b, strict=True)) / sum(x * x for x in a)
                self.assertGreater(gain, 1.25, f"joint {joint}")     # x 2 going in, the filters after it take part back
                self.assertLess(gain, 2.05, f"joint {joint}")
        for t, (f, g) in enumerate(zip(off, on, strict=True)):
            for joint in range(25):
                self.assertLess(math.dist(f["w"][joint], g["w"][joint]), 0.02, f"joint {joint} t={t}")

    def test_arm_hold_limit_stage(self):
        """arm_hold_limit (new here) reaches the guard: an arm seen in front of the other one follows the dancer."""
        nums = [120, -1.0]
        for t, (_tracked, _dt, p) in enumerate(_stream(120, 11)):
            if t >= 30:                         # both arms to the dancer's left, the right one 0.35 m in front
                y = 0.35 + 0.15 * math.sin(4.0 * t / 30)
                for side, z, conf in ((0, 0.0, 0.95), (1, -0.35, 0.50 if t < 40 else 0.88)):
                    for joint, xyz in ((13, (0.36, 0.38, z)), (15, (0.52, y, z)), (17, (0.58, y, z)),
                                       (19, (0.60, y, z)), (21, (0.56, y, z))):
                        p[joint + side] = [*xyz, conf]
            nums += [1.0, 1 / 30]
            for j in p:
                nums += [*j[:3], *_norm(j), j[3]]
        moved = {}
        for name, env in (("off", {}), ("on", {"LPSCAM_FEED_ARM_HOLD_LIMIT": "1"})):
            with mock.patch.dict(os.environ, env):
                frames = _run_cli_feed(parity_exe(), "--feed-pipeline", nums)["frames"][60:]
            y = [f["w"][16][1] - f["w"][12][1] for f in frames]
            moved[name] = max(y) - min(y)
        self.assertGreater(moved["on"], 0.15, moved)
        self.assertLess(moved["off"], 0.5 * moved["on"], moved)

    def test_live_path(self):
        """What the parity stream cannot see (native/skalitz_cpp/parity/pipeline_checks.hpp)."""
        r = _run_cli(parity_exe(), "--test-pipeline-live")
        # The energy meter counts what a game gets as Tracked: held through a blur, never the completed legs
        self.assertGreater(r["energy_clean"], 0.5)
        self.assertAlmostEqual(r["energy_dips"] / r["energy_clean"], 1.0, delta=0.08)
        self.assertEqual(r["energy_hidden_legs"], 0.0)
        self.assertGreater(r["energy_their_arms"], 0.5)
        # Nothing matches in the stereo pair: the depth still follows the dancer
        self.assertLess(r["flat_depth_rel_err"], 0.12)      # the backend's first estimate is 8 % off
        # Stereo lost on the way from 1.6 m to 2.6 m: followed by apparent size, no jump, and stereo takes over again
        self.assertAlmostEqual(r["stereo"][0], 1.6, delta=0.03)
        self.assertAlmostEqual(r["stereo"][1], 0.5, delta=0.02)
        self.assertAlmostEqual(r["lost"][0], 2.6, delta=0.15)
        self.assertAlmostEqual(r["lost"][1], 0.5, delta=0.04)
        self.assertAlmostEqual(r["back"], 2.6, delta=0.10)
        self.assertEqual(r["back_source"], 2)
        self.assertLess(r["max_step"], 0.12)
        # Waist-up: calibrated as upper body, completed joints Inferred, the tracker keeps the network's confidence
        self.assertEqual(r["waist_tier"], 3)
        self.assertTrue(all(0.10 <= c < 0.30 for c in r["waist_conf"]), r["waist_conf"])
        self.assertTrue(all(c < 0.10 for c in r["waist_raw"]), r["waist_raw"])
        self.assertTrue(all(0.10 <= c < 0.30 for c in r["waist_coast"]), r["waist_coast"])
        self.assertEqual(r["flip_swaps"], 4)
        self.assertLess(r["flip_2d_dev"], 0.003)
        self.assertAlmostEqual(*r["child_scale"], delta=0.02)
        self.assertLess(r["stale_blend_m"], 0.01)
        self.assertEqual(r["nan_bad"], 0)


if __name__ == "__main__":
    unittest.main()
