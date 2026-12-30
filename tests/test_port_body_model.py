"""
Python-vs-C++20 parity of the learned body model (`native/skalitz_cpp/body_model.hpp`).

Every scenario drives the live LegacyPSCam_Sensor code (PlayerSlotState._observe_body_cache / _build_raw_skeleton /
_stereo_arm_z_sign, UnifiedSkeletonEstimator._fit_body and .apply) and `skalitz_parity_cli.exe --feed-body_model`
with the same numbers. The executed lines of the Python functions are traced, so a scenario that stops reaching a
branch fails instead of silently comparing less.

LPSCAM_PORT_EXE overrides the executable. Skips when LegacyPSCam_Sensor is absent.
"""
from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
import unittest

from tests.test_skalitz_parity import parity_exe

ROOT_DIR = Path(__file__).resolve().parent.parent
LEGACY_SENSOR_DIR = ROOT_DIR.parent / "LegacyPSCam_Sensor"
TOL = 1e-9   # same arithmetic in doubles on both sides

BONES = ("upper_arm", "forearm", "hand", "thigh", "calf", "foot", "torso", "shoulder_width", "hip_width", "head_neck")
DT = 1.0 / 60.0
_SHARED_TOP_LEVEL = ("ui", "version")   # top-level names both repos have


@contextlib.contextmanager
def _legacy_import_scope():
    """LegacyPSCam_Sensor first on sys.path only during the import; the SDK's `ui` / `version` are put back after."""
    def shared():
        return [k for k in sys.modules if k.split(".", 1)[0] in _SHARED_TOP_LEVEL]

    saved_path = list(sys.path)
    saved = {k: sys.modules.pop(k) for k in shared()}
    sys.path.insert(0, str(LEGACY_SENSOR_DIR))
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for k in shared():
            del sys.modules[k]
        sys.modules.update(saved)


@contextlib.contextmanager
def _covering(test: unittest.TestCase, *functions, allow=()):
    """Fails `test` when a line of `functions` never runs inside the block (`allow`: substrings of excused lines)."""
    codes = {inspect.unwrap(f).__code__: set() for f in functions}

    def trace(frame, event, _arg):
        lines = codes.get(frame.f_code)
        if lines is None:
            return None
        lines.add(frame.f_lineno)

        def local(fr, ev, _a):
            if ev == "line":
                lines.add(fr.f_lineno)
            return local
        return local

    old = sys.gettrace()
    sys.settrace(trace)
    try:
        yield
    finally:
        sys.settrace(old)
    missed = []
    for code, seen in codes.items():
        source, start = inspect.getsourcelines(code)
        for line in sorted({ln for *_, ln in code.co_lines() if ln} - seen):
            text = source[line - start].strip() + "\n"
            if not any(a in text for a in allow):
                missed.append(f"{code.co_name}:{line}: {text.strip()}")
    test.assertEqual(missed, [], "Python branches never reached by this scenario")


def _pose(rng: random.Random, *, size=1.0, noise=0.0, conf=0.95, arms="a", crouch=0.0, yaw=0.0, z=2.2):
    """25-joint standing dancer in the Python Kinect frame (facing the camera: left side at -x)."""
    p = [None] * 25

    def put(i, x, y, dz):
        c, s = math.cos(yaw), math.sin(yaw)
        x, y, dz = x * size, y * size, dz * size
        p[i] = [x * c + dz * s, 1.0 + y - crouch, z - x * s + dz * c, conf]

    lean = min(1.0, crouch * 2.0)
    sh_y, sh_z = 0.50 * (1.0 - 0.3 * lean), -0.30 * lean
    put(0, 0, 0, 0); put(1, 0, sh_y / 2, sh_z / 2); put(20, 0, sh_y, sh_z)
    put(2, 0, sh_y + 0.12, sh_z); put(3, 0, sh_y + 0.24, sh_z)
    for s, sh, hip in ((-1, 4, 12), (1, 8, 16)):
        put(sh, s * 0.18, sh_y, sh_z)
        if arms == "a":
            el, wr, hd = (0.32, -0.24, 0.02), (0.45, -0.45, -0.01), (0.48, -0.53, -0.02)
        elif arms == "down":
            el, wr, hd = (0.20, -0.28, 0.0), (0.21, -0.53, -0.02), (0.21, -0.62, -0.02)
        else:   # punch: forearms at the camera
            el, wr, hd = (0.24, -0.20, -0.14), (0.25, -0.16, -0.37), (0.25, -0.15, -0.45)
        for j, (ax, ay, az) in enumerate((el, wr, hd), start=1):
            put(sh + j, s * ax, sh_y + ay, sh_z + az)
        put(hip, s * 0.11, 0, 0)
        put(hip + 1, s * 0.12, -0.43 + 0.75 * crouch, -0.03 - 0.4 * crouch)
        put(hip + 2, s * 0.12, -0.84 + crouch, 0.02)
        put(hip + 3, s * 0.13, -0.89 + crouch, -0.12)
    for i, (h, dx) in {21: (7, 0), 22: (6, 0.03), 23: (11, 0), 24: (10, -0.03)}.items():
        p[i] = [p[h][0] + dx, p[h][1] - 0.04, p[h][2], conf]
    for q in p:
        for k in range(3):
            q[k] += rng.gauss(0.0, noise) if noise else 0.0
    return p


def _norm(ankle_y=0.90):
    n = [[0.5, 0.5] for _ in range(33)]
    n[27][1] = n[28][1] = ankle_y
    return n


def _flat(rows):
    return [float(v) for r in rows for v in r]


@unittest.skipUnless((LEGACY_SENSOR_DIR / "skalitz").is_dir(), "LegacyPSCam_Sensor reference not present")
class BodyModelParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with _legacy_import_scope():
            cls.bc = importlib.import_module("skalitz.kinematics.body_cache")
            cls.se = importlib.import_module("skalitz.kinematics.skeleton_estimator")
            cls.ps = importlib.import_module("skalitz.engine.player_slot")

    def setUp(self):
        self.numbers = []     # C++ input
        self.expected = []    # one flat list per operation
        self.slot = object.__new__(self.ps.PlayerSlotState)
        self.slot.slot_index = 0
        self.slot.body_cache = self.bc.SessionBodyCache()
        self.slot._last_leg_offsets = {}
        self.slot.calibrator = SimpleNamespace(is_calibrated=False, calibration_tier="none", scale=1.0,
                                               restart_height=lambda: None)

    @property
    def cache(self):
        return self.slot.body_cache

    # ---- operations: each runs Python now and queues the same numbers for C++

    def observe(self, joints, norm=None, dt=DT):
        lms = None if norm is None else [SimpleNamespace(x=x, y=y) for x, y in norm]
        self.slot._observe_body_cache([tuple(j) for j in joints], lms, None, dt)
        self.numbers += [1, dt, norm is not None, *_flat(joints), *_flat(norm or _norm())]
        c, out = self.cache, []
        for b in BONES:
            v = c.get_bone_length(b)
            out += [-1.0 if v is None else v, c._bones[b].count]
        out += [-1.0 if v is None else v for v in (c.room_baseline_z, c.floor_y_norm)]
        self.expected.append(out + [c.a_pose_locked, c.just_locked_a_pose, c.last_switch_detected])

    def legs(self, joints, *, calibrated=False, full_body=False, scale=1.0, dt=DT):
        self.slot.calibrator = SimpleNamespace(
            is_calibrated=calibrated, calibration_tier="full_body" if full_body else "upper_body", scale=scale)
        lm_of = {4: 11, 5: 13, 6: 15, 7: 19, 8: 12, 9: 14, 10: 16, 11: 20, 12: 23, 13: 25, 14: 27, 15: 31,
                 16: 24, 17: 26, 18: 28, 19: 32}
        world = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(33)]
        vis = [SimpleNamespace(x=0.5, y=0.5, visibility=0.9, presence=1.0) for _ in range(33)]
        for k, i in lm_of.items():
            # MediaPipe world: x and y both opposite to the Kinect frame
            world[i] = SimpleNamespace(x=-joints[k][0], y=-joints[k][1], z=joints[k][2])
            vis[i] = SimpleNamespace(x=0.5, y=0.5, visibility=joints[k][3], presence=1.0)
        raw = self.slot._build_raw_skeleton(self.ps._LandmarkReader(world, vis, 1280, 800), dt)
        self.numbers += [3, calibrated, full_body, scale, dt, *_flat(joints)]
        out = [(-x, -y, z, c) for x, y, z, c in raw.raw_kinect]
        self.leg_joints = (0, 1, 20, *range(12, 20))
        self.expected.append(("legs", out, [raw.hips_visible, raw.left_leg_visible, raw.right_leg_visible]))

    def lose(self):
        """Tracking lost (Python reset_transient)."""
        self.cache.note_absence()
        self.slot._last_leg_offsets.clear()
        self.numbers.append(5)
        self.expected.append([])

    def rescale(self, ratio):
        self.cache.rescale_bones(ratio)
        self.numbers += [8, ratio]
        self.expected.append([])

    def query(self, scale, torso):
        c = self.cache
        hand = c.get_hand_length(scale=scale, in_world_units=True)
        comp = c.get_composite_height_m()
        hand = -1.0 if hand is None else hand
        self.numbers += [7, scale, torso]
        self.expected.append([hand, hand, *c.get_leg_lengths(torso, scale=scale), -1.0 if comp is None else comp])

    def queue_fit(self, p20, pp20, var20, hidden20, sigma, depths, ref, fitted20):
        """The estimator packs 20 measured joints; the C++ arrays are indexed by JointType."""
        idx = self.se._MEASURED

        def spread_out(rows, fill):
            full = [list(fill) for _ in range(25)]
            for slot, j in enumerate(idx):
                full[j] = list(rows[slot])
            return full

        hid = [0.0] * 25
        for slot, j in enumerate(idx):
            hid[j] = hidden20[slot]
        st = []
        for w in (6, 10):
            d = (depths or {}).get(w)
            st += [d is not None, d[2] if d else 0.0, d[3] if d else 0.0]
        self.numbers += [2, *_flat(spread_out(p20, (0, 0, 0))), *_flat(spread_out(pp20, (0, 0, 0))),
                         *[float((sigma or {}).get(j, 0.0)) for j in range(25)], *hid,
                         *st, ref is not None, ref or 0.0]
        self.expected.append(("fit", spread_out(fitted20, (0, 0, 0)), spread_out(var20, (0, 0, 0))))

    def check(self, tol=TOL):
        text = " ".join(repr(float(v)) for v in self.numbers)
        proc = subprocess.run([str(parity_exe()), "--feed-body_model"], input=text, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        got = json.loads(proc.stdout)["r"]
        self.assertEqual(len(got), len(self.expected))
        worst = 0.0
        for op, (g, e) in enumerate(zip(got, self.expected, strict=True)):
            if isinstance(e, tuple) and e[0] == "legs":
                g = [v for j in self.leg_joints for v in g[4 * j:4 * j + 4]] + g[100:]
                e = [v for j in self.leg_joints for v in e[1][j]] + e[2]
            elif isinstance(e, tuple):
                measured = self.se._MEASURED
                g = [v for base in (0, 75) for j in measured for v in g[base + 3 * j:base + 3 * j + 3]]
                e = [v for rows in e[1:] for j in measured for v in rows[j]]
            self.assertEqual(len(g), len(e), f"operation {op}")
            for k, (a, b) in enumerate(zip(g, e, strict=True)):
                self.assertIsNotNone(a, f"operation {op} value {k} is not finite")
                worst = max(worst, abs(a - float(b)))
                self.assertLessEqual(abs(a - float(b)), tol, f"operation {op} value {k}: C++ {a} Python {b}")
        return worst

    # ---- learning

    def test_learning_every_branch(self):
        rng = random.Random(1)
        c, est = self.bc.SessionBodyCache, self.bc._RunningBoneEstimator
        events = []
        with _covering(self, c.observe, c._check_dancer_switch, c._is_standing, c._is_in_frame, est.observe,
                       self.ps.PlayerSlotState._observe_body_cache,
                       # a list shorter than 25 joints; _is_in_frame without landmarks (never called so)
                       allow=("return\n", "return True")):
            self.assertTrue(self.cache.seed_floor_y(0.80))
            self.numbers += [6, 0.80]
            self.expected.append([True])
            for y in (0.3, 0.995):
                self.assertFalse(self.cache.seed_floor_y(y))
                self.numbers += [6, y]
                self.expected.append([False])
            for _t in range(6):                       # too few samples to lock
                self.observe(_pose(rng, noise=0.004), _norm(0.82))
            self.lose()                              # lost before the body is known: nothing to compare with
            for _t in range(14):                      # stored floor is stale
                self.observe(_pose(rng, noise=0.004), _norm(0.93))
            for _t in range(60):
                self.observe(_pose(rng, noise=0.004), _norm(0.93 + rng.gauss(0, 0.004)))
                events.append(self.cache.just_locked_a_pose)
            self.assertEqual(sum(events), 1)
            for t in range(260):                     # calm EMA, with outliers, image border and foreshortening
                kind = t % 13
                size = {3: 1.19, 4: 0.72}.get(kind, 1.0)
                n = _norm(0.93)
                if kind == 5:
                    n[15] = [0.01, 0.5]
                if kind == 6:
                    n[28] = [0.5, 0.80]
                self.observe(
                    _pose(rng, size=size, noise=0.006, arms=("a", "down", "punch")[t % 3], yaw=0.9 if kind == 7 else 0.0,
                          conf=0.5 if kind == 8 else (0.75 if kind == 9 else 0.95)), n)
            self.assertGreater(self.cache._bones["torso"].count, 200)
            for _t in range(45):                      # crouching is not another dancer
                self.observe(_pose(rng, noise=0.003, crouch=0.5, arms="down"), _norm(0.93))
            self.assertFalse(self.cache.last_switch_detected)
            self.observe(_pose(rng, size=2.0), _norm(0.93))   # out of anatomical bounds
            flat = _pose(rng)
            flat[7] = list(flat[6])                           # zero-length hand
            self.observe(flat, _norm(0.93))
            for _t in range(35):                      # smaller, but never left the picture: the same dancer
                self.observe(_pose(rng, size=0.76, noise=0.002), _norm(0.93))
                self.assertFalse(self.cache.last_switch_detected)
            for _t in range(160):                     # the learned lengths settle again
                self.observe(_pose(rng, noise=0.004), _norm(0.93))
            self.lose()
            for _t in range(35):                      # back at the same size: recognized
                self.observe(_pose(rng, noise=0.002), _norm(0.93))
            for _t in range(35):
                self.observe(_pose(rng, size=0.76, noise=0.002), _norm(0.93))
                self.assertFalse(self.cache.last_switch_detected)
            for _t in range(160):
                self.observe(_pose(rng, noise=0.004), _norm(0.93))
            self.lose()
            for _t in range(20):                      # turned away and crouched frames cool the count down
                self.observe(_pose(rng, size=0.76, noise=0.002), _norm(0.90))
            self.observe(_pose(rng, size=0.76, yaw=0.9), _norm(0.90))
            self.observe(_pose(rng, size=0.76, conf=0.75), _norm(0.90))
            self.observe(_pose(rng, crouch=0.5, arms="down"), _norm(0.90))
            self.observe(_pose(rng, size=2.0), _norm(0.90))
            switched = []
            for _t in range(40):
                self.observe(_pose(rng, size=0.76, noise=0.002), _norm(0.90), dt=1 / 30)
                switched.append(self.cache.last_switch_detected)
            self.assertEqual(sum(switched), 1)
        self.query(1.13, 0.5)
        self.check()

    def test_switch_needs_a_loss_and_bones_follow_the_scale(self):
        rng = random.Random(12)
        def frames(n, size):
            count = 0
            for _ in range(n):
                self.observe(_pose(rng, size=size, noise=0.002), _norm())
                count += self.cache.last_switch_detected
            return count
        self.lose()                                        # empty room: nobody to compare with
        self.assertEqual(frames(60, 1.0) + frames(40, 0.76), 0)
        self.cache.reset()
        self.slot._last_leg_offsets.clear()
        self.numbers.append(4)
        self.expected.append([])
        self.assertEqual(frames(10, 1.0), 0)
        self.rescale(1.04)                                 # median buffer still filling
        self.lose()                                        # lost before the body is known
        self.assertEqual(frames(60, 1.0) + frames(40, 0.76), 0)
        self.rescale(0.8)
        self.assertEqual(frames(60, 0.8), 0)
        self.lose()
        self.assertEqual(frames(45, 1.35), 1)              # an adult after a child
        self.check()

    def test_learning_random(self):
        rng = random.Random(7)
        for t in range(900):
            if t in (300, 600):
                self.cache.reset()
                self.slot._last_leg_offsets.clear()
                self.numbers.append(4)
                self.expected.append([])
            if t % 110 == 109:
                self.lose()
            j = _pose(rng, size=rng.choice((1.0, 1.0, 1.0, 0.9, 1.1)), noise=rng.choice((0.002, 0.01, 0.03)),
                      arms=rng.choice(("a", "a", "a", "down", "punch")), yaw=rng.choice((0, 0, 0.2, -0.5)),
                      crouch=rng.choice((0, 0, 0, 0.3)), z=rng.choice((2.2, 2.2, 1.0, 3.0)))
            for q in j:
                if rng.random() < 0.05:
                    q[3] = rng.random()
            self.observe(j, _norm(rng.uniform(0.75, 0.99)) if rng.random() < 0.8 else None,
                         dt=rng.choice((0.001, 1 / 60, 1 / 30, 0.3)))
            if t % 40 == 0:
                self.query(rng.uniform(0.5, 1.7), rng.uniform(0.38, 0.8))
        self.assertGreater(self.cache._bones["hand"].count, 24)
        self.check()

    def test_a_pose_needs_stillness_and_core_bones(self):
        rng = random.Random(3)
        locked_at = None
        fn = self.bc.SessionBodyCache.observe_a_pose
        with _covering(self, fn, self.bc._RunningBoneEstimator.lock_median, allow=(
                "if not kinect_joints", "self._a_pose_streak_s = 0.0", "self._a_pose_prev_wrists = None",
                "return self.a_pose_locked", "self.appearance", "elif min_upper_conf", "if frame_bgr",
                "self._appearance_reval_tick")):
            for t in range(160):
                j = _pose(rng, noise=0.001, arms="down" if t % 50 == 49 else "a")
                if t < 40 and t % 2:                       # waving wrists: not still
                    for w in (6, 7, 10, 11):
                        j[w][1] += 0.06
                if t < 90:                                 # forearm never measured: no core lock
                    j[6][3] = j[10][3] = 0.70
                self.observe(j, _norm())
                if self.cache.just_locked_a_pose:
                    locked_at = t
            self.cache.reset()                             # lowering the arms for 10 frames costs hold time
            self.numbers.append(4)
            self.expected.append([])
            for t in range(90):
                self.observe(_pose(rng, noise=0.001, arms="down" if 36 <= t < 46 else "a"), _norm())
            self.assertTrue(self.cache.a_pose_locked)
            self.cache.reset()                             # slow camera: locks on the median of 9 frames
            self.numbers.append(4)
            self.expected.append([])
            for _t in range(12):
                self.observe(_pose(rng, noise=0.003), _norm(), dt=0.2)
            self.assertTrue(self.cache.a_pose_locked)
            self.assertEqual(self.cache._bones["torso"].count, 24 + 12 - 9)
        self.assertIsNotNone(locked_at)
        self.assertGreaterEqual(locked_at, 90)
        self.check()

    # ---- body fit

    def _learn(self, rng, n=60):
        for _ in range(n):
            self.observe(_pose(rng, noise=0.003), _norm())

    def test_fit_every_branch(self):
        rng = random.Random(5)
        se = self.se.UnifiedSkeletonEstimator
        est = se()
        est._limit_arm = est._limit_knee = lambda *a, **k: None      # ported elsewhere (imm_kalman.hpp)
        seen = {"stereo": 0, "mono": 0, "clamped": 0, "short": 0, "long": 0}
        self.queue_unlearned_fit(est, rng)
        self._learn(rng)
        l_fo = self.cache.get_bone_length("forearm")
        with _covering(self, se._reconstruct_z_thrust, se._fit_bone, se._fit_body, self.ps.PlayerSlotState._stereo_arm_z_sign,
                       allow=("if l_fo is None", "return", "for hip, knee, ankle")):
            for t in range(1500):
                pose = _pose(rng, noise=rng.choice((0.0, 0.01, 0.05)), arms=rng.choice(("a", "down", "punch")))
                if t % 5 == 0:                               # forearm collapsed on the elbow, wrist behind or in front
                    for el in (5, 9):
                        for j, k in ((el + 1, 1.0), (el + 2, 1.3)):
                            pose[j][:3] = [pose[el][i] + k * v for i, v in enumerate((0.03, 0.05, rng.uniform(-0.12, 0.08)))]
                if t % 97 == 0:
                    pose[6][:3] = pose[5][:3]                # zero-length bone
                p20 = [pose[j][:3] for j in self.se._MEASURED]
                pp20 = [[10 ** rng.uniform(-6, -2) for _ in range(3)] for _ in range(20)]
                hidden = [rng.choice((0.0, 0.0, 0.0, 0.3, 0.5, 1.0)) for _ in range(20)]
                sigma = {j: rng.uniform(0.005, 0.12) for j in (5, 6, 7, 9, 10, 11) if rng.random() < 0.5}
                depths = {w: (0, 0, rng.uniform(1.6, 2.4), rng.uniform(0.3, 1.0)) for w in (6, 10) if rng.random() < 0.7}
                ref = 2.1 if rng.random() < 0.9 else None
                for el, wr in ((5, 6), (9, 10)):
                    flat = math.dist(p20[wr][:2], p20[el][:2])
                    if flat < 0.78 * l_fo and hidden[wr] < 0.5:
                        d = depths.get(wr)
                        w = 0.85 if d and ref and d[3] >= 0.55 and d[2] - ref <= -0.05 else 0.55
                        dz = p20[wr][2] - p20[el][2]
                        if w == 0.85 or dz <= -0.025:
                            seen["stereo" if w == 0.85 else "mono"] += 1
                            seen["clamped"] += (-math.sqrt(l_fo ** 2 - flat ** 2) - dz) * w < -0.18
                seen["short"] += math.dist(p20[13], p20[12]) < self.cache.get_bone_length("thigh") - 1e-3
                seen["long"] += math.dist(p20[13], p20[12]) > self.cache.get_bone_length("thigh") + 1e-3
                self._fit(est, p20, pp20, hidden, sigma, depths, ref)
        for name, n in seen.items():
            self.assertGreater(n, 20, name)
        self.check()

    def _fit(self, est, p20, pp20, hidden, sigma, depths, ref):
        var = [[pp[0] + est.BIAS_XY ** 2, pp[1] + est.BIAS_XY ** 2, pp[2] + est.BIAS_Z ** 2] for pp in pp20]
        for j, s in sigma.items():
            var[j][2] = pp20[j][2] + s ** 2
        sign = self.ps.PlayerSlotState._stereo_arm_z_sign(depths, ref)
        fitted = est._fit_body([list(p) for p in p20], var, self.cache, hidden, stereo_arm_z_sign=sign)
        self.queue_fit(p20, pp20, var, hidden, sigma, depths, ref, fitted)

    def queue_unlearned_fit(self, est, rng):
        """Nothing learned yet: the fit must not move anything."""
        p20 = [_pose(rng, arms="punch")[j][:3] for j in self.se._MEASURED]
        self._fit(est, p20, [[1e-4] * 3] * 20, [0.0] * 20, {}, {6: (0, 0, 1.6, 0.9)}, 2.1)
        self.assertEqual(self.expected[-1][1][6], p20[6])

    def test_fit_inside_the_live_estimator(self):
        """The variances, hidden weights and stereo deviations that UnifiedSkeletonEstimator.apply really produces."""
        rng = random.Random(11)
        test, rec = self, {}

        class Spy(self.se.UnifiedSkeletonEstimator):
            def _limit_arm(self, *a, **k): pass
            def _limit_knee(self, *a, **k): pass

            def _combined(self):
                out = super()._combined()
                rec["pp"] = out[2].tolist()
                return out

            def _fit_body(self, p, var, body_cache, hidden, stereo_arm_z_sign=None):
                before = [list(q) for q in p]
                fitted = super()._fit_body(p, var, body_cache, hidden, stereo_arm_z_sign=stereo_arm_z_sign)
                test.queue_fit(before, rec["pp"], var, hidden, rec["sigma"], rec["depths"], 2.2, fitted)
                rec["moved"] = max(math.dist(a, b) for a, b in zip(before, fitted, strict=True))
                return fitted

        est, moved = Spy(), 0
        for t in range(240):
            pose = _pose(rng, noise=0.006, arms="punch" if (t // 15) % 3 == 2 else "a")
            if 100 <= t < 130:
                for j in (5, 6, 7):
                    pose[j][3] = 0.2
            self.observe(pose, _norm())
            rec["sigma"] = {j: 0.02 for j in (5, 6, 7, 10)} if t % 3 else {}
            rec["depths"] = {6: (0, 0, 1.9, 0.8), 10: (0, 0, 2.15, 0.8)} if t % 2 else None
            est.apply([tuple(j) for j in pose], dt=DT, body_cache=self.cache, measured_latency_ms=40.0,
                      depth_sigma=rec["sigma"] or None,
                      stereo_arm_z_sign=self.ps.PlayerSlotState._stereo_arm_z_sign(rec["depths"], 2.2))
            moved += rec.get("moved", 0.0) > 0.01
        self.assertGreater(moved, 20)
        self.check()

    # ---- legs

    def test_legs_every_branch(self):
        rng = random.Random(9)
        P = self.ps.PlayerSlotState
        with _covering(self, P._resolve_leg, P._synthesize_hips, P._decay_vec, P._build_raw_skeleton,
                       allow=("cached = None",)):
            for t in range(700):
                if t == 350:                          # with the learned body from here on
                    self._learn(rng, 30)
                if t % 90 == 0:
                    self.slot._last_leg_offsets.clear()
                    self.numbers.append(5)
                    self.expected.append([])
                pose = _pose(rng, noise=0.02, z=0.0, yaw=math.pi if t % 11 == 0 else 0.0)
                phase = (t // 9) % 8
                if phase in (1, 2, 3):
                    for a in (14, 18) if phase != 2 else (14,):
                        pose[a][3] = pose[a + 1][3] = 0.1
                if phase in (3, 4):
                    pose[13][3] = pose[14][3] = 0.1
                if phase in (4, 5):
                    pose[12][3] = rng.choice((0.1, 0.24))
                if phase == 6:
                    pose[14][3], pose[18][3] = 0.18, 0.26
                if phase == 0:                        # implausibly long leg: shown but not remembered
                    pose[14][1] -= 0.5
                    pose[17][1] -= 0.6
                self.legs(pose, calibrated=t % 3 > 0, full_body=t % 3 == 2, scale=rng.uniform(0.6, 1.7),
                          dt=rng.choice((DT, 1 / 30, 0.4, 0.001)))
        self.check()

    # ---- robustness (no Python counterpart: Python sanitises before these stages)

    def test_non_finite_input_does_not_poison_state(self):
        rng = random.Random(2)
        self._learn(rng, 30)
        clean = [list(j) for j in _pose(rng)]
        keep = len(self.expected)
        numbers = list(self.numbers)
        for bad in (math.nan, math.inf, -math.inf):
            j = [list(q) for q in clean]
            for q in j:
                q[rng.randrange(4)] = bad
            n = [[bad, bad] for _ in range(33)]
            numbers += [1, bad, 1, *_flat(j), *_flat(n)]
            numbers += [3, 1, 1, bad, bad, *_flat(j)]
            numbers += [6, bad]
            numbers += [2, *_flat([q[:3] for q in j]), *([bad] * 75), *([bad] * 25), *([bad] * 25), 1, bad, bad, 1, bad, 0.9, 1, bad]
        numbers += [1, DT, 1, *_flat(clean), *_flat(_norm())]
        numbers += [3, 1, 0, 1.0, DT, *_flat(clean)]
        numbers += [2, *_flat([q[:3] for q in clean]), *([1e-4] * 75), *([0.0] * 50), *([0.0] * 6), 0, 0.0]
        text = " ".join(repr(float(v)) for v in numbers)
        proc = subprocess.run([str(parity_exe()), "--feed-body_model"], input=text, capture_output=True, text=True, timeout=60)
        got = json.loads(proc.stdout)["r"]
        self.assertEqual(len(got), keep + 3 * 4 + 3)
        before = got[keep - 1]
        for r in range(3):
            self.assertEqual(got[keep + 4 * r][:22], before[:22])            # bones, room and floor untouched
            self.assertNotIn(None, got[keep + 4 * r + 1])                    # completed legs stay finite
        for final in got[-3:]:
            self.assertNotIn(None, final)


if __name__ == "__main__":
    unittest.main()
