"""
Parity of native/skalitz_cpp/root_tracker.hpp with the Python room placement
(PlayerSlotState._to_kinect_space room depth, SessionBodyCache floor level, PlayerSlotState._place_in_room).

Runs `skalitz_parity_cli.exe --feed-root_tracker` (or the exe in LPSCAM_PORT_EXE) and compares every frame with the
live Python objects. The camera-space level and the per-joint hip offsets exist only in C++ and are checked as
invariants on a synthetic dancer.
"""
from __future__ import annotations

import contextlib
import importlib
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
W, H = 1280, 800
FB = 65.53                                  # SkeletonCalibrator.stereo_fb default
SLOTS = (3, 0, 1, 20, 4, 8, 12, 16)         # RoomDepthTrackerCpp::Slot order as Kinect joints
LMS = (11, 12, 23, 24, 27, 28)
FOCAL = 815.0
_SHARED = {"sensor", "ui", "version", "webapp", "pose_backends"}


@contextlib.contextmanager
def _legacy_scope():
    """LegacyPSCam_Sensor first on sys.path during the import only; same-named SDK modules are put back after."""
    path = list(sys.path)
    saved = {k: v for k, v in sys.modules.items() if k.split(".", 1)[0] in _SHARED}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(LEGACY_SENSOR_DIR))
    try:
        yield
    finally:
        sys.path[:] = path
        for k in [k for k in sys.modules if k.split(".", 1)[0] in _SHARED]:
            del sys.modules[k]
        sys.modules.update(saved)


def _legacy(name: str):
    if not (LEGACY_SENSOR_DIR / "skalitz").is_dir():
        return None
    with _legacy_scope():
        return importlib.import_module(name)


def frame(t, dt, *, op=0, pair=True, depths=None, offsets=None, lms=None, world=None):
    """depths: {kinect joint: (z, conf)}; lms: {landmark: (x, y, vis)}; world: {landmark: (x, y, z)}."""
    return SimpleNamespace(op=op, t=t, dt=dt, pair=pair, depths=depths or {}, offsets=offsets or {}, lms=lms or {},
                           world=world or {})


def body(cx=0.5, hip_y=0.55, torso=0.20, leg=0.34, sh_w=0.10, vis=0.95, hip_vis=None, sh_vis=None, ank_vis=None,
         ank_dy=(0.0, 0.0), hip_dy=0.0):
    hv = vis if hip_vis is None else hip_vis
    sv = vis if sh_vis is None else sh_vis
    av = vis if ank_vis is None else ank_vis
    sy, ay = hip_y - torso, hip_y + leg
    return {
        11: (cx + sh_w / 2, sy, sv), 12: (cx - sh_w / 2, sy + 0.004, sv),
        23: (cx + sh_w / 3, hip_y + hip_dy, hv), 24: (cx - sh_w / 3, hip_y - hip_dy, hv),
        27: (cx + sh_w / 3, ay + ank_dy[0], av), 28: (cx - sh_w / 3, ay + ank_dy[1], av),
    }


def run_cpp(exe: Path, frames, fixed_level: bool = True, metric_x: bool = False) -> list:
    out = [float(fixed_level), float(metric_x), W, H, FB, len(frames)]
    for f in frames:
        out += [f.op, f.t, f.dt, float(f.pair)]
        for j in SLOTS:
            z, c = f.depths.get(j, (0.0, 0.0))
            out += [float(j in f.depths), z, c, f.offsets.get(j, 0.0)]
        for j in LMS:
            x, y, v = f.lms.get(j, (0.0, 0.0, 0.0))
            out += [x, y, v, v]
        for j in (0, 11, 12, 23, 24):
            out += list(f.world.get(j, (0.0, 0.0, 0.0)))
    proc = subprocess.run([str(exe), "--feed-root_tracker"], input=" ".join(repr(float(v)) for v in out),
                          capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"--feed-root_tracker failed (rc={proc.returncode}): {proc.stderr}")
    rows = json.loads(proc.stdout)["frames"]
    keys = ("x", "y", "z", "raw_x", "raw_y", "raw_z", "dy", "airborne", "stereo", "floor", "vel", "ax", "ay", "az")
    return [SimpleNamespace(**dict(zip(keys, r, strict=True))) for r in rows]


class _PythonReference:
    """Drives the real PlayerSlotState methods, in run_detection order, on the parts that move the root."""

    def __init__(self):
        self.calib_mod = _legacy("skalitz.kinematics.calibration")
        slot_mod = _legacy("skalitz.engine.player_slot")
        cfg = {
            "camera_mode": "pscam", "baseline_z_m": 2.2, "hip_height_m": 1.0, "depth_gain": 0.78,
            "root_sway_filter_enabled": True, "ballistic_jump_physics": True, "camera_x_slot_tracking": True,
            "camera_x_reverse_for_coach_selection": True, "camera_x_range_m": 2.2, "camera_x_deadzone": 0.025,
            "coach_assist_enabled": False, "coach_assist_max_m": 1.20, "slot_snap_enabled": False,
            "small_space_assist_enabled": False, "room_memory_enabled": True, "room_calibration_cache": {},
        }
        self.slot = slot_mod.PlayerSlotState(0, cfg=cfg)
        self.hits: dict = {}

    def _hit(self, name, cond=True):
        self.hits[name] = self.hits.get(name, 0) + int(bool(cond))

    @staticmethod
    def _skeleton(ank_conf):
        # MediaPipe frame (y down), hips at the origin
        pts = {0: (0, 0, 0), 1: (0, -0.26, 0), 2: (0, -0.56, 0), 3: (0, -0.68, 0), 20: (0, -0.5, 0)}
        for s, b in ((1, 4), (-1, 8)):
            pts.update({b: (s * .18, -.5, 0), b + 1: (s * .22, -.24, 0), b + 2: (s * .24, 0, 0), b + 3: (s * .24, .08, 0)})
        for s, b in ((1, 12), (-1, 16)):
            pts.update({b: (s * .1, 0, 0), b + 1: (s * .1, .42, 0), b + 2: (s * .1, .84, 0), b + 3: (s * .1, .88, -.12)})
        pts.update({21: pts[7], 22: pts[7], 23: pts[11], 24: pts[11]})
        conf = dict.fromkeys(range(25), 0.95) | {14: ank_conf, 18: ank_conf}
        return [(*map(float, pts[j]), conf[j]) for j in range(25)]

    def run(self, frames):
        slot, out = self.slot, []
        clock = SimpleNamespace(t=0.0)
        saved = self.calib_mod.time
        self.calib_mod.time = SimpleNamespace(perf_counter=lambda: clock.t)
        last = None
        try:
            for f in frames:
                clock.t = f.t
                if f.op:
                    slot.reset_transient() if f.op == 1 else slot.reset()
                    out.append(None)
                    last = f.op
                    continue
                norm = [SimpleNamespace(x=0.5, y=0.5, visibility=0.0, presence=0.0) for _ in range(33)]
                for j, (x, y, v) in f.lms.items():
                    norm[j] = SimpleNamespace(x=x, y=y, visibility=v, presence=v)
                depths = {j: (0.0, 0.0, z, c) for j, (z, c) in f.depths.items()} if f.pair else None
                dt = f.dt if f.dt > 0 else None
                y, x, cal = slot.camera_y_tracker, slot.camera_x_tracker, slot.calibrator
                pre_z, pre_off, pre_prev = cal.stereo_baseline_z, y.offset, y._prev_target
                pre_hist = len(cal._room_z_hist)

                ks, _ = slot._to_kinect_space(self._skeleton(f.lms[27][2]), depths, None, norm, W, H, dt, False)
                slot.body_cache.observe(ks, norm)
                placed = slot._place_in_room(ks, norm, W, H, dt)

                used = f.pair and any(c >= 0.55 and 0.8 <= z <= 4.5 for z, c in f.depths.values())
                hv, sv = f.lms[23][2], f.lms[11][2]
                self._hit("stereo_used", used)
                self._hit("stereo_held", not used and pre_z is not None)
                self._hit("stereo_first", used and pre_z is None)
                self._hit("mono_depth", not f.pair and pre_z is None and slot.body_cache._mono_z_ema is not None)
                self._hit("pair_but_no_match", f.pair and not used and pre_z is None)
                self._hit("hist_full", pre_hist == 5)
                self._hit("airborne", y._was_airborne)
                self._hit("standing_still", y._still_s >= y.STILL_STAND_S)
                self._hit("rising", pre_off < -0.22 and dt and (y._prev_target - pre_prev) / dt > 0.65 and not y._was_airborne)
                self._hit("squat", y.offset < -0.25)
                self._hit("hips_hidden_y", hv < 0.30 <= sv and y.valid)
                self._hit("hips_hidden_x", hv < 0.25)
                self._hit("shoulders_hidden", sv < 0.30)
                self._hit("x_clamped", abs(x._prev_target) >= 1.1999)
                self._hit("x_deadzone", x._prev_target == 0.0)
                self._hit("sway_gap", dt and dt > 0.25)
                self._hit("dt_unknown", dt is None)
                self._hit("depth_clamped", cal.stereo_baseline_z in (1.05, 3.40))
                self._hit("reacquired_kept", last == 1 and y._prev_target < -0.2)
                self._hit("reacquired_relearned", last == 1 and y.valid and y._prev_target == 0.0)
                raw = slot.root_sway._raw
                out.append(SimpleNamespace(
                    x=-placed[0][0], y=placed[0][1], z=placed[0][2], raw_x=-raw[0], raw_y=raw[1], raw_z=raw[2],
                    dy=y.offset, airborne=int(y._was_airborne), stereo=int(used),
                    floor=-1.0 if slot.body_cache.floor_y_norm is None else slot.body_cache.floor_y_norm,
                    vel=cal._room_vel,
                ))
                last = f.op
        finally:
            self.calib_mod.time = saved
        return out


def scripted_sequence():
    rng = random.Random(7)
    fr: list = []
    st = SimpleNamespace(t=100.0)

    def torso(z, conf=0.8, only=SLOTS, noise=0.01):
        return {j: (z + rng.gauss(0, noise), min(1.0, conf + rng.uniform(-0.1, 0.1))) for j in only}

    def go(n, make, fps=60.0):
        for i in range(n):
            dt = 1.0 / fps
            st.t += dt
            kw = make(i, i / max(1, n - 1))
            fr.append(frame(st.t, kw.pop("dt", dt), **kw))

    # no stereo pair yet: apparent-size depth, walking back and forth, then a bow (torso shorter, shoulders not)
    go(40, lambda i, u: dict(pair=False, lms=body()))
    go(60, lambda i, u: dict(pair=False, lms=body(torso=0.20 - 0.05 * math.sin(math.pi * u), sh_w=0.10 - 0.025 * math.sin(math.pi * u))))
    go(30, lambda i, u: dict(pair=False, lms=body(torso=0.10)))
    go(10, lambda i, u: dict(pair=False, lms=body(hip_vis=0.2)))
    # a pair without one usable match: configured distance
    go(5, lambda i, u: dict(depths={4: (2.0, 0.4)}, lms=body()))
    # stereo standing, then a wall / arm outlier on some joints and whole-frame spikes
    go(60, lambda i, u: dict(depths=torso(2.1), lms=body()))
    go(40, lambda i, u: dict(depths=torso(2.1) | {8: (3.4, 0.9)} | ({3: (1.3, 0.95)} if i % 3 else {}), lms=body()))
    go(20, lambda i, u: dict(depths=torso(3.9 if i in (5, 6, 7, 8) else 2.1), lms=body()))
    # walk forward to the clamp, hold without matches, then back beyond the far clamp
    go(90, lambda i, u: dict(depths=torso(2.1 - 1.25 * u), lms=body()))
    go(20, lambda i, u: dict(depths={}, lms=body()))
    go(120, lambda i, u: dict(depths=torso(0.9 + 3.3 * u, only=(3, 4, 12)), lms=body()))
    go(60, lambda i, u: dict(depths=torso(2.2), lms=body()))
    # squat and fast rise (30 FPS and 60 FPS)
    for fps in (60.0, 30.0):
        go(int(fps / 2), lambda i, u: dict(depths=torso(2.2), lms=body(hip_y=0.55 + 0.20 * u, leg=0.34 - 0.20 * u)), fps)
        go(int(fps / 2), lambda i, u: dict(depths=torso(2.2), lms=body(hip_y=0.75, leg=0.14)), fps)
        go(int(fps / 6), lambda i, u: dict(depths=torso(2.2), lms=body(hip_y=0.75 - 0.20 * u, leg=0.14 + 0.20 * u)), fps)
        go(int(fps / 2), lambda i, u: dict(depths=torso(2.2), lms=body()), fps)
        # jump: hips and ankles rise together
        for _ in range(2):
            go(int(fps * 0.5), lambda i, u: dict(depths=torso(2.2), lms=body(hip_y=0.55 - 0.13 * 4 * u * (1 - u))), fps)
            go(int(fps * 0.3), lambda i, u: dict(depths=torso(2.2), lms=body()), fps)
    # side steps into the clamp and back, hips hidden for part of it
    go(60, lambda i, u: dict(depths=torso(2.2), lms=body(cx=0.5 - 0.48 * math.sin(math.pi * u), hip_vis=0.1 if i > 40 else 0.9)))
    go(40, lambda i, u: dict(depths=torso(2.2), lms=body(cx=0.5 + 0.2 * u, hip_y=0.55 + 0.08 * u, hip_vis=0.27)))
    go(12, lambda i, u: dict(depths=torso(2.2), lms=body(sh_vis=0.2)))
    # moved closer and motionless: the reference is learned again
    go(180, lambda i, u: dict(depths=torso(1.7), lms=body(hip_y=0.60, torso=0.22, leg=0.33)))
    # unknown and long dt
    go(6, lambda i, u: dict(dt=(0.0, 0.3, 0.12, 0.0002, 0.5, 0.2)[i], depths=torso(1.8), lms=body(cx=0.4 + 0.02 * i)))
    # lost 1 s mid-squat (reference kept), lost 5 s (learned again), full reset
    for gap, op in ((1.0, 1), (5.0, 1), (1.0, 2)):
        go(20, lambda i, u: dict(depths=torso(1.9), lms=body(hip_y=0.72, leg=0.17)))
        fr.append(frame(st.t, 0.0, op=op))
        st.t += gap
        if op == 1:
            fr.append(frame(st.t - 0.5, 0.0, op=1))      # a second reset keeps the first loss time
        go(25, lambda i, u: dict(depths=torso(1.9), lms=body(hip_y=0.72, leg=0.17)))
        go(25, lambda i, u: dict(depths=torso(1.9), lms=body()))
    return fr


def random_sequence(seed: int, n: int = 700):
    rng = random.Random(seed)
    fr, t = [], 50.0
    s = [0.5, 0.55, 0.2, 2.0]
    has_pair = rng.random() < 0.5
    for i in range(n):
        dt = rng.choice((1 / 60, 1 / 60, 1 / 30, rng.uniform(0.001, 0.15)))
        t += dt
        if rng.random() < 0.01:
            fr.append(frame(t, 0.0, op=1))
            t += rng.uniform(0.0, 5.0)
        elif rng.random() < 0.002:
            fr.append(frame(t, 0.0, op=2))
        burst = 4.0 if rng.random() < 0.15 else 1.0
        for k, (sd, lo, hi) in enumerate(((0.012, 0.03, 0.97), (0.01, 0.4, 0.75), (0.004, 0.05, 0.3), (0.02, 0.7, 4.6))):
            s[k] = min(hi, max(lo, s[k] + rng.gauss(0, sd * burst)))
        if i % 100 == 50:
            has_pair = not has_pair
        depths = {j: (s[3] + rng.gauss(0, 0.02 if rng.random() < 0.9 else 0.5), rng.uniform(0.2, 1.0))
                  for j in SLOTS if rng.random() < 0.6} if rng.random() < 0.85 else {}
        v = lambda: rng.choice((0.95, 0.95, 0.95, 0.75, 0.5, 0.28, 0.1))  # noqa: E731
        lms = body(s[0], s[1], s[2], leg=rng.uniform(0.2, 0.36), sh_w=rng.uniform(0.04, 0.2), hip_vis=v(), sh_vis=v(),
                   ank_vis=v(), ank_dy=(rng.gauss(0, 0.01), rng.gauss(0, 0.01)), hip_dy=rng.gauss(0, 0.01))
        fr.append(frame(t, dt, pair=has_pair, depths=depths, lms=lms))
    return fr


class _Dancer:
    """Pinhole view of a body whose hip centre is at (x, y, z) in camera space; joints carry real depth offsets."""

    WORLD = {0: (0.02, 0.66, -0.14), 11: (0.18, 0.50, 0.03), 12: (-0.18, 0.49, -0.05), 23: (0.10, 0.0, 0.02),
             24: (-0.10, 0.0, -0.02), 27: (0.10, -0.85, 0.02), 28: (-0.10, -0.85, 0.02)}
    K_OF = {0: 3, 11: 4, 12: 8, 23: 12, 24: 16}

    @classmethod
    def frame(cls, t, dt, hip, matched, **kw):
        lms, depths, offs = {}, {}, {}
        for j, (wx, wy, wz) in cls.WORLD.items():
            x, y, z = hip[0] + wx, hip[1] + wy, hip[2] + wz
            lms[j] = (0.5 + FOCAL * x / z / W, 0.5 - FOCAL * y / z / H, 0.95)
            if j in cls.K_OF:
                offs[cls.K_OF[j]] = wz
                if j in matched:
                    depths[cls.K_OF[j]] = (z, 0.85)
        return frame(t, dt, depths=depths, offsets=offs, lms=lms, world=cls.WORLD, **kw)


class TestPortRootTracker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = parity_exe()

    def _compare(self, frames):
        if not (LEGACY_SENSOR_DIR / "skalitz").is_dir():
            self.skipTest("LegacyPSCam_Sensor not available")
        ref = _PythonReference()
        py = ref.run(frames)
        cpp = run_cpp(self.exe, frames)
        self.assertEqual(len(py), len(cpp))
        for i, (p, c) in enumerate(zip(py, cpp, strict=True)):
            if p is None:
                continue
            for k, v in vars(p).items():
                self.assertAlmostEqual(getattr(c, k), v, delta=1e-9, msg=f"frame {i} field {k}")
        return ref.hits

    def test_scripted_sequence_matches_python_and_covers_every_branch(self):
        hits = self._compare(scripted_sequence())
        self.assertEqual([k for k, v in hits.items() if v == 0], [], msg=str(hits))

    def test_random_sequences_match_python(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                hits = self._compare(random_sequence(seed))
                self.assertGreater(hits["stereo_used"], 50)

    # ------------------------------------------------------------------------------- C++ only: fixed body point

    def test_root_does_not_move_when_torso_joints_drop_out(self):
        rng = random.Random(3)
        hip = (0.35, -0.25, 2.1)
        frames = []
        for i in range(300):
            m = {j for j in _Dancer.K_OF if rng.random() < 0.5} if i > 60 else set(_Dancer.K_OF)
            frames.append(_Dancer.frame(i / 60, 1 / 60, hip, m))
        rows = run_cpp(self.exe, frames, fixed_level=False)
        for r in rows[60:]:
            self.assertAlmostEqual(r.z, hip[2], delta=1e-6)
            self.assertAlmostEqual(r.y, hip[1], delta=1e-3)
            self.assertAlmostEqual(r.x, rows[60].x, delta=1e-3)
        metric = run_cpp(self.exe, frames, fixed_level=False, metric_x=True)
        # 2 mm: the middle of the two projected hips is not the projection of their middle (one is 4 cm deeper)
        self.assertAlmostEqual(metric[-1].x, hip[0], delta=2e-3)
        for r in rows:      # StereoMatcherCpp::recenter_torso: the anchor, whichever joints matched
            self.assertAlmostEqual(r.ax, 0.3, delta=1e-9)
            self.assertAlmostEqual(r.ay, -0.2, delta=1e-9)
            self.assertAlmostEqual(r.az, 2.0, delta=1e-9)

    def test_camera_space_height_is_the_real_one(self):
        """Low camera: walking closer moves the hips in the image but not in the room; jumps still show."""
        frames, truth, t = [], [], 0.0

        def add(n, y, z):
            nonlocal t
            for i in range(n):
                u = i / max(1, n - 1)
                t += 1 / 60
                hip = (0.0, y(u), z(u))
                truth.append(hip)
                frames.append(_Dancer.frame(t, 1 / 60, hip, set(_Dancer.K_OF)))

        add(120, lambda u: -0.20, lambda u: 3.2)
        jump_start = len(frames)
        add(30, lambda u: -0.20 + 0.30 * 4 * u * (1 - u), lambda u: 3.2)
        add(60, lambda u: -0.20, lambda u: 3.2)
        walk_start = len(frames)
        add(180, lambda u: -0.20, lambda u: 3.2 - 0.8 * u)
        add(180, lambda u: -0.20, lambda u: 2.4)
        rows = run_cpp(self.exe, frames, fixed_level=False)
        jump = rows[jump_start:walk_start]
        self.assertTrue(any(r.airborne for r in jump))
        self.assertGreater(max(r.y for r in jump), -0.20 + 0.15)
        self.assertAlmostEqual(jump[-1].y, -0.20, delta=0.03)
        err = [abs(r.y - h[1]) for r, h in zip(rows[walk_start:], truth[walk_start:], strict=True)]
        self.assertLess(max(err), 0.05)
        self.assertLess(err[-1], 0.01)

    def test_non_finite_input_never_poisons_the_state(self):
        nan, inf = float("nan"), float("inf")
        rng = random.Random(5)
        frames = []
        for i in range(400):
            f = _Dancer.frame(i / 60, 1 / 60, (0.1, -0.2, 2.0), set(_Dancer.K_OF))
            if 50 < i < 300:
                bad = lambda: rng.choice((nan, inf, -inf))  # noqa: E731
                for j in list(f.lms):
                    if rng.random() < 0.3:
                        f.lms[j] = tuple(bad() if rng.random() < 0.5 else v for v in f.lms[j])
                for j in list(f.depths):
                    if rng.random() < 0.3:
                        f.depths[j] = (bad(), 0.8) if rng.random() < 0.5 else (2.0, bad())
                f.world = {j: tuple(bad() if rng.random() < 0.05 else c for c in p) for j, p in f.world.items()}
                f.offsets = {j: bad() if rng.random() < 0.1 else o for j, o in f.offsets.items()}
                if rng.random() < 0.1:
                    f.dt = bad()
                if rng.random() < 0.1:
                    f.t = bad()
                    f.op = rng.choice((0, 1))
            frames.append(f)
        rows = run_cpp(self.exe, frames, fixed_level=False)
        for i, r in enumerate(rows):
            for k in ("x", "y", "z", "dy", "vel", "floor"):
                self.assertTrue(math.isfinite(getattr(r, k)), msg=f"frame {i} {k}")
        self.assertAlmostEqual(rows[-1].z, 2.0, delta=0.02)
        self.assertAlmostEqual(rows[-1].y, -0.2, delta=0.05)


if __name__ == "__main__":
    unittest.main()
