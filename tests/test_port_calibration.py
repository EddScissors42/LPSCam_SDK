"""
Python-vs-C++ parity of the skeleton calibration port (native/skalitz_cpp/skeleton_calibration.hpp).

The reference is the live LegacyPSCam_Sensor code: `PlayerSlotState._anchor_and_calibrate` (real call order and
gates) followed by `SkeletonCalibrator.transform` with uncertainty fusion on, as the PS4 Camera path runs it. The
executed Python lines are traced, so a scenario set that stops reaching a branch fails the test.

The harness is `skalitz_parity_cli.exe --feed-calibration`; LPSCAM_PORT_EXE overrides its path.
"""
from __future__ import annotations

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
TOL = 1e-9
TIERS = {"none": 0, "full_body": 1, "flexible_torso": 2, "upper_body": 3}


def _feed(numbers) -> list[dict]:
    text = " ".join(repr(float(v)) for v in numbers)
    proc = subprocess.run([str(parity_exe()), "--feed-calibration"], input=text, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"--feed-calibration failed (rc={proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout.strip())["frames"]


def _legacy(name: str):
    """Imports a reference module without leaving LegacyPSCam_Sensor's `ui` / `version` in sys.modules."""
    if not (LEGACY_SENSOR_DIR / "skalitz").is_dir():
        return None

    def shared(k: str) -> bool:
        return k.split(".", 1)[0] in ("ui", "version")

    saved_path = list(sys.path)
    saved = {k: v for k, v in sys.modules.items() if shared(k)}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(LEGACY_SENSOR_DIR))
    try:
        return importlib.import_module(name)
    except ImportError:
        return None
    finally:
        sys.path[:] = saved_path
        for k in [k for k in sys.modules if shared(k)]:
            del sys.modules[k]
        sys.modules.update(saved)


# ---------------------------------------------------------------------------------------------------- scenarios
# Poses are in the output frame (hip-relative-ish metres, +Y up, +Z away). Kinect-25 ids.

BASE = {
    0: (0.0, 0.0, 0.0), 1: (0.0, 0.26, 0.01), 2: (0.0, 0.57, 0.0), 3: (0.0, 0.64, -0.06),
    4: (-0.18, 0.50, 0.02), 5: (-0.25, 0.28, -0.12), 6: (-0.28, 0.05, -0.25), 7: (-0.29, -0.04, -0.28),
    8: (0.18, 0.50, 0.02), 9: (0.25, 0.28, -0.12), 10: (0.28, 0.05, -0.25), 11: (0.29, -0.04, -0.28),
    12: (-0.10, 0.0, 0.0), 13: (-0.10, -0.45, -0.05), 14: (-0.10, -0.86, 0.02), 15: (-0.10, -0.91, -0.08),
    16: (0.10, 0.0, 0.0), 17: (0.10, -0.45, -0.05), 18: (0.10, -0.86, 0.02), 19: (0.10, -0.91, -0.08),
    20: (0.0, 0.50, 0.02), 21: (-0.30, -0.09, -0.30), 22: (-0.26, -0.02, -0.29),
    23: (0.30, -0.09, -0.30), 24: (0.26, -0.02, -0.29),
}
UPPER = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24)


def _pose(rng, size=1.0, tilt=0.0, bend=0.0, roll=0.0, yaw=0.0, noise=0.004, conf=(0.80, 0.99), origin=(0.0, 0.0, 0.0),
          squat=0.0):
    out = []
    for i in range(25):
        x, y, z = BASE[i]
        if i in UPPER:
            y, z = y * math.cos(bend) - z * math.sin(bend), y * math.sin(bend) + z * math.cos(bend)
            x, y = x * math.cos(roll) - y * math.sin(roll), x * math.sin(roll) + y * math.cos(roll)
        elif i in (13, 14, 15, 17, 18, 19):
            y *= 1.0 - squat
        x, z = x * math.cos(yaw) + z * math.sin(yaw), -x * math.sin(yaw) + z * math.cos(yaw)
        y, z = y * math.cos(tilt) - z * math.sin(tilt), y * math.sin(tilt) + z * math.cos(tilt)
        p = [size * v + rng.uniform(-noise, noise) + o for v, o in zip((x, y, z), origin, strict=True)]
        out.append([*p, rng.uniform(*conf)])
    return out


def _stereo(rng, pose, root, drop=0.15, conf=(0.5, 0.95), noise=0.02, joints=(0, 1, 20, 3, 4, 5, 6, 8, 9, 10, 12, 14, 16, 18)):
    return {
        j: (pose[j][0], pose[j][1] + 0.1, root + pose[j][2] + rng.uniform(-noise, noise), rng.uniform(*conf))
        for j in joints if rng.random() >= drop
    }


def _frame(pose, stereo=None, hips=True, ankle_y=(0.90, 0.90), dt=1.0 / 30.0, reset=False, mono=2.2):
    return SimpleNamespace(pose=pose, stereo=stereo or {}, hips=hips, ankle_y=ankle_y, dt=dt,
                           reset=reset, mono=mono)


def _hide(pose, joints, conf=0.05):
    for j in joints:
        pose[j][3] = conf
    return pose


LEGS = (13, 14, 15, 17, 18, 19)


def _scenario_tiers(rng):
    """Desk framing -> torso -> full body -> scale refinement -> ankles out (the scale is kept)."""
    fr = [_frame(_hide(_pose(rng), range(25))) for _ in range(3)]                             # nothing usable
    fr += [_frame(_hide(_pose(rng, size=0.05), LEGS), hips=True) for _ in range(2)]             # every size rejected
    fr += [_frame(_hide(_pose(rng, origin=(0.02, 0.05, 0.01)), (*LEGS, 0, 12, 16)), hips=False) for _ in range(6)]
    fr += [_frame(_hide(_pose(rng, size=0.9), LEGS)) for _ in range(30)]
    fr += [_frame(_pose(rng, size=1.1), ankle_y=(0.99, 0.90)) for _ in range(3)]              # ankle below the picture
    fr += [_frame(_pose(rng, size=1.1, squat=0.7)) for _ in range(2)]
    fr += [_frame(_pose(rng, size=1.1, conf=(0.42, 0.99))) for _ in range(20)]
    fr += [_frame(_pose(rng, size=1.1, bend=1.3)) for _ in range(3)]
    fr += [_frame(_pose(rng, size=1.1, bend=b)) for b in (0.6, 0.7, 0.8, 0.9)]               # too bent for the tilt
    fr += [_frame(_pose(rng, size=0.70)) for _ in range(3)]
    fr += [_frame(_pose(rng, size=1.1)) for _ in range(35)]
    fr += [_frame(_hide(_pose(rng), LEGS)) for _ in range(40)]
    fr += [_frame(_hide(_pose(rng), (*LEGS, 0))) for _ in range(5)]            # frozen origin
    fr += [_frame(_pose(rng, size=1.2), reset=True)]
    # Hips seen but the torso height is absurd: the shoulder tier with the hip as origin; SpineShoulder unseen
    far = _hide(_pose(rng), LEGS)
    far[0][1] = far[12][1] = far[16][1] = -1.5
    fr += [_frame(far, reset=True)]
    fr += [_frame(_hide(_pose(rng), (*LEGS, 20)), reset=True)]
    return fr


def _scenario_learned_wrong(rng):
    """A tilt learned from a leaning torso, then a level camera, a camera that is moved, and bows: frame counts below."""
    fr = [_frame(_hide(_pose(rng, bend=0.35), LEGS)) for _ in range(45)]                      # sofa, legs out of view
    fr += [_frame(_pose(rng, squat=0.5)) for _ in range(20)]                                  # seated, feet in view
    fr += [_frame(_pose(rng, size=0.6)) for _ in range(2)]                                    # too small to be measured
    fr += [_frame(_pose(rng)) for _ in range(60)]                                             # stands: level at once
    fr += [_frame(_pose(rng, tilt=0.33)) for _ in range(135)]                                 # the camera was moved
    fr += [_frame(_pose(rng, tilt=0.33 if i % 2 else -0.30)) for i in range(20)]              # nothing steady to learn
    fr += [_frame(_pose(rng, tilt=0.33, bend=-0.62)) for _ in range(100)]                     # leaning back, held
    return fr


def _scenario_tilt_mono(rng, tilt=math.radians(8.0), n=110):
    # Starts with frames whose ankles are unseen and whose torso is too short to measure a tilt on
    short = [_frame(_hide(_pose(rng, size=0.65), LEGS)) for _ in range(3)]
    full = [_frame(_pose(rng, tilt=tilt, bend=0.05 * math.sin(0.3 * t)), dt=1 / 60) for t in range(n)]
    # Once 40 samples are in, torso-only frames no longer count
    return short + full + [_frame(_hide(_pose(rng, tilt=tilt), LEGS)) for _ in range(3)]


def _scenario_tilt_stereo(rng):
    """Lean both ways, torso patches lost, ankle depth present: the tilt and the lean come from stereo."""
    fr = []
    for t in range(260):
        pose = _pose(rng, tilt=math.radians(-6.0), bend=0.25 * math.sin(0.05 * t))
        root = 2.1 + 0.4 * math.sin(0.04 * t)
        phase = t % 65
        if phase < 40:
            st = _stereo(rng, pose, root)
        elif phase < 45:
            st = {j: v for j, v in _stereo(rng, pose, root, drop=0.0).items() if j in (5, 6, 9, 10)}  # torso missed
        elif phase < 50:
            st = {}
        elif phase < 55:
            st = {j: v for j, v in _stereo(rng, pose, root, drop=0.0).items() if j not in (0, 12, 16)}
        else:
            st = _stereo(rng, pose, root, drop=0.3, noise=0.25)
            for j in (14, 18):
                if j in st and phase > 60:
                    st[j] = (st[j][0], st[j][1] + 0.9, *st[j][2:])   # stereo height under 0.85 m: back to the network
        fr.append(_frame(pose, st, dt=rng.choice((1 / 60, 1 / 30, 0.1))))
    return fr


def _scenario_drift(rng):
    """Starts from a seeded tilt that is right for a while, then the camera was moved."""
    fr = [_frame(_pose(rng, tilt=math.radians(-5.0))) for _ in range(30)]
    for i in range(12):
        fr.append(_frame(_pose(rng, tilt=math.radians(4.0 if i % 5 else -5.0))))
    return fr + [_frame(_pose(rng, tilt=math.radians(4.0))) for _ in range(70)] + [_frame(_pose(rng), reset=True)]


def _scenario_fuzz(rng, n=700):
    """Everything around its thresholds at once."""
    fr = []
    size, tilt, root = 1.0, 0.0, 2.2
    for t in range(n):
        if t % 90 == 0:
            size, tilt = rng.uniform(0.75, 1.35), rng.uniform(-0.5, 0.5) * rng.choice((0.2, 1.0))
        root = min(3.3, max(1.2, root + rng.uniform(-0.05, 0.05)))
        pose = _pose(rng, size=size, tilt=tilt, bend=rng.gauss(0, 0.15), roll=rng.gauss(0, 0.12), yaw=rng.gauss(0, 0.4),
                     noise=0.03, conf=rng.choice(((0.7, 1.0), (0.45, 0.95), (0.1, 0.9))), squat=max(0.0, rng.gauss(0, 0.2)),
                     origin=(rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)))
        st = _stereo(rng, pose, root, drop=0.3, conf=(0.4, 0.95), noise=rng.choice((0.01, 0.1, 0.4))) if rng.random() < 0.7 else {}
        fr.append(_frame(pose, st, hips=min(pose[12][3], pose[16][3]) >= 0.25,
                         ankle_y=(rng.uniform(0.85, 1.0), rng.uniform(0.85, 1.0)),
                         dt=rng.uniform(0.005, 0.2),
                         reset=(t % 230 == 229)))
    return fr


# ---------------------------------------------------------------------------------------------- Python reference

class _Reference:
    """One PlayerSlot's calibration as production runs it, with optional height scale 1."""

    def __init__(self, calibration, player_slot, seed_deg=None, height=True, pitch=True):
        cfg = {"camera_mode": "pscam", "camera_index": 0, "depth_gain": 0.78, "hip_height_m": 1.0, "baseline_z_m": 2.2}
        if seed_deg is not None:
            cfg["room_calibration_cache"] = {"pscam:0": {"pitch_deg": seed_deg}}
        if not pitch:
            cfg["camera_pitch_compensation"] = False
        self.cal = calibration.SkeletonCalibrator(target_height_m=1.75, cfg=cfg)
        self.cal.uncertainty_fusion = True
        self.height = height
        self.step = player_slot.PlayerSlotState._anchor_and_calibrate
        cache = SimpleNamespace(get_hand_length=lambda **_: None, rescale_bones=lambda _r: None)
        self.slot = SimpleNamespace(
            calibrator=self.cal, body_cache=cache, small_space=None,
            hand_filter=SimpleNamespace(apply=lambda j, learned_hand_length=None: j),
        )

    def run(self, f):
        """Returns (hip-relative joints, root depth, ankles_in_frame)."""
        cal = self.cal
        if f.reset:
            cal.reset()
        raw = [(-x, -y, z, c) for x, y, z, c in f.pose]     # Python raw: x image right, y down
        legs = raw[14][3] >= 0.25 and raw[18][3] >= 0.25
        norm = {27: SimpleNamespace(y=f.ankle_y[0]), 28: SimpleNamespace(y=f.ankle_y[1])}
        skel = SimpleNamespace(raw_kinect=raw, hips_visible=f.hips, legs_visible=legs, raw_ank_l=raw[14], raw_ank_r=raw[18])
        self.step(self.slot, skel, norm, False)
        saved = (cal.scale, cal.is_calibrated, cal.origin)
        if not self.height:
            if not cal.is_calibrated:
                cal.origin = list(raw[0][:3])      # an uncalibrated frame uses the live hip as origin
            cal.scale, cal.is_calibrated = 1.0, True
        mono = f.mono if (not f.stereo and cal.stereo_baseline_z is None) else None
        out = cal.transform(raw, stereo_depths=f.stereo or None, monocular_baseline_z=mono, dt=f.dt, depth_gain=0.78)
        cal.scale, cal.is_calibrated, cal.origin = saved
        root = cal.stereo_baseline_z if cal.stereo_baseline_z is not None else (mono if mono is not None else 2.2)
        ankles = legs and min(raw[14][3], raw[18][3]) >= 0.50 and max(f.ankle_y) <= 0.96
        return [(p[0], p[1] - 1.0, p[2] - root) for p in out], root, ankles


class _LineTrace:
    """Records which lines of the given functions ran."""

    def __init__(self, *functions):
        self.codes = {f.__code__: f for f in functions}
        self.hit: dict = {c: set() for c in self.codes}

    def __enter__(self):
        def local(frame, event, _arg):
            if event == "line":
                self.hit[frame.f_code].add(frame.f_lineno)
            return local
        self.prev = sys.gettrace()
        sys.settrace(lambda frame, _e, _a: local if frame.f_code in self.codes else None)
        return self

    def __exit__(self, *_exc):
        sys.settrace(self.prev)

    def missed(self) -> list[str]:
        out = []
        for code, fn in self.codes.items():
            src, first = inspect.getsourcelines(fn)
            lines = {ln for _s, _e, ln in code.co_lines() if ln is not None and ln > first}
            out += [f"{fn.__name__}:{ln}: {src[ln - first].strip()}" for ln in sorted(lines - self.hit[code])]
        return out


def _numbers(frames, refs, switches=(1, 1, 1), seed=None):
    nums = [0, *switches, 0 if seed is None else 1, seed or 0.0, len(frames)]
    for f, (_out, root, ankles) in zip(frames, refs, strict=True):
        nums += [f.reset, ankles, f.hips, root, f.dt]
        for p in f.pose:
            nums += p
        for j in range(25):
            s = f.stereo.get(j)
            nums += [0, 0, 0, 0] if s is None else [1, s[1], s[2], s[3]]
    return nums


class CalibrationPortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calibration = _legacy("skalitz.kinematics.calibration")
        cls.player_slot = _legacy("skalitz.engine.player_slot")

    def _need_reference(self):
        if self.calibration is None or self.player_slot is None:
            self.skipTest("LegacyPSCam_Sensor reference not importable")

    def _compare(self, name, frames, seed=None, height=True, pitch=True, trace=None):
        ref = _Reference(self.calibration, self.player_slot, seed, height, pitch)
        refs, states = [], []
        for f in frames:
            if trace is None:
                refs.append(ref.run(f))
            else:
                with trace:
                    refs.append(ref.run(f))
            c = ref.cal
            states.append((c.scale, TIERS[c.calibration_tier], c._scale_samples, c.camera_pitch_rad, c._stereo_lean_z_ema,
                           int(c._pitch_seeded_from_room), -1.0 if c._last_raw_torso_z is None else c._last_raw_torso_z))
        cpp = _feed(_numbers(frames, refs, (height, 1, pitch), seed))
        self.assertEqual(len(cpp), len(frames))
        for t, (got, (want, _root, _a), st) in enumerate(zip(cpp, refs, states, strict=True)):
            where = f"{name} frame {t}"
            for key, v in zip(("scale", "tier", "samples", "pitch", "lean", "seeded", "torso_z"), st, strict=True):
                self.assertAlmostEqual(got[key], v, delta=TOL, msg=f"{where} {key}")
            for j in range(25):
                for k in range(3):
                    self.assertAlmostEqual(got["j"][j][k], want[j][k], delta=TOL, msg=f"{where} joint {j} axis {k}")
        return cpp, states

    def test_core_matches_python_and_reaches_every_branch(self):
        self._need_reference()
        cal = self.calibration.SkeletonCalibrator
        trace = _LineTrace(cal.calibrate, cal.refine_full_body_scale,
                           cal.observe_camera_pitch, cal.transform, self.player_slot.PlayerSlotState._anchor_and_calibrate)
        rng = random.Random(41)
        _cpp, tiers = self._compare("tiers", _scenario_tiers(rng), trace=trace)
        self.assertEqual({s[1] for s in tiers}, {0, 1, 2, 3})
        self.assertEqual(max(s[2] for s in tiers), 30)
        _cpp, mono = self._compare("tilt-mono", _scenario_tilt_mono(rng), trace=trace)
        # The network path weighs depth by 0.78, so an 8 degree tilt reads as about 6.3 (Python behaviour)
        self.assertAlmostEqual(math.degrees(mono[-1][3]), 6.3, delta=0.8)
        _cpp, st = self._compare("tilt-stereo", _scenario_tilt_stereo(rng), trace=trace)
        self.assertLess(math.degrees(st[-1][3]), -3.0)
        self.assertTrue(min(s[4] for s in st) < -0.005 < 0.005 < max(s[4] for s in st))
        _cpp, drift = self._compare("drift", _scenario_drift(rng), seed=-5.0, trace=trace)
        self.assertEqual((drift[0][5], drift[80][5], drift[-1][5]), (1, 0, 1))
        _cpp, wrong = self._compare("learned-wrong", _scenario_learned_wrong(rng), trace=trace)
        deg = [math.degrees(s[3]) for s in wrong]
        self.assertGreater(abs(deg[44]), 10.0)
        self.assertAlmostEqual(deg[66], deg[44], delta=0.01)
        self.assertLess(abs(deg[126]), 1.0)
        self.assertAlmostEqual(deg[261], math.degrees(math.atan(0.78 * math.tan(0.33))), delta=1.5)
        self.assertAlmostEqual(deg[-1], deg[261], delta=1.0)
        self._compare("fuzz", _scenario_fuzz(rng), trace=trace)

        # Only the old threshold fusion (uncertainty_fusion off) and the disk wall profile may stay unreached
        src, first = inspect.getsourcelines(cal.transform)
        text = [ln.strip() for ln in src]
        old_a = first + text.index("elif self.stereo_baseline_z is None:")
        old_a_end = first + text.index("if upper_zs and lower_zs:")
        old_b = first + next(i for i, ln in enumerate(text) if ln.startswith("for j_limb in ()"))
        old_b_end = first + text.index("if self.stereo_baseline_z is not None:")
        wall = first + text.index("self.room_wall_z_m is not None")
        wall_end = first + text.index("torso_zs.append(cz_f)")
        left = []
        for item in trace.missed():
            fn, line, code = item.split(":", 2)
            ln = int(line)
            if fn == "transform" and (old_a <= ln < old_a_end or old_b <= ln < old_b_end or wall <= ln < wall_end):
                continue
            left.append(item)
        pitch_first = inspect.getsourcelines(cal.observe_camera_pitch)[1]
        # ... and the `if not joints or len(joints) < JOINT_COUNT` guard at the top of observe_camera_pitch
        left = [i for i in left if not (i.startswith("observe_camera_pitch:") and int(i.split(":")[1]) < pitch_first + 12)]
        self.assertEqual(left, [], msg="\n".join(left))

    def test_fuzz_more_seeds(self):
        self._need_reference()
        for seed in range(4):
            self._compare(f"fuzz{seed}", _scenario_fuzz(random.Random(100 + seed), 300), seed=(None, 6.0)[seed % 2])

    def test_height_and_pitch_switches_match_python_without_them(self):
        self._need_reference()
        rng = random.Random(5)
        self._compare("no pitch", _scenario_tilt_stereo(rng) + _scenario_fuzz(rng, 200), pitch=False)
        self._compare("no height", _scenario_tiers(rng) + _scenario_fuzz(rng, 200), height=False)
        self._compare("neither", _scenario_fuzz(rng, 200), height=False, pitch=False)

    def test_all_switches_off_is_identity_and_depth_switch_is_depth_only(self):
        rng = random.Random(9)
        frames = _scenario_tilt_mono(rng, n=60)
        fake = [(None, 2.0, True)] * len(frames)
        off = _feed(_numbers(frames, fake, (0, 0, 0)))
        no_depth = _feed(_numbers(frames, fake, (1, 0, 0)))
        on = _feed(_numbers(frames, fake, (1, 1, 0)))
        for f, a, b, c in zip(frames, off, no_depth, on, strict=True):
            hip = f.pose[0]
            self.assertEqual(a["gain"], 1.0)
            self.assertAlmostEqual(c["gain"], b["gain"] * 0.78, delta=1e-12)
            for j in range(25):
                for k in range(3):
                    self.assertAlmostEqual(a["j"][j][k], f.pose[j][k] - hip[k], delta=1e-12)
                    self.assertAlmostEqual(b["j"][j][k], (f.pose[j][k] - hip[k]) * b["scale"], delta=1e-12)
                self.assertAlmostEqual(b["j"][j][0], c["j"][j][0], delta=1e-12)
                self.assertAlmostEqual(b["j"][j][1], c["j"][j][1], delta=1e-12)

    # --------------------------------------------------------------------------------------------- BlazePose-33

    K2LM = {4: 11, 5: 13, 6: 15, 8: 12, 9: 14, 10: 16, 12: 23, 13: 25, 14: 27, 15: 31, 16: 24, 17: 26, 18: 28, 19: 32}

    def _pose33_frames(self, rng, n=160):
        """Random 33-landmark poses, C++ frame (x image right), and the same frames as Kinect-25 input."""
        frames33, frames25 = [], []
        for t in range(n):
            k = _pose(rng, size=1.05, tilt=math.radians(7.0), bend=0.1 * math.sin(0.1 * t), conf=(0.75, 0.99))
            if 70 <= t < 90:
                _hide(k, LEGS)
            w = [[0.0, 0.0, 0.0, 0.9] for _ in range(33)]
            for kj, lj in self.K2LM.items():
                w[lj] = [-k[kj][0], *k[kj][1:]]
            w[23], w[24] = [0.10, 0.01, 0.02, 0.9], [-0.10, -0.01, -0.02, 0.9]   # hip-centred
            for face in range(11):
                w[face] = [rng.uniform(-0.06, 0.06), 0.64 + rng.uniform(-0.04, 0.04), rng.uniform(-0.12, 0.02), 0.95]
            for foot in (29, 30):
                w[foot] = [w[foot - 2][0], w[foot - 2][1] - 0.04, w[foot - 2][2] + 0.05, w[foot - 2][3]]
            for h in range(17, 23):
                w[h] = [w[15 + (h - 17) % 2][i] + (0.03 if i < 3 else 0.0) for i in range(4)]
            for lj in w:
                lj[3] = float(f"{lj[3]:.3f}")
            conf32 = [_f32(p[3]) for p in w]
            root = 2.2 + 0.3 * math.sin(0.1 * t)
            st = {}
            if t % 7 != 6:
                for lj in (0, 11, 12, 23, 24, 27, 28):
                    if rng.random() > 0.1:
                        st[lj] = (w[lj][1] + 0.1, root + w[lj][2] + rng.uniform(-0.02, 0.02), rng.uniform(0.6, 0.99))
            frames33.append((w, st))

            def avg(a, b):
                return [(x + y) * 0.5 for x, y in zip(a, b, strict=True)]

            p = [[-w[i][0], w[i][1], w[i][2], conf32[i]] for i in range(33)]
            k25 = [[0.0, 0.0, 0.0, 0.0] for _ in range(25)]
            for kj, lj in self.K2LM.items():
                k25[kj] = p[lj]
            k25[0], k25[20], k25[3] = avg(p[23], p[24]), avg(p[11], p[12]), avg(avg(p[7], p[8]), p[0])
            back = {0: 3, 11: 4, 12: 8, 23: 12, 24: 16, 27: 14, 28: 18}
            st25 = {back[lj]: (0.0, y, z, conf32[lj] * ncc) for lj, (y, z, ncc) in st.items()}
            frames25.append(_frame(k25, st25))
        return frames33, frames25

    def _numbers33(self, frames33, roots, switches=(1, 1, 1)):
        nums = [1, *switches, 0, 0.0, len(frames33)]
        for (w, st), root in zip(frames33, roots, strict=True):
            nums += [root]
            for p in w:
                nums += p
            nums += [0.5, 0.9] * 33
            for lj in range(33):
                nums += [1, *st[lj]] if lj in st else [0, 0, 0, 0]
        return nums

    def test_blazepose_adapter_matches_python(self):
        self._need_reference()
        frames33, frames25 = self._pose33_frames(random.Random(3))
        ref = _Reference(self.calibration, self.player_slot)
        refs, pitches = [], []
        for f in frames25:
            refs.append(ref.run(f))
            pitches.append(ref.cal.camera_pitch_rad)
        cpp = _feed(self._numbers33(frames33, [r[1] for r in refs]))
        self.assertGreater(abs(pitches[-1]), 0.05)
        for t, (got, (want, _r, _a)) in enumerate(zip(cpp, refs, strict=True)):
            self.assertAlmostEqual(got["pitch"], pitches[t], delta=TOL)
            head_z = ((got["j"][7][2] + got["j"][8][2]) * 0.5 + got["j"][0][2]) * 0.5
            self.assertAlmostEqual(head_z, want[3][2], delta=TOL, msg=f"head t={t}")
            for kj, lj in self.K2LM.items():
                w = (-want[kj][0], want[kj][1], want[kj][2])     # back to x image right
                for k in range(3):
                    self.assertAlmostEqual(got["j"][lj][k], w[k], delta=TOL, msg=f"t={t} landmark {lj} axis {k}")
            # The published skeleton stays hip-centred
            for k in range(3):
                self.assertAlmostEqual(got["j"][23][k] + got["j"][24][k], 0.0, delta=TOL)

    def test_non_finite_input_never_poisons_state(self):
        frames33, _ = self._pose33_frames(random.Random(8), 60)
        roots = [2.2] * 60
        for t in range(20, 30):
            w, st = frames33[t]
            for lj in (0, 7, 11, 24, 27) if t % 2 else range(33):
                w[lj][t % 4] = (math.nan, math.inf, -math.inf)[t % 3]
            for lj in list(st):
                st[lj] = (math.nan, math.inf, math.nan)
            roots[t] = math.nan
        cpp = _feed(self._numbers33(frames33, roots))
        self.assertEqual(len(cpp), 60)
        for t, fr in enumerate(cpp):
            self.assertTrue(all(math.isfinite(fr[k]) for k in ("scale", "pitch", "lean", "torso_z", "gain")), msg=str(t))
            if t < 20 or t >= 30:
                self.assertTrue(all(v is not None for p in fr["j"] for v in p), msg=f"frame {t} not finite")


def _f32(v: float) -> float:
    import struct
    return struct.unpack("f", struct.pack("f", v))[0]


if __name__ == "__main__":
    unittest.main()
