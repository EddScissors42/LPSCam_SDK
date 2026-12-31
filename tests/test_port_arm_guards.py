"""
Python-vs-C++ parity of the arm guards (`native/skalitz_cpp/arm_guards.hpp`, ArmGuardsCpp).

The reference is the live `UnifiedSkeletonEstimator.apply` of LegacyPSCam_Sensor: its guards run inside the real
filter, so `prev_joints` is the real filter state. The C++ guards get the same raw joints and the same previous
state, and every output joint, flag and internal state is compared on every frame.

Set LPSCAM_PORT_EXE to test another build of the parity CLI.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import struct
import sys
import types
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.test_skalitz_parity import (  # noqa: E402
    K2LM, _base_pose33, _kinect_from_lm33, _legacy_module, _run_cli_feed, parity_exe,
)

FLAG = "--feed-arm_guards"
TOL = 1e-9          # same arithmetic in double on both sides; only libm rounding may differ
SIDES = {None: 0, "left": 1, "right": 2}
NAN = 1e308         # read back as NaN by the feed
LEFT, RIGHT = (5, 6, 7), (9, 10, 11)
GUARDS = (
    "_enforce_3d_spin_continuity", "_update_spin_state", "_update_torso_frame",
    "_guard_arm_entanglement", "_guard_cross_arm_trajectory", "_guard_arm_crossover_layers",
)

_estimator_mod = _legacy_module("skalitz.kinematics.skeleton_estimator")


# ---------------------------------------------------------------------------------------------- reference


def _make_reference():
    class Reference(_estimator_mod.UnifiedSkeletonEstimator):
        """The real estimator, recording what its guards returned."""

        guarded = None

        def _guard_arm_crossover_layers(self, joints, dt_sec):
            self.guarded = super()._guard_arm_crossover_layers(joints, dt_sec)
            return self.guarded

    return Reference(base_alpha=0.75)


def _state(est):
    return [
        SIDES[est._entangled_arm], est._entangle_unlock_streak, getattr(est, "_spin_flip_streak", 0),
        SIDES[est._layer_back_side], est._prev_shoulder_yaw or 0.0, est._yaw_vel_rps, est._spin_hold_sec,
        est._cross_window_s, est._layer_age, *est._torso_u_right, *est._torso_u_up, *est._torso_u_back,
    ]


class _LineTrace:
    """Lines of the guard functions (nested helpers included) that ran."""

    def __init__(self):
        cls = _estimator_mod.UnifiedSkeletonEstimator
        self.codes = {}
        stack = [getattr(cls, g).__code__ for g in GUARDS]
        while stack:
            c = stack.pop()
            self.codes[c] = set()
            stack.extend(k for k in c.co_consts if isinstance(k, types.CodeType))

    def __enter__(self):
        def local(frame, event, _arg):
            if event == "line":
                self.codes[frame.f_code].add(frame.f_lineno)
            return local

        self.old = sys.gettrace()
        sys.settrace(lambda frame, _e, _a: local if frame.f_code in self.codes else None)
        return self

    def __exit__(self, *_exc):
        sys.settrace(self.old)

    def missed(self):
        out = set()
        for c, seen in self.codes.items():
            out |= {ln for _, _, ln in c.co_lines() if ln and ln != c.co_firstlineno} - seen
        src = Path(_estimator_mod.__file__).with_name("arm_guards.py").read_text(encoding="utf-8").splitlines()
        return {ln: src[ln - 1].strip() for ln in sorted(out)}


def _flat(joints):
    return [c for j in joints for c in j]


def _run_reference(records):
    """records: ("reset",) or (dt, joints25). Returns (numbers for the feed, expected frames)."""
    est = _make_reference()
    nums, expected = [len(records)], []
    for rec in records:
        if rec[0] == "reset":
            est.reset()
            nums.append(0)
            expected.append(None)
            continue
        dt, joints = rec
        joints = [tuple(float(c) for c in j) for j in joints]
        prev = est.prev_joints
        if est._x is None:
            est.apply(joints, dt=dt)
            nums += [1, *_flat(joints)]
            expected.append({"joints": joints, "state": _state(est), "in": joints, "start": True})
            continue
        est._last_spin_unflipped = False   # Python leaves the old value on its early returns
        est.apply(joints, dt=dt)
        nums += [2, dt, *_flat(joints), *_flat(prev)]
        expected.append({
            "joints": est.guarded, "state": _state(est), "in": joints, "start": False,
            "flags": [
                int(est._last_spin_unflipped), int(est._last_tick_swapped), int(est._last_cross_unswapped),
                SIDES[est._just_unlocked_arm], int(est._last_spin_active),
            ],
        })
    return nums, expected


# ---------------------------------------------------------------------------------------------- sequences


def _pose(l_arm=None, r_arm=None, yaw=0.0, conf=0.92, conf_l=None, conf_r=None, sh=0.19, sh_conf=0.95):
    """Kinect-25 dancer in the Python frame facing the camera (left side at -x, front = -z)."""
    c, s = math.cos(yaw), math.sin(yaw)

    def rot(p):
        x, y, z = p
        return (c * x - s * z, y, s * x + c * z)

    j = [(0.0, 0.0, 0.0, 0.95)] * 25
    j[0], j[1], j[20], j[2], j[3] = (
        (0, 0, 0, .95), (0, .25, 0, .95), (0, .5, 0, .95), (0, .56, 0, .95), (0, .68, -.03, .95))
    l_arm = l_arm or ((-0.27, 0.26, -0.03), (-0.30, 0.02, -0.08), (-0.30, -0.06, -0.10))
    r_arm = r_arm or ((0.27, 0.26, -0.03), (0.30, 0.02, -0.08), (0.30, -0.06, -0.10))
    conf_l = conf if conf_l is None else conf_l
    conf_r = conf if conf_r is None else conf_r
    j[4] = (*rot((-sh, 0.5, 0.0)), sh_conf)
    j[8] = (*rot((sh, 0.5, 0.0)), sh_conf)
    for ids, arm, cf in ((LEFT, l_arm, conf_l), (RIGHT, r_arm, conf_r)):
        for i, p in zip(ids, arm, strict=False):
            j[i] = (*rot(p), cf)
    for base, x in ((12, -0.1), (16, 0.1)):
        for k, (y, z) in enumerate(((0, 0), (-.45, -.04), (-.88, .04), (-.93, -.07))):
            j[base + k] = (*rot((x, y, z)), 0.95)
    return j


def _swapped(j, pairs):
    j = list(j)
    for a, b in pairs:
        j[a], j[b] = j[b], j[a]
    return j


WRISTS = ((6, 10), (7, 11))
ARMS = ((5, 9), *WRISTS)
UPPER = ((4, 8), *ARMS)
WHOLE = (*UPPER, (12, 16), (13, 17), (14, 18), (15, 19))


def _arm(side, ex, ey, ez, wx, wy, wz):
    d = [wx - ex, wy - ey, wz - ez]
    n = math.sqrt(sum(c * c for c in d)) or 1.0
    hand = tuple(w + 0.08 * c / n for w, c in zip((wx, wy, wz), d, strict=False))
    return ((side * ex, ey, ez), (side * wx, wy, wz), (side * hand[0], hand[1], hand[2]))


def _crossed_down(swap_from=14, swap_len=5, pairs=ARMS, n=30, dz=0.06, down=True):
    """Forearms crossed in an X in front of the torso, moving down; labels swap in the middle.
    Returns (frames, truth)."""
    frames, truth = [], []
    for t in range(n):
        k = min(1.0, t / 8.0)                       # the wrists cross during the first frames
        y = 0.40 - (0.016 * max(0, t - 8) if down else 0.0)
        wx = 0.30 - 0.44 * k                        # own side -> 14 cm past the midline
        l_a = _arm(-1, 0.24, y - 0.05, -0.16, wx, y - 0.02, -0.30)
        r_a = _arm(1, 0.24, y - 0.05, -0.16, wx, y - 0.02, -0.30 + dz)
        p = _pose(l_a, r_a)
        truth.append(p)
        frames.append(_swapped(p, pairs) if swap_from <= t < swap_from + swap_len else p)
    return frames, truth


def _behind_back(front_moves=True, conf_glued=0.40, frontal_after=0):
    """The left arm goes behind the back and its landmarks get glued onto the visible right arm, then release."""
    frames = []
    back = ((-0.24, 0.27, 0.10), (-0.10, 0.08, 0.18), (-0.03, 0.05, 0.19))
    for t in range(8):
        k = t / 7.0
        clean = ((-0.27, 0.26, -0.03), (-0.30, 0.02, -0.08), (-0.30, -0.06, -0.10))
        frames.append(_pose(tuple(tuple(a + k * (b - a) for a, b in zip(p, q, strict=False)) for p, q in zip(clean, back, strict=False))))
    for t in range(26):
        w = 0.06 * math.sin(0.5 * t) if front_moves else 0.0
        r_arm = _arm(1, 0.25, 0.28, 0.0, 0.18 + w, 0.10 + w, -0.02)
        if 4 <= t < 16:
            glued = tuple((x + 0.01, y - 0.01, z + 0.02) for x, y, z in r_arm)
            frames.append(_pose(glued, r_arm, conf_l=conf_glued))
        else:
            frames.append(_pose(back, r_arm))
    return frames


def _drift_glue(conf_glued):
    """Slow drift of the hidden left arm onto the right one (no single-frame jump)."""
    frames = []
    for t in range(40):
        k = min(1.0, t / 24.0)
        r_arm = _arm(1, 0.22, 0.27, 0.02, 0.06, 0.12, -0.02)
        own = ((-0.24, 0.26, 0.08), (-0.12, 0.04, 0.12), (-0.08, 0.0, 0.13))
        l_arm = tuple(tuple(a + k * (b + 0.03 - a) for a, b in zip(p, q, strict=False)) for p, q in zip(own, r_arm, strict=False))
        frames.append(_pose(l_arm, r_arm, conf_l=0.92 + k * (conf_glued - 0.92)))
    return frames


def _never_clean_glue():
    """Arms glued from the first frame: neither the previous pose nor the clean cache can give an anchor."""
    out = []
    for side in (0, 1):
        r_arm = _arm(1, 0.20, 0.27, 0.0, 0.10, 0.08, -0.02)
        l_arm = tuple((x - 0.02, y, z + 0.02) for x, y, z in r_arm)
        if side:
            l_arm, r_arm = (tuple((-x, y, z) for x, y, z in a) for a in (r_arm, l_arm))
        out.append([_pose(l_arm, r_arm, conf_l=0.45 if side == 0 else 0.9, conf_r=0.9 if side == 0 else 0.45)] * 6)
    return out


def _spin(n=60, flips=(range(4, 7), range(30, 42)), rate=0.13, arms_only=(), pairs=UPPER):
    frames = []
    for t in range(n):
        p = _pose(yaw=rate * t)
        if any(t in f for f in flips):
            p = _swapped(p, pairs)
        elif t in arms_only:
            p = _swapped(p, ARMS)
        frames.append(p)
    return frames


def _claps(n=70, period=30, dz=0.0, closest=0.05):
    frames = []
    for t in range(n):
        g = closest + 0.22 * (0.5 + 0.5 * math.cos(2 * math.pi * t / period))
        frames.append(_pose(
            _arm(-1, 0.27, 0.30, -0.12, g, 0.33, -0.32), _arm(1, 0.27, 0.30, -0.12, g, 0.33, -0.32 + dz)))
    return frames


def _x_cross(dz=0.08, bounce_at=None, bounce_pairs=WRISTS, dt=1 / 30, speed=2.1, elbows=0.26, straight_elbows=True):
    """Fast frontal X-cross; from `bounce_at` on the wrist labels are exchanged (the bounce)."""
    frames = []
    for t in range(16):
        x = 0.34 - speed * dt * t if t < 10 else 0.34 - speed * dt * 10
        ex = elbows if straight_elbows else elbows * (1.0 - 0.10 * t)
        l_a, r_a = _arm(-1, ex, 0.30, -0.15, x, 0.30, -0.30), _arm(1, ex, 0.30, -0.15, x, 0.30, -0.30 + dz)
        p = _pose(l_a, r_a)
        if bounce_at is not None and t >= bounce_at:
            p = _swapped(p, bounce_pairs)
        frames.append(p)
    return frames


def _random_sequence(seed, n=260):
    """Random-walk arms with random identity glitches, collapses, turns and confidence losses."""
    rng = random.Random(seed)
    recs, mode, left = [], None, 0
    yaw = yaw_v = 0.0
    arms = [[0.27, 0.28, -0.05, 0.25, 0.10, -0.12], [0.27, 0.28, -0.05, 0.25, 0.10, -0.12]]
    vel = [[0.0] * 6, [0.0] * 6]
    lo, hi = (0.05, 0.10, -0.20, -0.18, -0.10, -0.40), (0.38, 0.60, 0.16, 0.45, 0.80, 0.22)
    for _ in range(n):
        dt = rng.choice((1 / 60, 1 / 60, 1 / 30, 1 / 30, 0.021, 0.002, 0.15))
        yaw_v = 0.93 * yaw_v + rng.gauss(0.0, 0.03)
        yaw += yaw_v
        for a, ve in zip(arms, vel, strict=False):
            for k in range(6):
                ve[k] = 0.85 * ve[k] + rng.gauss(0.0, 0.016)
                a[k] += ve[k]
                if not lo[k] < a[k] < hi[k]:
                    a[k] = min(hi[k], max(lo[k], a[k]))
                    ve[k] *= -0.5
        if left <= 0:
            mode = rng.choice((None, None, None, "arms", "wrists", "upper", "glue_l", "glue_r", "low_l", "low_r",
                               "narrow", "sh_low", "near", "clap"))
            left = rng.randint(1, 12)
        left -= 1
        l_arm, r_arm = _arm(-1, *arms[0]), _arm(1, *arms[1])
        cl, cr = rng.uniform(0.62, 0.98), rng.uniform(0.62, 0.98)
        kw = {}
        off = rng.uniform(0.0, 0.13)
        if mode == "glue_l":
            l_arm, cl = tuple((x - off, y + 0.3 * off, z + 0.05) for x, y, z in r_arm), rng.uniform(0.3, 0.9)
        elif mode == "glue_r":
            r_arm, cr = tuple((x + off, y - 0.3 * off, z + 0.05) for x, y, z in l_arm), rng.uniform(0.3, 0.9)
        elif mode == "low_l":
            cl = rng.uniform(0.2, 0.6)
        elif mode == "low_r":
            cr = rng.uniform(0.2, 0.6)
        elif mode == "narrow":
            kw["sh"] = rng.uniform(0.0, 0.12)
        elif mode == "sh_low":
            kw["sh_conf"] = rng.uniform(0.1, 0.5)
        elif mode == "near":   # wrist captured, elbow not
            w = r_arm[1]
            l_arm = (l_arm[0], (w[0] - off, w[1], w[2]), (w[0] - off, w[1] - 0.08, w[2]))
            cl = rng.uniform(0.3, 0.75)
        elif mode == "clap":
            l_arm, r_arm = _arm(-1, 0.25, 0.3, -0.15, 0.5 * off, 0.33, -0.3), _arm(1, 0.25, 0.3, -0.15, 0.5 * off, 0.33, -0.3)
        p = _pose(l_arm, r_arm, yaw=yaw, conf_l=cl, conf_r=cr, **kw)
        pairs = {"arms": ARMS, "wrists": WRISTS, "upper": UPPER}.get(mode, ())
        recs.append((dt, [(x + rng.gauss(0, 0.004), y + rng.gauss(0, 0.004), z + rng.gauss(0, 0.008), c)
                          for x, y, z, c in _swapped(p, pairs)]))
        if rng.random() < 0.004:
            recs.append(("reset",))
    return recs


def _degenerate_torso():
    """Torso frame fallbacks: folded spine, unusable shoulders on the first frame, and a 90 deg roll in one frame."""
    def edit(**joints):
        p = _pose()
        for k, v in joints.items():
            p[int(k[1:])] = v
        return p

    folded = edit(j20=(0.0, 0.08, 0.0, 0.95), j4=(-0.19, 0.5, 0.0, 0.3))
    lying = edit(j20=(0.5, 0.0, 0.0, 0.95), j4=(-0.19, 0.5, 0.0, 0.3))
    rolled = edit(j20=(0.5, 0.0, 0.0, 0.95), j4=(0.5, -0.19, 0.0, 0.95), j8=(0.5, 0.19, 0.0, 0.95))
    return [*_timed([folded, _pose(), rolled]), ("reset",), *_timed([lying, _pose(), folded])]


def _timed(frames, dt=1 / 30):
    return [(dt, f) for f in frames]


def _scripts():
    claps = _claps()
    s = {
        "crossed_down_arm_swap": _timed(_crossed_down()[0]),
        "crossed_down_wrist_swap": _timed(_crossed_down(pairs=WRISTS)[0]),
        "crossed_down_wrist_swap_60": _timed(_crossed_down(pairs=WRISTS, n=40, swap_from=16)[0], 1 / 60),
        "crossed_down_clean": _timed(_crossed_down(swap_len=0)[0]),
        "behind_back": _timed(_behind_back()),
        "behind_back_confident": _timed(_behind_back(conf_glued=0.9), 1 / 60),
        "drift_glue": _timed(_drift_glue(0.45)),
        "drift_glue_confident": _timed(_drift_glue(0.80), 1 / 60),
        "spin": _timed(_spin()),
        "whole_body_flip": _timed(_spin(n=30, flips=(range(8, 12),), rate=0.0, pairs=WHOLE)),
        "spin_arms_only": _timed(_spin(flips=(), arms_only=range(14, 17)), 1 / 30),
        "claps": _timed(claps),
        "claps_60": _timed(_claps(period=30), 1 / 60),
        "claps_brisk": _timed(_claps(period=16, closest=0.03)),
        "clap_layers": _timed(_claps(period=16, dz=0.09, closest=0.03)),
        "degenerate_torso": _degenerate_torso(),
        "arm_swap_standing": _timed([_swapped(_pose(), ARMS)] * 3 + [_pose()] * 4),
    }
    for i, g in enumerate(_never_clean_glue()):
        s[f"never_clean_{i}"] = _timed(g)
    for b in (5, 6, 7):
        s[f"x_cross_bounce_{b}"] = _timed(_x_cross(bounce_at=b))
        s[f"x_cross_bounce_right_back_{b}"] = _timed(_x_cross(dz=-0.08, bounce_at=b))
        s[f"x_cross_bounce_elbows_{b}"] = _timed(_x_cross(bounce_at=b, bounce_pairs=ARMS, elbows=0.12))
    return s


# ---------------------------------------------------------------------------------------------- tests


@unittest.skipIf(_estimator_mod is None, "LegacyPSCam_Sensor reference not available")
class TestArmGuardsParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = parity_exe()
        cls.scripts = _scripts()
        cls.runs = {}
        with _LineTrace() as trace:
            for name, recs in cls.scripts.items():
                cls.runs[name] = _run_reference(recs)
            for seed in range(8):
                cls.runs[f"random_{seed}"] = _run_reference(_random_sequence(seed))
        cls.trace = trace
        # One process for everything: the state is cleared by a reset record between the sequences
        nums, total = [], 0
        for n, _ in cls.runs.values():
            nums += [0, *n[1:]]
            total += n[0] + 1
        frames = _run_cli_feed(cls.exe, FLAG, [total, *nums])["frames"]
        assert len(frames) == total
        cls.cpp, at = {}, 0
        for name, (n, _) in cls.runs.items():
            cls.cpp[name] = frames[at + 1:at + 1 + n[0]]
            at += 1 + n[0]

    def _near(self, a, b, msg):
        self.assertEqual(len(a), len(b), msg)
        worst = max((abs(x - y) for x, y in zip(a, b, strict=False)), default=0.0)
        self.assertLessEqual(worst, TOL, f"{msg}: worst {worst:.3g}")

    def test_every_frame_matches(self):
        for name, (_, expected) in self.runs.items():
            streak_carry = 0   # the feed shares one object; Python's flip streak also survives its reset
            for t, (exp, got) in enumerate(zip(expected, self.cpp[name], strict=True)):
                if exp is None:
                    continue
                msg = f"{name}[{t}]"
                self._near(got["joints"], _flat(exp["joints"]), msg + " joints")
                state = list(got["state"])
                if exp["start"] and t == 0:
                    streak_carry = state[2]
                if exp["start"] or streak_carry:
                    # only the start frame of a sequence may still show the previous sequence's streak
                    if state[2] == streak_carry:
                        state[2] = exp["state"][2]
                    streak_carry = 0
                self._near(state, exp["state"], msg + " state")
                if not exp["start"]:
                    f = got["flags"]
                    self.assertEqual([f[0], f[1], f[2], f[6], f[7]], exp["flags"], msg + " flags")

    def test_source_and_replaced_describe_the_output(self):
        """source / replaced / layer_back are enough to rebuild the output from the input."""
        for name, (_, expected) in self.runs.items():
            for t, (exp, got) in enumerate(zip(expected, self.cpp[name], strict=True)):
                if exp is None:
                    continue
                replaced = {1: LEFT, 2: RIGHT}.get(got["flags"][4], ())
                layer = {1: LEFT[1:], 2: RIGHT[1:]}.get(got["flags"][5], ())
                out = [got["joints"][4 * j:4 * j + 4] for j in range(25)]
                for j in range(25):
                    src = list(exp["in"][got["source"][j]])
                    if j in layer:
                        src[2] += got["extra"][1]
                        src[3] = max(0.42, min(src[3], 0.65))
                    if j not in replaced:
                        self._near(out[j], src, f"{name}[{t}] joint {j}")
                    elif got["extra"][0] >= 0.99:
                        self.assertEqual(out[j][3], 0.28)

    def test_every_branch_of_the_reference_ran(self):
        """Guards against a vacuous parity test: all lines of the ported functions executed, with these exceptions."""
        missed = self.trace.missed()
        allowed = ("return", "return joints", "a += 2.0 * math.pi", "a -= 2.0 * math.pi")
        left = {ln: s for ln, s in missed.items() if s not in allowed}
        self.assertEqual(left, {})
        n = {k: 0 for k in ("spin", "arms", "wrists", "elbows", "rep_l", "rep_r", "half", "lay_l", "lay_r", "unlock")}
        for frames in self.cpp.values():
            for g in frames:
                f = g["flags"]
                n["spin"] += f[0]; n["arms"] += f[1]; n["wrists"] += f[2]; n["elbows"] += f[3]
                n["rep_l"] += f[4] == 1; n["rep_r"] += f[4] == 2; n["half"] += g["extra"][0] == 0.5
                n["lay_l"] += f[5] == 1; n["lay_r"] += f[5] == 2; n["unlock"] += f[6] > 0
        self.assertTrue(all(v > 0 for v in n.values()), n)

    # ---- behaviour of the scripted cases (C++ output)

    def test_a_whole_body_flip_takes_the_legs_back_too(self):
        for t in range(8, 12):
            out = self._out("whole_body_flip", t)
            for left, right in WHOLE:
                self.assertLess(out[left][0], out[right][0], f"joints {left}/{right} at frame {t}")

    def _out(self, name, t):
        j = self.cpp[name][t]["joints"]
        return [j[4 * k:4 * k + 4] for k in range(25)]

    def test_crossed_forearms_moving_down_keep_their_identity(self):
        for name, kw in (("crossed_down_arm_swap", {}),):
            frames, truth = _crossed_down(**kw)
            fixed = 0
            for t in range(len(frames)):
                out = self._out(name, t)
                if frames[t] is not truth[t]:
                    fixed += 1
                    self.assertEqual(self.cpp[name][t]["flags"][1], 1, t)
                for j in (6, 10):
                    self.assertLess(math.dist(out[j][:2], truth[t][j][:2]), 1e-6, (name, t, j))
            self.assertEqual(fixed, 5)
        clean = [g["flags"][:5] for g in self.cpp["crossed_down_clean"]]
        self.assertTrue(all(f == [0] * 5 for f in clean), "a clean cross must keep its labels")

    def test_arm_behind_back_is_anchored_and_released(self):
        frames = _behind_back()
        flags = [g["flags"] for g in self.cpp["behind_back"]]
        self.assertTrue(all(f[4] == 1 for f in flags[12:24]), "glued left arm must be held")
        for t in range(12, 24):
            out = self._out("behind_back", t)
            self.assertGreater(out[6][2], 0.08, "the held wrist stays behind the back")
            self.assertEqual(out[10], list(frames[t][10]), "the visible arm is not touched")
        self.assertEqual(self.cpp["behind_back"][24]["extra"][0], 0.5)
        self.assertEqual(flags[25][6], 1)
        self.assertEqual(flags[26][4], 0)

    def test_spin_flip_is_undone(self):
        for t in range(4, 7):
            g = self.cpp["spin"][t]
            self.assertEqual(g["flags"][0], 1)
            true = _pose(yaw=0.13 * t)
            self._near(_flat(self._out("spin", t)[4:12]), _flat(true[4:12]), f"spin[{t}]")
        streaks = [self.cpp["spin"][t]["flags"][0] for t in range(30, 42)]
        self.assertEqual(streaks[:8], [1] * 8, "held for 8 frames")
        self.assertEqual(streaks[8], 0, "then the new orientation is accepted")

    def test_claps_are_untouched(self):
        for name in ("claps", "claps_60"):
            for t, (exp, got) in enumerate(zip(self.runs[name][1], self.cpp[name], strict=True)):
                self.assertEqual(got["flags"][:6], [0] * 6, f"{name}[{t}]")
                self.assertEqual(got["joints"], _flat(exp["in"]), f"{name}[{t}]")

    def test_brisk_claps_follow_the_reference_unless_switched_off(self):
        """
        Known limit of the reference: a brisk clap that closes to a few cm is read as an X-cross bounce and its wrists
        are swapped. The port does the same; set_cross_trajectory_enabled(false) leaves the clap alone.
        """
        fired = sum(e["flags"][2] for e in self.runs["claps_brisk"][1] if not e["start"])
        self.assertGreater(fired, 0)
        self.assertEqual(fired, sum(g["flags"][2] for g in self.cpp["claps_brisk"]))
        nums, expected = self.runs["claps_brisk"]
        out = _run_cli_feed(self.exe, FLAG, [nums[0] + 1, 5, 0, *nums[1:]])["frames"][1:]
        for g, e in zip(out, expected, strict=True):
            self.assertEqual(g["flags"][:6], [0] * 6)
            self.assertEqual(g["joints"], _flat(e["in"]))

    def _hold_limit(self, frames, limit, dt=1 / 30):
        """Runs one sequence with the hold limit (new in C++) on or off; the raw pose is the previous filtered pose."""
        nums = [len(frames) + 1, 6, int(limit), 1, *_flat(frames[0])]
        for prev, cur in zip(frames, frames[1:], strict=False):
            nums += [2, dt, *_flat(cur), *_flat(prev)]
        return [f["flags"][4] for f in _run_cli_feed(self.exe, FLAG, nums)["frames"][1:]]

    def test_hold_limit_lets_go_of_arms_that_are_seen(self):
        """Both arms swung to the left side by side: they overlap in the image, half a metre apart in depth."""
        frames = [_pose()] * 3
        for t in range(60):
            y = 0.30 + 0.30 * math.sin(0.15 * t)
            l_arm = ((-0.36, 0.40, 0.10), (-0.50, y, 0.05), (-0.53, y + 0.06, 0.03))
            r_arm = ((-0.30, 0.38, -0.32), (-0.46, y, -0.33), (-0.50, y + 0.06, -0.34))
            frames.append(_pose(l_arm, r_arm, conf_r=0.45 if t < 6 else 0.88))
        off, on = self._hold_limit(frames, False), self._hold_limit(frames, True)
        self.assertGreater(sum(f != 0 for f in off), 50, "the reference keeps an arm it sees well")
        self.assertTrue(all(on[4:9]), "badly seen: held as before")
        self.assertEqual(on[11:], [0] * len(on[11:]), "seen again: free after the two release frames")

    def test_hold_limit_keeps_the_hidden_arm_held_for_a_moment(self):
        self.assertEqual(self._hold_limit(_behind_back(), True), self._hold_limit(_behind_back(), False))
        back, glued = _behind_back()[8:12], _behind_back()[12:24]
        on = self._hold_limit(back + glued * 5 + back + glued, True)
        held = [i for i, f in enumerate(on) if f]
        self.assertEqual(held[0], 4)
        self.assertAlmostEqual(on[4:64].index(0) / 30, 0.7, delta=0.08)
        self.assertEqual(sum(f != 0 for f in on[4 + on[4:64].index(0):64]), 0, "not again within the same overlap")
        self.assertTrue(all(on[69:]), "the arms came apart: the next overlap is held again")

    def test_hold_limit_does_not_grab_the_same_overlap_again(self):
        """The time counts per overlap: neither a flickering confidence nor one close pair of joints restarts it."""
        l_arm = ((-0.36, 0.40, 0.10), (-0.50, 0.36, 0.05), (-0.53, 0.42, 0.03))
        r_arm = ((-0.30, 0.38, -0.32), (-0.46, 0.36, -0.33), (-0.50, 0.42, -0.34))
        flicker = [_pose()] * 3 + [_pose(l_arm, r_arm, conf_r=(0.66, 0.66, 0.72, 0.73)[t % 4]) for t in range(80)]
        single = [_pose()] * 3 + [_pose(l_arm, r_arm, conf_r=0.74 if t % 6 == 5 else 0.55) for t in range(80)]
        # Left wrist on the right one, elbows 0.30 m apart, forearms parallel (trigger C)
        r_wide = ((0.24, 0.20, -0.05), (0.02, 0.42, -0.10), (-0.03, 0.47, -0.11))
        l_wide = ((-0.06, 0.20, 0.02), (0.01, 0.42, -0.08), (-0.04, 0.47, -0.09))
        wrists = [_pose()] * 3 + [_pose(l_wide, r_wide, conf_l=0.45)] * 80
        for name, frames in (("flicker", flicker), ("single", single), ("wrists", wrists)):
            with self.subTest(name):
                off, on = self._hold_limit(frames, False), self._hold_limit(frames, True)
                self.assertGreater(sum(f != 0 for f in off), 70)
                held = [i for i, f in enumerate(on) if f]
                self.assertGreater(len(held), 0)
                self.assertLessEqual(held[-1] - held[0], 0.7 * 30 + 6, on)
        sparse = self._hold_limit([_pose()] * 3 + [_pose(l_wide, r_wide, conf_l=0.45)] * 12, True, dt=0.2)
        self.assertLessEqual(sum(f != 0 for f in sparse), 5, "0.7 s of real time, also when bodies come slowly")

    def test_non_finite_frame_changes_nothing(self):
        recs = _behind_back()
        good, expected = _run_reference(_timed(recs))
        # the same sequence with broken frames in between must give the same good frames
        size1, size2 = 101, 202
        body, at, nums, keep = good[1:], 0, [], []
        for t in range(len(recs)):
            size = size1 if t == 0 else size2
            chunk = body[at:at + size]
            at += size
            nums += chunk
            keep.append(True)
            if t and t % 3 == 0:
                bad = list(chunk)
                bad[2 + 4 * (0, 4, 6, 11, 20)[t % 5] + t % 4] = NAN if t % 2 else 5e200
                nums += bad
                keep.append(False)
        out = _run_cli_feed(self.exe, FLAG, [len(keep), *nums])["frames"]
        ok = [g for g, k in zip(out, keep, strict=True) if k]
        for t, (g, e) in enumerate(zip(ok, expected, strict=True)):
            self._near(g["joints"], _flat(e["joints"]), f"frame {t}")
            self._near(g["state"], e["state"], f"state {t}")
        for g, k in zip(out, keep, strict=True):
            if not k:
                self.assertEqual(g["flags"][:7], [0] * 7)
        # non-finite previous pose / dt
        p = _flat(_pose())
        out = _run_cli_feed(self.exe, FLAG, [3, 1, *p, 2, NAN, *p, *p, 2, 1 / 30, *p, *([NAN] * 100)])["frames"]
        self.assertTrue(all(g["joints"] == p and None not in g["state"] for g in out))

    def test_blazepose33_adapter(self):
        """33-landmark path = Kinect-25 path through the shared joint map; pinky / thumb stay with their wrist."""
        f32 = lambda c: struct.unpack("f", struct.pack("f", c))[0]  # noqa: E731 - conf is a float in C++
        lm_of = {k: v for k, v in K2LM.items() if 4 <= k <= 11}
        extras = {6: (17, 21), 10: (18, 22)}

        def to33(joints):
            p = [list(j) for j in _base_pose33()]
            for k, lm in lm_of.items():
                x, y, z, c = joints[k]
                p[lm] = [-x, y, z, f32(c)]
            for wr, ids in extras.items():
                x, y, z, c = joints[wr]
                for e, i in enumerate(ids):
                    p[i] = [-x + 0.03 * (e + 1), y - 0.05, z + 0.01 * (e + 1), f32(0.8 * c)]
            return p

        fired = set()
        for name in ("spin", "behind_back", "crossed_down_arm_swap", "clap_layers", "x_cross_bounce_6",
                     "never_clean_1", "arm_swap_standing"):
            poses = [to33(r[1]) for r in self.scripts[name]]
            nums25, expected = _run_reference([(1 / 30, _kinect_from_lm33(p)) for p in poses])
            nums, at = [len(poses)], 1
            prevs = []
            for t in range(len(poses)):
                size = 101 if t == 0 else 202
                prevs.append(nums25[at + 102:at + 202] if t else None)
                at += size
            for t, p in enumerate(poses):
                if t == 0:
                    nums += [3, *_flat(p)]
                else:
                    prev = [prevs[t][4 * k:4 * k + 4] for k in range(25)]
                    q = to33(prev)
                    nums += [4, 1 / 30, *_flat(p), *_flat(q)]
            out = _run_cli_feed(self.exe, FLAG, nums)["frames"]
            for t, (g, e) in enumerate(zip(out, expected, strict=True)):
                w = [g["joints"][4 * k:4 * k + 4] for k in range(33)]
                fl = g["flags"]
                fired |= {i for i in range(6) if fl[i]}
                for k, lm in lm_of.items():
                    x, y, z, c = e["joints"][k]
                    self._near(w[lm][:3], [-x, y, z], f"{name}[{t}] {k}")
                    self.assertAlmostEqual(w[lm][3], c, delta=1e-7)   # float32 storage of conf
                for wr, ids in extras.items():
                    src = g["source"][wr]
                    side = 1 if wr == 6 else 2
                    for e_i, i in enumerate(ids):
                        s = extras[src][e_i]
                        want = [w[K2LM[wr]][c] + poses[t][s][c] - poses[t][K2LM[src]][c] for c in range(3)]
                        self._near(w[i][:3], want, f"{name}[{t}] extra {i}")
                        conf = poses[t][s][3]
                        if fl[4] == side:
                            conf = 0.28 if g["extra"][0] >= 0.99 else max(conf, 0.28)
                        if fl[5] == side:
                            conf = max(0.42, min(conf, 0.65))
                        self.assertAlmostEqual(w[i][3], conf, delta=1e-7)
        self.assertLessEqual({0, 1, 2, 4, 5}, fired)


if __name__ == "__main__":
    unittest.main()
