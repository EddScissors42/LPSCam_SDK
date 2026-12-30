"""
Python-vs-C++ parity of `native/skalitz_cpp/wrist_flow.hpp` and `arm_stereo_rescue.hpp`.

Reference: the live `LegacyPSCam_Sensor/skalitz` classes (WristOpticalFlowTracker, SessionBodyCache appearance,
StereoDepthEngine) and cv2, on synthetic YUY2 frames. The C++ side runs through `--feed-wrist_flow` of
`skalitz_parity_cli.exe` (or the executable named by LPSCAM_PORT_EXE). Skips without LegacyPSCam_Sensor or cv2.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_skalitz_parity import _legacy_module, parity_exe  # noqa: E402

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

FLAG = "--feed-wrist_flow"
EXACT = 1e-6
# cv2.matchTemplate correlates in float32 (error ~1e-6 of the ZNCC); the sub-pixel parabola and Z^2 / fb amplify it
RESCUE_TOL = 1e-5


def _run(numbers, images) -> list:
    text = " ".join(repr(float(v)) if math.isfinite(v) else "1e307" for v in numbers)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "images.bin"
        with path.open("wb") as fh:
            for img in images:
                fh.write(np.ascontiguousarray(img).tobytes())
        env = dict(os.environ, LPSCAM_WRIST_FLOW_IMAGES=str(path))
        proc = subprocess.run([str(parity_exe()), FLAG], input=text, capture_output=True, text=True, timeout=60, env=env)
    if proc.returncode != 0 or proc.stderr.strip():
        raise RuntimeError(f"{FLAG} rc={proc.returncode}: {proc.stderr[:500]}")
    return json.loads(proc.stdout)["out"]


def _texture(rng, h, w, blur=2.0, lo=30, hi=225):
    t = cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), blur)
    t = (t - t.min()) / max(1e-6, float(t.max() - t.min()))
    return (lo + t * (hi - lo)).astype(np.uint8)


def _yuv(bgr):
    b, g, r = (float(c) for c in bgr)
    y = 0.257 * r + 0.504 * g + 0.098 * b + 16
    return y, -0.148 * r - 0.291 * g + 0.439 * b + 128, 0.439 * r - 0.368 * g - 0.071 * b + 128


class _Scene:
    """Textured room, shirt and two hands. Positions are normalised centres in the raw image."""

    SHIRT = (150, 60, 30)
    SKIN = (110, 150, 215)
    GLOVE = (60, 190, 70)

    def __init__(self, w, h, seed, left_hand=SKIN, right_hand=SKIN):
        rng = np.random.default_rng(seed)
        self.w, self.h = w, h
        s = w / 640.0
        self.bg = _texture(rng, h, w, 2.5 * s, 60, 170)
        self.r = int(round(17 * s)) // 2 * 2
        self.tex = [_texture(rng, 2 * self.r, 2 * self.r, 1.8 * s, 0, 90).astype(np.float32) - 45 for _ in range(2)]
        self.shirt_tex = _texture(rng, h, w, 2.0 * s, 0, 40).astype(np.float32) - 20
        self.colors = (left_hand, right_hand)

    def yuy2(self, hands, torso=(0.40, 0.30, 0.60, 0.70)):
        w, h = self.w, self.h
        y = self.bg.astype(np.float32).copy()
        uv = np.full((h, w // 2, 2), 128, np.float32)
        x0, y0, x1, y1 = int(torso[0] * w) // 2 * 2, int(torso[1] * h), int(torso[2] * w) // 2 * 2, int(torso[3] * h)
        cy, cu, cv = _yuv(self.SHIRT)
        y[y0:y1, x0:x1] = cy + self.shirt_tex[y0:y1, x0:x1]
        uv[y0:y1, x0 // 2:x1 // 2] = (cu, cv)
        for pos, tex, color in zip(hands, self.tex, self.colors, strict=True):
            if pos is None:
                continue
            cx, cyy = int(round(pos[0] * w)) // 2 * 2, int(round(pos[1] * h))
            a0, a1, b0, b1 = max(0, cx - self.r), min(w, cx + self.r), max(0, cyy - self.r), min(h, cyy + self.r)
            if a1 <= a0 or b1 <= b0:
                continue
            ly, lu, lv = _yuv(color)
            y[b0:b1, a0:a1] = ly + tex[b0 - cyy + self.r:b1 - cyy + self.r, a0 - cx + self.r:a1 - cx + self.r]
            uv[b0:b1, a0 // 2:a1 // 2] = (lu, lv)
        out = np.empty((h, w, 2), np.uint8)
        out[:, :, 0] = np.clip(y, 0, 255)
        out[:, 0::2, 1] = np.clip(uv[:, :, 0], 0, 255)
        out[:, 1::2, 1] = np.clip(uv[:, :, 1], 0, 255)
        return out


def _sample_bgr(yuy2):
    """The image Python hands to the wrist flow: BGR, at most 640 px wide."""
    bgr = cv2.cvtColor(yuy2, cv2.COLOR_YUV2BGR_YUY2)
    h, w = bgr.shape[:2]
    return cv2.resize(bgr, (640, h * 640 // w), interpolation=cv2.INTER_AREA) if w > 640 else bgr


def _pose(net_l, net_r, conf_l=0.95, conf_r=0.95, hand_conf=0.95, sh=(0.58, 0.42), sh_y=0.32, hip_y=0.68, rng=None):
    """(33 x (x, y, conf) float32, Kinect-25 joints in the Python frame) of a frontal dancer."""
    p = np.full((33, 3), 0.5, np.float32)
    p[:, 2] = 0.95
    p[0] = (0.5, 0.2, 0.95)
    p[11], p[12] = (sh[0], sh_y, 0.95), (sh[1], sh_y, 0.95)
    p[23], p[24] = (0.55, hip_y, 0.95), (0.45, hip_y, 0.95)
    for wrist, hand, elbow, shoulder, pos, conf in ((15, 19, 13, 11, net_l, conf_l), (16, 20, 14, 12, net_r, conf_r)):
        p[wrist] = (pos[0], pos[1], conf)
        p[hand] = (pos[0], pos[1] + 0.01, conf)
        p[elbow] = (0.5 * (pos[0] + p[shoulder][0]), 0.5 * (pos[1] + p[shoulder][1]), 0.95)
    k2lm = {3: 0, 4: 11, 5: 13, 6: 15, 7: 19, 8: 12, 9: 14, 10: 16, 11: 20, 12: 23, 16: 24}
    joints = [(0.0, 0.0, 2.0, 0.9)] * 25
    q = np.nan_to_num(p, nan=0.5)
    for k, j in k2lm.items():
        jit = rng.normal(0, 0.004, 3) if rng is not None else (0.0, 0.0, 0.0)
        joints[k] = (-(float(q[j][0]) - 0.5) * 2.4 + jit[0], (0.6 - float(q[j][1])) * 1.5 + jit[1], 2.0 + jit[2], float(q[j][2]))
    for k, (a, b) in {0: (12, 16), 20: (4, 8)}.items():   # hip and shoulder centres
        joints[k] = tuple(0.5 * (joints[a][c] + joints[b][c]) for c in range(4))
    joints[7] = (*joints[7][:3], float(np.float32(hand_conf)))
    joints[11] = (*joints[11][:3], float(np.float32(hand_conf)))
    return p, joints


def _landmarks(p):
    return [SimpleNamespace(x=float(a), y=float(b), visibility=float(c), presence=1.0) for a, b, c in p]


@unittest.skipIf(cv2 is None, "cv2 / numpy not installed")
class WristFlowParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = _legacy_module("skalitz.kinematics.arm_surgery")
        cls.cache = _legacy_module("skalitz.kinematics.body_cache")
        cls.stereo = _legacy_module("skalitz.vision.stereo_matcher")
        if cls.arm is None or cls.cache is None or cls.stereo is None:
            raise unittest.SkipTest("LegacyPSCam_Sensor reference not available")

    # -------------------------------------------------------------------------------------------- images and LK

    def test_luma_images_are_byte_identical(self):
        rng = np.random.default_rng(1)
        trk = self.arm.WristOpticalFlowTracker()
        numbers, images, want = [], [], []
        for w, h in ((1280, 800), (640, 400), (320, 192), (320, 200)):
            for kind in range(2):
                raw = rng.integers(0, 256, (h, w, 2), dtype=np.uint8) if kind else _Scene(w, h, 3).yuy2([(0.7, 0.5), (0.3, 0.5)])
                sample = _sample_bgr(raw)
                numbers += [w, h]
                images.append(raw)
                want.append([zlib.crc32(np.ascontiguousarray(trk._extract_luma_320(sample)).tobytes()),
                             zlib.crc32(np.ascontiguousarray(trk._snapshot_luma_fast(sample)).tobytes())])
        self.assertEqual(_run([2, len(images), *numbers], images), want)

    def test_lucas_kanade_matches_cv2(self):
        rng = np.random.default_rng(2)
        numbers, images, want = [1, 24], [], []
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        for t in range(24):
            w, h = ((320, 200), (320, 192), (40, 36))[0 if t < 18 else (1 if t < 22 else 2)]
            a = _texture(rng, h, w, float(rng.uniform(0.6, 5.0)))
            ang, sc = float(rng.normal(0, 2.0)), float(rng.uniform(0.97, 1.03))
            m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
            m[:, 2] += rng.uniform(-9, 9, 2)
            b = cv2.warpAffine(a, m, (w, h), borderMode=cv2.BORDER_REFLECT)
            if t % 4 == 3:
                b = np.clip(b.astype(np.int16) + rng.integers(-12, 13, b.shape), 0, 255).astype(np.uint8)
            if t % 6 == 5:
                a[: h // 2] = 90   # untextured half: the eigenvalue test must reject it
            pts = np.column_stack([rng.uniform(0, w, 40), rng.uniform(0, h, 40)]).astype(np.float32)
            pts[:4] = ((0, 0), (w - 1, h - 1), (3.5, h - 2), (w - 2.25, 4))
            f, sf, _ = cv2.calcOpticalFlowPyrLK(a, b, pts[:, None], None, winSize=(15, 15), maxLevel=2, criteria=crit)
            r, sr, _ = cv2.calcOpticalFlowPyrLK(b, a, f, None, winSize=(15, 15), maxLevel=2, criteria=crit)
            numbers += [w, h, 40, *pts.ravel().tolist()]
            images += [a, b]
            want.append((f[:, 0], sf[:, 0], r[:, 0], sr[:, 0]))
        got = _run(numbers, images)
        err, lost = [], 0
        for g, (f, sf, r, sr) in zip(got, want, strict=True):
            for i, (gf, x, y, gr, bx, by) in enumerate(g):
                self.assertEqual((gf, gr), (int(sf[i]), int(sr[i])))
                lost += 1 - gf
                if gf:
                    err.append(math.hypot(x - f[i, 0], y - f[i, 1]))
                    if gr:
                        err.append(math.hypot(bx - r[i, 0], by - r[i, 1]))
        err = np.array(err)
        print(f"\n[wrist_flow] LK vs cv2: {err.size} tracks, max {err.max():.2e} px, p99 {np.percentile(err, 99):.2e} px, "
              f"rejected by both {lost}")
        self.assertGreater(lost, 20)
        self.assertGreater(err.size, 1200)
        self.assertLessEqual(err.max(), EXACT)

    # -------------------------------------------------------------------------------------------- refine

    def _compare(self, frames, use_appearance=True, blazepose=False, shared=False):
        """frames: (yuy2, landmarks 33x3, joints 25). Returns event counts; asserts equality on every frame."""
        trk = self.arm.WristOpticalFlowTracker()
        body = self.cache.SessionBodyCache()
        numbers, images, want = [3, len(frames)], [], []
        for raw, p, joints in frames:
            sample = _sample_bgr(raw)
            lms = _landmarks(p)
            body.observe(joints, lms)
            body.observe_a_pose(joints, lms, frame_bgr=sample, dt=1 / 30)
            app = body.appearance
            out = trk.refine(sample, lms, list(joints), appearance=app if use_appearance else None)
            want.append(dict(out=out, skipped=trk.last_flow_skipped, swapped=trk.last_optical_unswapped,
                             sides=trk.last_assisted_sides,
                             app=(app.samples, app.revalidations, app.locked, app.skin_vs_shirt_dist, app.left_vs_right_dist)))
            h, w = raw.shape[:2]
            numbers += [w, h, use_appearance, blazepose, shared, body.just_locked_a_pose, *np.asarray(p, float).ravel().tolist()]
            for j in joints:
                numbers += list(j)
            images.append(raw)
        got = _run(numbers, images)
        counts = dict(skipped=0, flow=0, swapped=0, assist=0, colour=0, slip=0, locked=0, reval=0, frames=len(frames))
        worst = 0.0
        for t, (g, e) in enumerate(zip(got, want, strict=True)):
            self.assertEqual((bool(g["skipped"]), bool(g["swapped"])), (e["skipped"], e["swapped"]), f"frame {t}")
            self.assertEqual(tuple(s for s, a in zip(("left", "right"), g["assist"], strict=True) if a), e["sides"], f"frame {t}")
            self.assertEqual((g["app"][0], g["app"][1], bool(g["app"][2])), e["app"][:3], f"frame {t}")
            for a, b in zip(g["app"][3:], e["app"][3:], strict=True):
                # sqrt(1 - sum) turns float32 rounding of the sum into ~3e-4 near distance 0: compare the squares
                self.assertAlmostEqual(a * a, b * b, delta=EXACT, msg=f"frame {t} palette")
            d = np.abs(np.array(g["joints"]) - np.array(e["out"], dtype=float))
            worst = max(worst, float(d.max()))
            self.assertLessEqual(float(d[:, 3].max()), EXACT, f"frame {t} conf")
            self.assertLessEqual(float(d.max()), EXACT, f"frame {t}")
            counts["skipped"] += g["skipped"]
            counts["flow"] += not g["skipped"]
            counts["swapped"] += g["swapped"]
            counts["assist"] += g["assist"].count(1)
            counts["colour"] += g["assist"].count(2)
            counts["slip"] += sum(g["slip"])
        counts["locked"], counts["reval"] = int(got[-1]["app"][2]), got[-1]["app"][1]
        counts["worst_m"] = worst
        return counts

    def _script(self, w, h, seed, **hands):
        """Arms open (palette, A-pose lock), calm, exchanged labels, blur, shirt slip, a wrist leaving the image."""
        scene = _Scene(w, h, seed, **hands)
        rng = np.random.default_rng(seed)
        frames = []

        def add(true_l, true_r, net_l=None, net_r=None, **kw):
            frames.append((scene.yuy2([true_l, true_r]), *_pose(net_l or true_l, net_r or true_r, rng=rng, **kw)))

        for i in range(44):   # A-pose
            add((0.74 + 0.0005 * (i % 3), 0.52), (0.26, 0.52))
        # exchange for 4 frames while the hands drift
        for i in range(8):
            l, r = (0.72 - 0.012 * i, 0.50), (0.28 + 0.012 * i, 0.50 - 0.004 * i)
            add(l, r, *((r, l) if 2 <= i <= 5 else (l, r)))
        # fast blurred move: the network lags and loses confidence
        l, r = (0.66, 0.50), (0.34, 0.47)
        for i in range(8):
            l, r = (l[0] + 0.02, l[1] - 0.012), (r[0] - 0.006, r[1] + 0.01)
            c = (0.45, 0.54, 0.56, 0.30, 0.10, 0.45, 0.57, 0.62)[i]
            lag = (0.0, 0.012, 0.024, 0.036, 0.048, 0.03, 0.045, 0.02)[i]
            add(l, r, (l[0] - lag, l[1] + 0.6 * lag), (r[0] + 0.4 * lag, r[1]), conf_l=c, conf_r=min(0.95, c + 0.15), hand_conf=c)
        # left wrist slips onto the shirt while the hand rests just beside it, with and without a flow track
        for i in range(8):
            hand = (0.565, 0.50)
            gone = i % 2 == 0
            add(hand, (0.25, 0.5), (0.998, 0.5) if gone else (0.527, 0.50), conf_l=0.9 if gone else 0.55)
        for i in range(4):
            add((0.56, 0.5), (0.25, 0.5), (0.52 + 0.002 * i, 0.50), conf_l=0.5)
        for i in range(3):    # both leave, then come back
            add((0.7, 0.5), (0.3, 0.5), (1.2, 0.5), (float("nan"), 0.5) if i == 1 else (-0.1, 0.5))
        for _ in range(10):
            add((0.74, 0.52), (0.26, 0.52))
        return frames

    def test_scripted_sequence_1280x800(self):
        c = self._compare(self._script(1280, 800, 11))
        print(f"\n[wrist_flow] scripted 1280x800: {c}")
        for key in ("skipped", "flow", "swapped", "assist", "colour", "slip", "locked", "reval"):
            self.assertGreater(c[key], 0, key)

    def test_scripted_sequence_other_modes(self):
        c = self._compare(self._script(640, 400, 12), blazepose=True)
        self.assertGreater(c["swapped"] * c["assist"] * c["colour"], 0)
        c = self._compare(self._script(640, 400, 13), use_appearance=False, shared=True)
        self.assertGreater(c["swapped"] * c["assist"], 0)
        self.assertEqual(c["slip"], 0)
        self._compare(self._script(320, 192, 14), shared=True)

    def test_different_sleeves_widen_the_swap_limit(self):
        """Wrists 0.55..0.72 between straight and swapped are exchanged only with left/right colour evidence."""
        scene_kw = dict(left_hand=_Scene.GLOVE)
        scene = _Scene(640, 400, 21, **scene_kw)
        frames = [(scene.yuy2([(0.74, 0.52), (0.26, 0.52)]), *_pose((0.74, 0.52), (0.26, 0.52))) for _ in range(8)]
        for f in np.linspace(0.0, 0.5, 12):
            still = (scene.yuy2([(0.70, 0.5), (0.30, 0.5)]), *_pose((0.70, 0.5), (0.30, 0.5)))
            # labels exchanged, positions pulled back toward their old side by f: swapped / straight = f / (1 - f)
            l, r = (0.30 + 0.4 * f, 0.5), (0.70 - 0.4 * f, 0.5)
            # both hands are really there too (a colour match at the reported spot needs it)
            img = scene.yuy2([(0.70, 0.5), (0.30, 0.5)])
            patch = scene.yuy2([(r[0], 0.5), (l[0], 0.5)])
            h, w = img.shape[:2]
            for x in (l[0], r[0]):
                a = int(x * w) // 2 * 2
                img[int(0.44 * h):int(0.56 * h), a - 8:a + 8] = patch[int(0.44 * h):int(0.56 * h), a - 8:a + 8]
            frames += [still, (img, *_pose(l, r))]
        with_color, without = self._compare(frames), self._compare(frames, use_appearance=False)
        print(f"\n[wrist_flow] sleeves: swaps with colour {with_color['swapped']}, without {without['swapped']}")
        self.assertGreater(with_color["swapped"], without["swapped"])
        self.assertGreater(without["swapped"], 0)

    def test_random_sequences(self):
        total = {}
        for seed in range(4):
            rng = np.random.default_rng(100 + seed)
            scene = _Scene(640, 400, 100 + seed, left_hand=_Scene.GLOVE if seed % 2 else _Scene.SKIN)
            frames = [(scene.yuy2([(0.74, 0.52), (0.26, 0.52)]), *_pose((0.74, 0.52), (0.26, 0.52))) for _ in range(4)]
            pos = np.array([[0.7, 0.5], [0.3, 0.5]])
            vel = np.zeros((2, 2))
            for _ in range(70):
                vel = 0.8 * vel + rng.normal(0, 0.012, (2, 2))
                pos = np.clip(pos + vel, 0.06, 0.94)
                net = pos + rng.normal(0, 0.012, (2, 2))
                if rng.random() < 0.15:
                    net = net[::-1]
                if rng.random() < 0.06:
                    net[rng.integers(2)] = (rng.choice((-0.02, 1.03)), 0.5)
                elif rng.random() < 0.15:
                    net[0] = (rng.uniform(0.44, 0.56), rng.uniform(0.36, 0.64))
                c = rng.uniform(0.2, 1.0, 2) if rng.random() < 0.6 else (0.95, 0.95)
                frames.append((scene.yuy2([tuple(pos[0]), tuple(pos[1])]),
                               *_pose(tuple(net[0]), tuple(net[1]), conf_l=c[0], conf_r=c[1], hand_conf=rng.uniform(0.2, 1),
                                      sh=(0.58, 0.42) if rng.random() < 0.8 else (0.52, 0.48), rng=rng)))
            for k, v in self._compare(frames, blazepose=bool(seed & 2), shared=bool(seed & 1)).items():
                total[k] = max(total.get(k, 0), v) if k == "worst_m" else total.get(k, 0) + v
        print(f"\n[wrist_flow] random: {total}")
        for key in ("skipped", "flow", "swapped", "assist", "slip"):
            self.assertGreater(total[key], 5, key)

    def test_non_finite_input_leaves_no_trace(self):
        """A frame of NaN / infinity between good ones: the next frames are finite and like the run without it."""
        scene = _Scene(640, 400, 41)
        def record(raw, p, joints):
            return [640, 400, 1, 0, 0, 0, *np.asarray(p, float).ravel().tolist(), *[c for j in joints for c in j]], raw
        good = []
        for i in range(12):
            x = 0.70 - 0.01 * i
            conf = 0.95 if i < 6 else 0.35
            good.append(record(scene.yuy2([(x, 0.5), (0.3, 0.5)]), *_pose((x + (0.02 if i > 5 and i % 2 else 0), 0.5), (0.3, 0.5), conf, conf)))
        p, joints = _pose((0.65, 0.5), (0.3, 0.5), 0.3, 0.3)
        p[:, 2] = np.nan
        p[13:23, 0] = np.inf
        bad = record(good[5][1], p, [(math.nan, math.inf, math.nan, math.nan)] * 25)
        runs = []
        for seq in (good, good[:6] + [bad] + good[6:]):
            runs.append(_run([3, len(seq), *[v for r in seq for v in r[0]]], [r[1] for r in seq]))
        clean, dirty = runs[0], runs[1][:6] + runs[1][7:]
        for t, (a, b) in enumerate(zip(clean, dirty, strict=True)):
            self.assertFalse(any(c is None for j in b["joints"] for c in j))
            if t < 6:
                self.assertEqual(a["joints"], b["joints"], f"frame {t}")
            else:   # the bad frame has no wrist points, so the tracks restart one frame later
                self.assertLess(np.abs(np.array(a["joints"]) - np.array(b["joints"]))[:, :3].max(), 0.05, f"frame {t}")
        self.assertTrue(any(any(b["assist"]) for b in dirty[7:]))

    # -------------------------------------------------------------------------------------------- stereo rescue

    def test_occluded_arm_rescue(self):
        arms = {5: 13, 6: 15, 9: 14, 10: 16}
        rng = np.random.default_rng(7)
        counts = dict(rescued=0, cached=0, live=0, none=0)
        numbers, images, want = [], [], []
        eng = self.stereo.StereoDepthEngine()
        clock = [100.0]
        n = 90
        with mock.patch.object(self.stereo, "time", SimpleNamespace(perf_counter=lambda: clock[0])):
            tri_joints = None
            for t in range(n):
                primary_left = t < n * 2 // 3   # the PS4 Camera order first, then the other one
                if t == n * 2 // 3:
                    eng = self.stereo.StereoDepthEngine()
                    clock[0] += 5.0
                w, h = (1280, 800) if t % 15 == 14 else (640, 400)
                z = float(rng.uniform(1.2, 3.4))
                fb = 815.0 * w / 1280 * self.stereo.PS4_STEREO_BASELINE_M
                disp = int(round(fb / (z + rng.uniform(-0.6, 0.6))))
                phase = t % 3   # 0: clean frame, 1..2: arms half hidden
                clock[0] += 0.03 if t % 9 else 0.9   # the patch expires now and then
                if phase == 0 or tri_joints is None or w == 1280:
                    pri = _texture(rng, h, w, 1.2)
                    p = np.full((33, 3), 0.5, np.float32)
                    for lm_id in arms.values():
                        p[lm_id] = (rng.uniform(0.2, 0.8), rng.uniform(0.1, 0.9), rng.uniform(0.6, 1.0) if phase == 0 else 0.4)
                    if t % 10 == 0:
                        p[13][:2] = (0.004, 0.5)
                else:
                    pri = images[-1].copy() if images[-1].shape == (h, w) else _texture(rng, h, w, 1.2)
                    p = p.copy()
                    for lm_id in arms.values():
                        p[lm_id][2] = rng.uniform(0.05, 0.6)
                    if t % 5 == 1:    # repetitive cloth: many equal peaks
                        pri = np.tile(_texture(rng, 8, 8, 0.8), (h // 8, w // 8))
                v_off = int(rng.integers(-2, 3))
                step = -disp if primary_left else disp
                sec = np.roll(np.roll(pri, step, axis=1), v_off, axis=0)
                sec = np.clip(sec.astype(np.int16) + rng.integers(-6, 7, sec.shape), 0, 255).astype(np.uint8)
                if phase and t % 5 == 2:   # the arm is covered in the primary eye only
                    pri = _texture(rng, h, w, 1.2)
                j2d = {k: (float(p[m][0]) * w, float(p[m][1]) * h, float(p[m][2])) for k, m in arms.items()}
                off_rows = float(rng.uniform(-1.4, 1.4)) + v_off
                eng.vertical_offset_px = -off_rows if primary_left else off_rows   # Python: v_left - v_right
                left, right = (pri, sec) if primary_left else (sec, pri)
                eye = "left" if primary_left else "right"
                existing = {k: (0, 0, 0, float(rng.choice((0.3, 0.9), p=(0.85, 0.15)))) for k in arms}
                got = eng.rescue_occluded_arm_depth(left, right, j2d, existing, z, primary_eye=eye)
                want.append(got)
                fresh = {k: (0, k) in eng._arm_patch_cache and clock[0] - eng._arm_patch_cache[(0, k)][1] <= 0.65 for k in arms}
                counts["rescued"] += len(got)
                counts["cached"] += sum(fresh[k] for k in got)
                counts["live"] += sum(not fresh[k] for k in got)
                # Python fills the patch cache inside the ordinary triangulation
                tri_joints = {k: v for k, v in j2d.items() if v[2] >= 0.6}
                off = eng.vertical_offset_px
                tri = eng.triangulate_sparse_joints(left, right, tri_joints, primary_eye=eye)
                eng.vertical_offset_px = off
                numbers += [w, h, primary_left, z, off_rows, clock[0], *p.astype(float).ravel().tolist()]
                for k in arms:
                    numbers += [k in tri, tri[k][3] / j2d[k][2] if k in tri else 0.0]
                numbers += [existing[k][3] for k in arms]
                images += [sec, pri]   # C++: the template eye is always the "right" plane
        out = _run([4, n, *numbers], images)
        worst = 0.0
        for t, (g, e) in enumerate(zip(out, want, strict=True)):
            for (valid, x, y, z, conf, _cached), k in zip(g, arms, strict=True):
                self.assertEqual(bool(valid), k in e, f"frame {t} joint {k}")
                if valid:
                    d = max(abs(a - b) for a, b in zip((x, y, z, conf), e[k], strict=True))
                    worst = max(worst, d)
                    self.assertLessEqual(d, RESCUE_TOL, f"frame {t} joint {k}")
                else:
                    counts["none"] += 1
        print(f"\n[wrist_flow] rescue: {counts}, worst difference {worst:.2e}")
        for key in ("cached", "live", "none"):
            self.assertGreater(counts[key], 5, key)

    def test_rescue_after_the_cpp_matcher(self):
        """StereoMatcherCpp -> remember -> rescue_yuy2: covered arms get the depth of their clean patch back."""
        w, h, disp = 1280, 800, 33
        rng = np.random.default_rng(17)
        y = _texture(rng, h, w, 1.2)
        def yuy2(luma):
            return np.stack([luma, np.full_like(luma, 128)], axis=2)
        clean = np.full((33, 3), 0.5, np.float32)
        clean[:, 2] = 0.95
        for j, pos in {11: (0.58, 0.3), 12: (0.42, 0.3), 23: (0.55, 0.6), 24: (0.45, 0.6),
                       13: (0.62, 0.42), 14: (0.38, 0.42), 15: (0.60, 0.55), 16: (0.36, 0.55)}.items():
            clean[j][:2] = pos
        hidden = clean.copy()
        hidden[13:17, 2] = 0.4
        covered = y.copy()
        for j in range(13, 17):
            u, v = int(clean[j][0] * w), int(clean[j][1] * h)
            covered[v - 25:v + 25, u - 25:u + 25] = _texture(rng, 50, 50, 1.2)
        out = _run([6, w, h, *clean.astype(float).ravel(), *hidden.astype(float).ravel()],
                   [yuy2(np.roll(y, -disp, axis=1)), yuy2(y), yuy2(covered)])
        z = 815.0 * self.stereo.PS4_STEREO_BASELINE_M / disp
        self.assertEqual(out[0][0], 4)
        self.assertAlmostEqual(out[0][1], z, delta=0.02)
        for valid, zj, conf in out[1:]:
            self.assertEqual(valid, 1)
            self.assertAlmostEqual(zj, z, delta=0.02)
            self.assertAlmostEqual(conf, 0.85, delta=EXACT)   # not 0.4 * ZNCC

    # -------------------------------------------------------------------------------------------- cost

    def test_cost_at_1280x800(self):
        scene = _Scene(1280, 800, 31)
        a = scene.yuy2([(0.70, 0.50), (0.30, 0.50)])
        b = scene.yuy2([(0.715, 0.49), (0.29, 0.505)])
        p, _ = _pose((0.70, 0.50), (0.30, 0.50))
        r = _run([5, 1280, 800, 400, *p.astype(float).ravel().tolist()], [a, b])[0]
        print("\n[wrist_flow] 1280x800 ms per frame (best batch, mean): " +
              ", ".join(f"{k} {r[k + '_ms'][0]:.3f} / {r[k + '_ms'][1]:.3f}" for k in ("calm", "flow", "rescue")))
        self.assertEqual(r["flows"], 400)
        self.assertLess(r["flow_ms"][0], 5.0)   # sanity bound for loaded test machines; the target is < 1 ms


if __name__ == "__main__":
    unittest.main()
