"""
BodyPacer (native/common/body_pacer.hpp): bodies reach the game at the 30 Hz of a Kinect v2, whatever the tracking rate.
Legacy Lab skips its gesture / energy update when two bodies are less than 20 ms apart.
"""
from __future__ import annotations

import math
import random
import statistics
import subprocess
import unittest

from tests.test_skalitz_parity import parity_exe

T0 = 5_000_000


def move(t_us: float) -> float:
    return math.sin(2 * math.pi * 1.5 * t_us * 1e-6)    # a 1.5 Hz swing


class TestBodyPacer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exe = parity_exe()

    def run_pacer(self, poses, hz=30):
        """poses: (ts_us, x, body_id) -> per pose None or (ts, x, body_id, visibility)."""
        text = f"{hz}\n" + "\n".join(f"{t} {x:.6f} {b}" for t, x, b in poses)
        r = subprocess.run([str(self.exe), "--feed-body-pacer"], input=text, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = []
        for line in r.stdout.splitlines():
            if line == "-":
                out.append(None)
                continue
            t, x, ix, depth, b, v = line.split()
            self.assertEqual((x, x), (ix, depth))
            out.append((int(t), float(x), int(b), float(v)))
        self.assertEqual(len(out), len(poses))
        return out

    def stream(self, times, **kw):
        poses = [(int(T0 + t), move(int(T0 + t)), 1) for t in times]
        return poses, self.run_pacer(poses, **kw)

    def check(self, poses, out, max_err=0.02):
        pub = [o for o in out if o]
        gaps = [b[0] - a[0] for a, b in zip(pub, pub[1:], strict=False)]
        self.assertGreaterEqual(min(gaps), 29_000)
        for p, o in zip(poses, out, strict=True):
            if o:
                self.assertLessEqual(o[0], p[0])                    # never in the future
                self.assertLess(p[0] - o[0], 34_000)                # nor older than one step
                self.assertAlmostEqual(o[1], move(o[0]), delta=max_err)  # the pose belongs to its time
        return pub, gaps

    def test_60_fps_is_every_second_pose_untouched(self):
        rng = random.Random(1)
        for fps in (59.8, 60.0, 60.2):
            poses, out = self.stream([i * 1e6 / fps + rng.uniform(-300, 300) for i in range(1200)])
            self.assertTrue(all((o is not None) == (i % 2 == 0) for i, o in enumerate(out)), fps)
            self.assertTrue(all(o[0] == p[0] and o[1] == round(p[1], 6) for p, o in zip(poses, out, strict=True) if o))

    def test_30_fps_and_slower_pass_through(self):
        for fps in (30.1, 30.0, 25.0, 15.0):
            poses, out = self.stream([i * 1e6 / fps for i in range(300)])
            self.assertEqual([o and o[0] for o in out], [p[0] for p in poses], fps)

    def test_uneven_inference_is_steady_30_hz(self):
        frame = 1e6 / 60
        rng = random.Random(3)
        patterns = {
            "17/33 ms": [i * frame for k in range(300) for i in (3 * k, 3 * k + 1)],
            "17/17/33 ms": [i * frame for k in range(300) for i in (4 * k, 4 * k + 1, 4 * k + 2)],
            "45 fps": [i * 1e6 / 45 for i in range(900)],
            "50 fps": [i * 1e6 / 50 for i in range(900)],
            "random skips": sorted({i * frame for i in range(1200) if rng.random() < 0.75}),
        }
        for name, times in patterns.items():
            with self.subTest(name):
                poses, out = self.stream(times)
                pub, gaps = self.check(poses, out, max_err=0.06)
                self.assertAlmostEqual(statistics.median(gaps), 33_333, delta=500)
                rate = (len(pub) - 1) / (pub[-1][0] - pub[0][0]) * 1e6
                self.assertGreater(rate, 26.0 if name == "random skips" else 29.0)

    def test_hole_restarts_without_a_stale_pose(self):
        times = [i * 1e6 / 45 for i in range(90)]
        for hole in (100_000, 200_000, 900_000):
            poses, out = self.stream(times + [times[-1] + hole + t for t in times])
            self.check(poses, out, max_err=0.45)
            self.assertIsNotNone(out[90])

    def test_clock_going_back_starts_over(self):
        poses = [(T0 + i * 16_667, 0.0, 1) for i in range(20)] + [(1000 + i * 16_667, 0.0, 1) for i in range(20)]
        out = self.run_pacer(poses)
        self.assertEqual([o and o[0] for o in out[20:23]], [1000, None, 1000 + 2 * 16_667])

    def test_another_body_is_never_blended(self):
        poses = [(T0 + int(i * 1e6 / 45), 0.0 if i < 45 else 1.0, 1 if i < 45 else 2) for i in range(90)]
        self.assertEqual({(o[1], o[2]) for o in self.run_pacer(poses) if o}, {(0.0, 1), (1.0, 2)})

    def test_lost_body_is_published_as_lost(self):
        poses = [(T0 + int(i * 1e6 / 45), 1.0 if i < 45 else 0.0, 1 if i < 45 else 0) for i in range(90)]
        out = [o for p, o in zip(poses, self.run_pacer(poses), strict=True) if o and p[2] == 0]
        self.assertTrue(out and all(o[2] == 0 for o in out))

    def test_confidence_is_the_newest(self):
        poses, out = self.stream([i * 1e6 / 45 for i in range(90)])
        for i, o in enumerate(out):
            if o:
                self.assertEqual(o[3], 0.75 if i % 2 == 0 else 0.25)

    def test_zero_publishes_every_pose(self):
        poses, out = self.stream([i * 1e6 / 60 for i in range(60)], hz=0)
        self.assertEqual([o and o[0] for o in out], [p[0] for p in poses])


if __name__ == "__main__":
    unittest.main()
