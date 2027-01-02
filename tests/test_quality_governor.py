"""
QualityGovernor (native/tracking/quality_governor.hpp): when the body loop sheds secondary work and when it takes it back.
The budget is the 33.3 ms of a body at 30 Hz: over 30 ms for 1 s goes up, under 20 ms for 3 s goes down.
"""
from __future__ import annotations

import subprocess
import unittest

from tests.test_skalitz_parity import parity_exe


class TestQualityGovernor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exe = parity_exe()

    def levels(self, frames):
        """frames: (now_s, work_ms) -> the level after each one."""
        r = subprocess.run([str(self.exe), "--feed-quality-governor"], capture_output=True, text=True, timeout=30,
                           input="\n".join(f"{t:.6f} {ms:.4f}" for t, ms in frames))
        self.assertEqual(r.returncode, 0, r.stderr)
        out = [int(x) for x in r.stdout.split()]
        self.assertEqual(len(out), len(frames))
        return out

    @staticmethod
    def stretch(parts, t0=100.0):
        """parts: (seconds, work_ms or f(t)) at the pace a 60 fps camera and that cost allow."""
        out, t = [], t0
        for seconds, cost in parts:
            end = t + seconds
            while t < end:
                ms = cost(t) if callable(cost) else cost
                t += max(1 / 60, ms / 1000)
                out.append((t, ms))
        return out

    def changes(self, frames):
        lv = self.levels(frames)
        prev, out = 0, []
        for (t, _), v in zip(frames, lv, strict=True):
            if v != prev:
                out.append((round(t - 100.0, 2), v))
                prev = v
        return out

    def test_a_pc_that_keeps_up_is_never_touched(self):
        self.assertEqual(self.changes(self.stretch([(20, 15.0)])), [])
        self.assertEqual(self.changes(self.stretch([(20, 29.0)])), [])   # 34 poses/s: still over 30 Hz

    def test_overload_sheds_work_after_a_second(self):
        ch = self.changes(self.stretch([(5, 15.0), (10, 40.0)]))
        self.assertEqual([v for _, v in ch], [1])
        self.assertGreater(ch[0][0], 6.0)
        self.assertLess(ch[0][0], 7.5)

    def test_a_spike_changes_nothing(self):
        self.assertEqual(self.changes(self.stretch([(5, 15.0), (0.2, 90.0), (5, 15.0), (0.3, 60.0), (5, 15.0)])), [])

    def test_quality_comes_back_after_three_calm_seconds(self):
        ch = self.changes(self.stretch([(5, 40.0), (12, 12.0)]))
        self.assertEqual([v for _, v in ch], [1, 0])
        self.assertGreaterEqual(ch[1][0] - 5.0, 3.0)
        self.assertLess(ch[1][0] - 5.0, 4.5)

    def test_a_load_that_only_fits_at_level_one_does_not_swing(self):
        """35 ms with everything on and 18 ms at level 1: each failed try to go back waits twice as long."""
        frames, t, level = [], 100.0, 0
        while t < 220.0:
            ms = 35.0 if level == 0 else 18.0
            t += max(1 / 60, ms / 1000)
            frames.append((t, ms))
            if len(frames) % 15 == 0:            # follow the governor every quarter of a second
                level = self.levels(frames)[-1]
        ch = [t for t, v in self.changes(frames) if v == 0]
        waits = [b - a for a, b in zip(ch, ch[1:], strict=False)]
        self.assertGreaterEqual(len(waits), 2)
        self.assertLessEqual(len(ch), 6)
        self.assertEqual(waits, sorted(waits))
        self.assertGreater(waits[-1], 2 * waits[0])

    def test_a_hole_in_the_video_starts_over(self):
        a = self.stretch([(5, 40.0)])
        b = self.stretch([(0.9, 40.0)], t0=a[-1][0] + 5.0)
        lv = self.levels(a + b)
        self.assertEqual(lv[len(a) - 1], 1)
        self.assertEqual(set(lv[len(a):]), {0})

    def test_a_very_slow_frame_is_not_a_hole(self):
        self.assertEqual(self.levels(self.stretch([(8, 400.0)]))[-1], 1)

    def test_garbage_is_ignored(self):
        good = self.stretch([(5, 40.0)])
        self.assertEqual(self.levels([*good, (good[-1][0] + 0.03, -5.0)])[-1], 1)


if __name__ == "__main__":
    unittest.main()
