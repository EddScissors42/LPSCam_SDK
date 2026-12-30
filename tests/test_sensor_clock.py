"""
SensorClock (native/common/sensor_clock.hpp): frame timestamps on the OV580 counter instead of the USB arrival time.
Runs `skalitz_parity_cli.exe --feed-sensor-clock` on simulated arrivals: whole 4 ms transfers plus thread wake-up delay.
"""
from __future__ import annotations

import math
import random
import subprocess
import unittest

from tests.test_skalitz_parity import parity_exe

DELAY = 0.006       # constant part of the arrival delay (s)


def arrivals(seed: int, fps: float = 60.0, seconds: float = 20.0, hz: float = 48e6, drop: float = 0.0,
             ppm: float = 0.0) -> list[tuple[int, int, float]]:
    """(counter, arrival in us, true time in s) per frame. The counter starts near 2^32, so it wraps."""
    rng = random.Random(seed)
    phase, out, last = rng.random() * 0.004, [], 0.0
    for i in range(int(fps * seconds)):
        if drop and rng.random() < drop:
            continue
        t = i / fps
        usb = math.ceil((t + DELAY - phase) / 0.004) * 0.004 + phase
        host = max(usb + min(0.012, rng.expovariate(1 / 0.0005)), last + 1e-4)
        last = host
        out.append((int(4.2e9 + t * hz * (1 + ppm * 1e-6)) & 0xFFFFFFFF, int(1e9 + host * 1e6), t))
    return out


def rms_us(stamps: list[int], frames: list[tuple[int, int, float]], start: int) -> float:
    """RMS error of the spacing between consecutive frames."""
    err = [(stamps[i] - stamps[i - 1]) - (frames[i][2] - frames[i - 1][2]) * 1e6 for i in range(start, len(frames))]
    return math.sqrt(sum(e * e for e in err) / len(err))


class TestSensorClock(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exe = parity_exe()

    def run_clock(self, frames) -> list[tuple[int, int, float]]:
        text = "\n".join(f"{p} {h}" for p, h, *_ in frames)
        r = subprocess.run([str(self.exe), "--feed-sensor-clock"], input=text, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = [(int(a), int(b), float(c)) for a, b, c in (line.split() for line in r.stdout.splitlines())]
        self.assertEqual(len(rows), len(frames))
        for (t, *_), (prev, *_) in zip(rows[1:], rows, strict=False):
            self.assertGreater(t, prev)
        for (t, *_), f in zip(rows, frames, strict=True):
            self.assertLessEqual(t, f[1])
        return rows

    def test_removes_the_arrival_jitter(self):
        cases = {"60 fps": {}, "30 fps": {"fps": 30.0}, "1 MHz counter": {"hz": 1e6}, "dropped frames": {"drop": 0.05},
                 "clock 200 ppm off": {"ppm": 200.0}}
        for name, kw in cases.items():
            for seed in range(6):
                with self.subTest(name, seed=seed):
                    frames = arrivals(seed, **kw)
                    rows = self.run_clock(frames)
                    stamps = [r[0] for r in rows]
                    start = next(i for i, f in enumerate(frames) if f[2] > 3.0)
                    raw = rms_us([f[1] for f in frames], frames, start)
                    self.assertTrue(all(r[1] for r in rows[start:]))
                    self.assertGreater(raw, 700.0)
                    self.assertLess(rms_us(stamps, frames, start), 60.0)
                    # Tied to the earliest arrivals: the offset to the true time stays put
                    late = [s - 1e9 - f[2] * 1e6 for s, f in zip(stamps, frames, strict=True) if f[2] > 8.0]
                    self.assertLess(max(late) - min(late), 2500.0)
                    self.assertLess(max(late), DELAY * 1e6 + 2500.0)

    def test_one_late_delivery_does_not_move_the_clock(self):
        frames = arrivals(1)
        i = 900
        for k in range(4):      # 60 ms hiccup: four frames delivered together
            frames[i + k] = (frames[i + k][0], frames[i + 3][1] + k * 200, frames[i + k][2])
        stamps = [r[0] for r in self.run_clock(frames)]
        self.assertLess(rms_us(stamps[i - 5:i + 20], frames[i - 5:i + 20], 1), 60.0)

    def test_unusable_counter_falls_back_to_the_arrival_time(self):
        for pts in (lambda i: 0, lambda i: 7, lambda i: (i * 7919 * 104729) & 0xFFFFFFFF):
            frames = [(pts(i), f[1], f[2]) for i, f in enumerate(arrivals(2, seconds=6.0))]
            rows = self.run_clock(frames)
            self.assertTrue(all(abs(r[0] - f[1]) < 30000 for r, f in zip(rows, frames, strict=True)))

    def test_recovers_after_a_counter_restart(self):
        a = arrivals(3, seconds=8.0)
        b = [(p - 3_000_000_000 & 0xFFFFFFFF, h + 9_000_000, t + 9.0) for p, h, t in arrivals(4, seconds=8.0)]
        frames = a + b
        rows = self.run_clock(frames)
        start = next(i for i, f in enumerate(frames) if f[2] > 12.0)
        self.assertTrue(all(r[1] for r in rows[start:]))
        self.assertLess(rms_us([r[0] for r in rows], frames, start), 60.0)


if __name__ == "__main__":
    unittest.main()
