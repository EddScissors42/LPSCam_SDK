"""
The landmark crop turns with the body, as in MediaPipe: the model only knows upright people, and in a crop that was not
turned it read a lean of 30 degrees as 14 and lost the body over 60 degrees.
"""
from __future__ import annotations

import math
import unittest

from tests.test_skalitz_parity import _build_parity_cli, _run_cli


class TestTurnedCrop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = _run_cli(_build_parity_cli(), "--test-turned-crop")

    def test_crop_follows_the_model_points(self):
        for deg, ok, cx, cy, side, rot in self.r["roi"]:
            self.assertEqual((ok, cx, cy), (1, 600, 420), deg)
            self.assertAlmostEqual(side, 750.0, delta=0.01)
            turn = math.degrees(rot) - deg
            self.assertAlmostEqual((turn + 180.0) % 360.0 - 180.0, 0.0, delta=0.01)

    def test_silhouette_lands_where_the_crop_was_taken(self):
        u, v = (0.40 - 0.5) * 640, (0.25 - 0.5) * 640   # the blob, from the crop centre
        for deg, _total, gx, gy, cells, bx, by in self.r["blob"]:
            a = math.radians(deg)
            x, y = 640 + math.cos(a) * u - math.sin(a) * v, 400 + math.sin(a) * u + math.cos(a) * v
            self.assertLess(math.hypot(gx - x, gy - y), 2.0, deg)
            self.assertLess(math.hypot(bx - x, by - y), 2.0, deg)
            self.assertGreater(cells, 100)

    def test_no_turn_is_the_plain_crop(self):
        self.assertLess(self.r["plain_diff"], 2e-3)

    def test_still_at_rest_and_quick_in_motion(self):
        self.assertLess(self.r["shake"], 0.35)
        self.assertLess(self.r["late_deg"], 4.0)
        self.assertEqual(self.r["nan_drops_axis"], 1)


if __name__ == "__main__":
    unittest.main()
