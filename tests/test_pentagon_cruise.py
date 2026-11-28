"""The five-leg cruise closes one lap with small cross-track error."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tools")]

import pentagon_cruise  # noqa: E402


class CruiseTests(unittest.TestCase):
    def test_one_lap(self):
        run = pentagon_cruise.simulate()
        trace = run["trace"]
        self.assertIsNotNone(run["lap_time_s"], "the lap did not finish")
        self.assertLess(abs(run["lap_time_s"] - 152.58), 3.0)
        self.assertLess(float(abs(trace["cross_track"]).max()), 15.0)
        self.assertLess(math.hypot(float(trace["x"][-1]), float(trace["y"][-1])), 2.0)


if __name__ == "__main__":
    unittest.main()
