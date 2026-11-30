"""Level-flight trim at the reference cruise speed matches the archived value."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from experiments.config import make_physics  # noqa: E402


class TrimTests(unittest.TestCase):
    def test_trim_at_18_mps(self):
        model = json.loads((ROOT / "configs/tasks/transition_shortest_time.json").read_text(encoding="utf-8"))
        model["physics"] = {**model.get("physics", {}), "thrust_max_N": 80.0}
        physics = make_physics(ROOT, model)
        query = physics.constant((18.0, 0.0), (0.0, 1.0))
        self.assertTrue(
            query.feasible,
            f"trim status={query.status}; error={query.error_type}: {query.error_message}; "
            f"reason={getattr(query.result, 'reason', None)}",
        )
        self.assertAlmostEqual(query.result.thrust_N, 26.2366, places=3)
        self.assertAlmostEqual(math.degrees(query.result.theta_rad), 18.4766, places=3)


if __name__ == "__main__":
    unittest.main()
