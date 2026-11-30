"""The cruise-to-touchdown reference builds, lands at the target altitude and tracks stably."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from dr_tailsitter.missions import landing as lm  # noqa: E402
from dr_tailsitter.execution.landing import tvlqr_gains, rollout  # noqa: E402
from experiments.config import make_physics  # noqa: E402


def physics():
    model = json.loads((ROOT / "configs/tasks/transition_shortest_time.json").read_text(encoding="utf-8"))
    model["physics"] = {**model.get("physics", {}), "thrust_max_N": 80.0}
    return make_physics(ROOT, model)


class LandingMissionTests(unittest.TestCase):
    def test_landing_table_rejects_all_invalid_inverse_samples(self):
        reference = Mock()
        reference.samples_at_times.return_value = [
            {"inverse_status": "numerical_failure"},
            {"inverse_status": "numerical_failure"},
        ]
        with self.assertRaisesRegex(ValueError, "no valid inverse samples.*numerical_failure"):
            lm.landing_table(reference, np.array([0.0, 1.0]))

    def test_landing_table_rejects_empty_reference(self):
        reference = Mock()
        reference.samples_at_times.return_value = []
        with self.assertRaisesRegex(ValueError, "no samples"):
            lm.landing_table(reference, np.array([], dtype=float))

    def test_reference_reaches_target_altitude(self):
        p = physics()
        duration = lm.solve_duration(p, h_target=1.0, h0=50.0, v0=20.0, v1=16.0, gamma1_deg=-4.0)
        reference, times = lm.build_reference(p, duration, v0=20.0, v1=16.0, gamma1_deg=-4.0,
                                              h0=50.0, target_x=700.0, h_target=1.0)
        self.assertAlmostEqual(reference.at_time(times[-1])["h_m"], 1.0, delta=0.1)
        self.assertAlmostEqual(reference.at_time(times[-1])["px_m"], 700.0, delta=0.5)

    def test_tracking_stays_bounded_and_lands_near_target(self):
        p = physics()
        duration = lm.solve_duration(p, h_target=1.0, h0=50.0, v0=20.0, v1=16.0, gamma1_deg=-4.0)
        reference, times = lm.build_reference(p, duration, v0=20.0, v1=16.0, gamma1_deg=-4.0,
                                              h0=50.0, target_x=700.0, h_target=1.0)
        table, states, commands, _repaired = lm.landing_table(reference, times)
        gains = tvlqr_gains(p, states, commands)
        perturbation = (0.5, math.radians(-0.5), math.radians(1.0), 0.01, 0.0, 0.0)
        trace = rollout(p, times, states, commands, gains, perturbation=perturbation,
                           start_xy=(float(table["px_m"][0]), float(table["h_m"][0])))
        crossing = trace["h"] <= 1.0
        self.assertTrue(bool(crossing.any()), "the vehicle never reaches the target altitude")
        index = int(crossing.argmax())
        self.assertLess(abs(float(trace["V"][index] - trace["V_ref"][index])), 2.0)
        self.assertLess(abs(float(trace["x"][index]) - 700.0), 80.0)


if __name__ == "__main__":
    unittest.main()
