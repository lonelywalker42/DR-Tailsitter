"""Aerodynamic data loads from the public JSON and reproduces the declared shapes."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from dr_tailsitter.aircraft.parameters import load_model_bundle  # noqa: E402


class AeroDataTests(unittest.TestCase):
    def test_bundle_loads_from_json(self):
        params, aero, manifest = load_model_bundle()
        self.assertEqual(manifest["schema"], "dr-tailsitter-aero-v1")
        self.assertEqual(manifest["source_kind"], "aero_json")
        self.assertEqual(aero.cDfit.size, 12)
        self.assertEqual(aero.elevator_rad.size, 11)
        self.assertGreater(aero.domain.alpha_max_rad, aero.domain.alpha_min_rad)

    def test_elevator_table_is_monotone(self):
        _params, aero, _manifest = load_model_bundle()
        self.assertTrue(all(aero.dcm[i] < aero.dcm[i + 1] for i in range(aero.dcm.size - 1)))


if __name__ == "__main__":
    unittest.main()
