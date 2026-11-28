"""Saved reference cases load and reproduce the archived durations."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.studies.capability import load_reference, physics  # noqa: E402


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        config = ROOT / "configs/studies/capability/20261127-lf-dtc-80N.json"
        self.spec = json.loads(config.read_text(encoding="utf-8"))

    def test_min_time_duration(self):
        reference = load_reference(self.spec, "shortest_time__forward", physics(self.spec))
        self.assertAlmostEqual(reference.Tf_s, 2.344256, places=4)

    def test_min_height_duration(self):
        reference = load_reference(self.spec, "height_integral__forward", physics(self.spec))
        self.assertAlmostEqual(reference.Tf_s, 2.647628, places=4)


if __name__ == "__main__":
    unittest.main()
