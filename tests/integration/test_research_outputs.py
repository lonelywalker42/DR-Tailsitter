"""Exercise the refactored CLI through real output generation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class ResearchOutputsTests(unittest.TestCase):
    def run_cli(self, command, *args):
        env = dict(os.environ, MPLBACKEND="Agg")
        result = subprocess.run(
            [sys.executable, "-m", "dr_tailsitter", command, *map(str, args)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-8000:])
        return result.stdout

    def test_cruise_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "cruise"
            self.run_cli("pentagon-cruise", "--output", out)
            for suffix in (".npz", ".png", ".pdf", ".svg"):
                self.assertGreater(out.with_suffix(suffix).stat().st_size, 0)
            report = json.loads((out.parent / "pentagon_cruise_report.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(report["lap_time_s"], 152.58, delta=3.0)
            self.assertLess(report["cross_track_max_m"], 15.0)

    def test_landing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "landing"
            self.run_cli("landing-mission", "--output", out)
            for suffix in (".npz", ".png", ".pdf"):
                self.assertGreater(out.with_suffix(suffix).stat().st_size, 0)
            self.assertGreater((out.parent / "landing_mission_attitudes.png").stat().st_size, 0)
            report = json.loads((out.parent / "landing_mission_report.json").read_text(encoding="utf-8"))
            baseline = json.loads((ROOT / "docs/data/landing_mission_20261128/report.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(report["duration_s"], baseline["duration_s"], delta=0.05)
            self.assertAlmostEqual(report["touchdown_xy"][0], baseline["touchdown_xy"][0], delta=2.0)
            self.assertAlmostEqual(report["touchdown_xy"][1], baseline["touchdown_xy"][1], delta=0.05)
            self.assertEqual(report["reference_repaired_nodes"], baseline["reference_repaired_nodes"])

    def test_saved_transition_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "transition"
            self.run_cli("transition-objectives", "--output", out, "--count", 51, "--poses-3d")
            self.assertGreater(out.with_suffix(".png").stat().st_size, 0)
            self.assertGreater(out.with_name("transition_poses3d.png").stat().st_size, 0)

    def test_archived_scene_regeneration_without_blender(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self.run_cli("landing-vertical-scene", "--no-render", "--outdir", out)
            archived = ROOT / "docs/data/landing_vertical_blender_20261129"
            for name in ("hover", "floor"):
                actual = json.loads((out / name / "scene.json").read_text(encoding="utf-8"))
                expected = json.loads((archived / f"scene_{name}.json").read_text(encoding="utf-8"))
                self.assertEqual(actual["target"], expected["target"])
                self.assertEqual(actual["nose_axis"], expected["nose_axis"])
                self.assertEqual(len(actual["frames"]), len(expected["frames"]))
                for key in ("x", "z", "theta"):
                    np.testing.assert_allclose([f[key] for f in actual["frames"]],
                                               [f[key] for f in expected["frames"]],
                                               rtol=1e-9, atol=1e-8)
