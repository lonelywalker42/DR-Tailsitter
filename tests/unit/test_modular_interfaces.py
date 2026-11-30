"""Unified source-checkout CLI and task module contracts."""
import importlib
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
from dr_tailsitter.__main__ import COMMANDS
from dr_tailsitter.paths import ROOT as MODULE_ROOT


class ModularInterfacesTests(unittest.TestCase):
    def test_paths_and_command_modules(self):
        self.assertEqual(ROOT, MODULE_ROOT)
        self.assertEqual(set(COMMANDS), {
            "landing-mission", "landing-hover", "landing-floor-compare",
            "landing-floor-track", "pentagon-cruise", "transition-objectives",
            "stl-visuals", "landing-vertical-scene", "landing-manuscript-figures",
            "capability",
        })
        for command, target in COMMANDS.items():
            with self.subTest(command=command):
                module = importlib.import_module(target)
                self.assertTrue(callable(module.main))

    def test_unified_cli_help(self):
        for args in (["--help"], *([command, "--help"] for command in COMMANDS)):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, "-m", "dr_tailsitter", *args],
                                        cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)
