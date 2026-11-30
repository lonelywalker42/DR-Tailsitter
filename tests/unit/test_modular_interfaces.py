"""Compatibility of source-checkout CLI and the extracted task modules."""
import importlib
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tools")]
from dr_tailsitter.__main__ import COMMANDS
from dr_tailsitter.paths import ROOT as MODULE_ROOT


class ModularInterfacesTests(unittest.TestCase):
    def test_paths_and_legacy_imports(self):
        self.assertEqual(ROOT, MODULE_ROOT)
        for command, target in COMMANDS.items():
            with self.subTest(command=command):
                module = importlib.import_module(target)
                self.assertTrue(callable(module.main))
                if command != "capability":
                    legacy = importlib.import_module(command.replace("-", "_"))
                    self.assertIs(legacy, module)

    def test_legacy_and_unified_cli_help(self):
        for command in COMMANDS:
            variants = [[sys.executable, "-m", "dr_tailsitter", command, "--help"]]
            if command != "capability":
                variants.append([sys.executable, str(ROOT / "tools" / (command.replace("-", "_") + ".py")), "--help"])
            for argv in variants:
                with self.subTest(argv=argv):
                    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage:", result.stdout)
