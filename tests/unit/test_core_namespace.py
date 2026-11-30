"""Canonical package layout and compatibility aliases must not duplicate module identity."""
import importlib
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("aircraft", "reference", "ocp", "capability", "execution", "solvers", "utils")


class CoreNamespaceTests(unittest.TestCase):
    def test_all_legacy_submodules_are_canonical(self):
        for group in GROUPS:
            canonical = ROOT / "src/dr_tailsitter" / group
            self.assertTrue(canonical.is_dir())
            for path in sorted(canonical.glob("*.py")):
                if path.name == "__init__.py":
                    continue
                name = group + "." + path.stem
                with self.subTest(module=name):
                    old = importlib.import_module(name)
                    new = importlib.import_module("dr_tailsitter." + name)
                    self.assertIs(old, new)
                    self.assertEqual(Path(new.__file__).resolve(), path.resolve())

    def test_legacy_first_and_canonical_first_in_fresh_interpreters(self):
        for first, second in (("aircraft.physics", "dr_tailsitter.aircraft.physics"),
                              ("dr_tailsitter.aircraft.physics", "aircraft.physics")):
            with self.subTest(first=first):
                source = (
                    "import importlib, pickle;"
                    f"a=importlib.import_module({first!r});"
                    f"b=importlib.import_module({second!r});"
                    "assert a is b;"
                    "assert a.PhysicsConfig is b.PhysicsConfig;"
                    "assert type(pickle.loads(pickle.dumps(a.PhysicsConfig()))) is b.PhysicsConfig;"
                    "from dr_tailsitter.aircraft.parameters import default_aero_path;"
                    "assert default_aero_path().is_file()"
                )
                completed = subprocess.run([sys.executable, "-c", source], cwd=ROOT,
                                           capture_output=True, text=True, timeout=30)
                self.assertEqual(completed.returncode, 0, completed.stderr)
