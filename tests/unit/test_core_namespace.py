"""Enforce the single canonical source and package namespace."""
import ast
import importlib
from pathlib import Path
import pickle
import unittest

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("aircraft", "reference", "ocp", "capability", "execution", "solvers", "utils")
REMOVED_TOOLS = (
    "landing_floor_compare", "landing_floor_track", "landing_hover",
    "landing_manuscript_figures", "landing_mission", "landing_vertical_scene",
    "pentagon_cruise", "stl_visuals", "transition_objectives",
)


class CoreNamespaceTests(unittest.TestCase):
    def test_canonical_modules_and_layout(self):
        source = ROOT / "src"
        self.assertEqual(
            {p.name for p in source.iterdir() if p.is_dir() and (p / "__init__.py").is_file()},
            {"dr_tailsitter"},
        )
        self.assertEqual({p.name for p in (ROOT / "tools").glob("*.py")},
                         {"blender_render_scene.py"})
        for group in GROUPS:
            canonical = source / "dr_tailsitter" / group
            self.assertTrue(canonical.is_dir())
            self.assertFalse((source / group).exists())
            for path in sorted(canonical.glob("*.py")):
                if path.name == "__init__.py":
                    continue
                name = "dr_tailsitter." + group + "." + path.stem
                with self.subTest(module=name):
                    module = importlib.import_module(name)
                    self.assertEqual(Path(module.__file__).resolve(), path.resolve())
        from dr_tailsitter.aircraft.physics import PhysicsConfig
        from dr_tailsitter.aircraft.parameters import default_aero_path
        self.assertIs(type(pickle.loads(pickle.dumps(PhysicsConfig()))), PhysicsConfig)
        self.assertTrue(default_aero_path().is_file())

    def test_no_legacy_imports_in_active_python(self):
        forbidden = set(GROUPS) | set(REMOVED_TOOLS)
        for directory in ("src", "experiments", "tests", "tools"):
            for path in sorted((ROOT / directory).rglob("*.py")):
                parsed = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(parsed):
                    names = []
                    if isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        names = [node.module or ""]
                    for name in names:
                        self.assertNotIn(name.split(".")[0], forbidden,
                                         f"{path.relative_to(ROOT)}:{node.lineno}: {name}")
