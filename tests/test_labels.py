"""Check category rules without importing Flask or downloading weights."""
import ast
import unittest
from pathlib import Path


class LabelTest(unittest.TestCase):
    def test_vehicle_groups(self):
        source = Path(__file__).resolve().parents[1] / "vehicle_counter_app.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == "classify_vehicle")
        namespace = {}
        exec(compile(ast.Module([function], []), str(source), "exec"), namespace)
        for label, group in {"bus": "heavy", "truck": "heavy", "car": "auto",
                             "motorcycle": "auto", "person": "other"}.items():
            with self.subTest(label=label):
                self.assertEqual(namespace["classify_vehicle"](label), group)
