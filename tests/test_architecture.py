"""Guard the acyclic dependency direction between the unified subpackages."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "memt_stack"

ALLOWED = {
    "matrix_memory": set(),
    "snapshot_store": {"matrix_memory"},
    "inference": {"matrix_memory", "snapshot_store"},
    "training": {"inference", "matrix_memory", "snapshot_store"},
}


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = node.module.split(".")
            if len(parts) >= 2 and parts[0] == "memt_stack":
                yield parts[1]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if len(parts) >= 2 and parts[0] == "memt_stack":
                    yield parts[1]


class DependencyDirectionTest(unittest.TestCase):
    def test_subpackages_only_depend_on_lower_layers(self):
        for package, allowed in ALLOWED.items():
            for path in (SOURCE / package).rglob("*.py"):
                for dependency in _imports(path):
                    with self.subTest(package=package, file=str(path), dependency=dependency):
                        self.assertIn(
                            dependency,
                            allowed | {package},
                            f"{package} must not import memt_stack.{dependency}",
                        )

    def test_subpackages_exist(self):
        for package in ALLOWED:
            with self.subTest(package=package):
                self.assertTrue((SOURCE / package / "__init__.py").is_file())


if __name__ == "__main__":
    unittest.main()
