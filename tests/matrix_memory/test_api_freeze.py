"""M8: the public API surface is frozen and every frozen name is documented."""

import inspect
import re
import unittest
from pathlib import Path

import numpy as np

import memt_stack.matrix_memory
import memt_stack.matrix_memory.adapters as adapters

ROOT = Path(__file__).resolve().parents[2] / "components" / "matrix_memory"
FREEZE_LIST = ROOT / "docs" / "api_surface_v2.0.txt"
API_REFERENCE = ROOT / "docs" / "api.md"
SPEC_V2 = ROOT / "docs" / "spec" / "v2.0" / "MatrixMemory_Specification_v2.0.md"

VALID_LEVELS = frozenset({"stable", "experimental"})
PRIVATE_NAMES = (
    "PageInfo",
    "PageFragment",
    "PageResolver",
    "ObjectRecord",
    "PlanningLease",
    "DeferredReadyWindow",
)
REQUIRED_SPEC_SECTIONS = (
    "### 8.4",
    "### 8.6",
    "### 8.7",
    "## 13.",
    "## 14.",
    "## 15.",
)


def load_freeze_list(path=FREEZE_LIST):
    """Return ``{qualified name: level}`` parsed from the freeze list."""
    entries = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            name, level = line.split("\t")
        except ValueError:  # pragma: no cover - guarded by test_freeze_list_levels_are_valid
            raise AssertionError(f"line {number} is not '<name><TAB><level>': {raw!r}") from None
        if name in entries:
            raise AssertionError(f"line {number} repeats {name}")
        entries[name] = level
    return entries


def exported_names():
    """Return the qualified names exported from ``gmmr`` and ``memt_stack.matrix_memory.adapters``."""
    return {f"memt_stack.matrix_memory.{name}" for name in memt_stack.matrix_memory.__all__} | {
        f"memt_stack.matrix_memory.adapters.{name}" for name in adapters.__all__
    }


def surface_diff(frozen, exported):
    """Return ``(missing, extra)``; both sets are relative to the freeze list."""
    missing = set(exported) - set(frozen)
    extra = set(frozen) - set(exported)
    return missing, extra


def documented_targets(text):
    return {match.group(1) for match in re.finditer(r"^::: (\S+)", text, re.MULTILINE)}


def undocumented_names(frozen, text):
    stable = {name for name, level in frozen.items() if level == "stable"}
    return sorted(stable - documented_targets(text))


class FreezeListTests(unittest.TestCase):
    def test_all_matches_freeze_list(self):
        frozen = load_freeze_list()
        missing, extra = surface_diff(frozen, exported_names())
        self.assertEqual(
            (sorted(missing), sorted(extra)),
            ([], []),
            "the freeze list must match __all__ in both directions "
            f"(undocumented exports: {sorted(missing)}; stale entries: {sorted(extra)})",
        )

    def test_surface_diff_reports_both_directions(self):
        # Self-check: a broken implementation that always returns empty sets must fail.
        frozen = {"memt_stack.matrix_memory.Runtime": "stable"}
        missing, extra = surface_diff(
            frozen, {"memt_stack.matrix_memory.Runtime", "memt_stack.matrix_memory.NewThing"}
        )
        self.assertIn("memt_stack.matrix_memory.NewThing", missing)
        self.assertEqual(extra, set())
        missing, extra = surface_diff(
            frozen | {"memt_stack.matrix_memory.Gone": "stable"},
            {"memt_stack.matrix_memory.Runtime"},
        )
        self.assertIn("memt_stack.matrix_memory.Gone", extra)
        self.assertEqual(missing, set())

    def test_freeze_list_levels_are_valid(self):
        path = FREEZE_LIST
        seen = set()
        for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            with self.subTest(line=number):
                parts = line.split("\t")
                self.assertEqual(len(parts), 2, f"line {number} must be '<name><TAB><level>'")
                name, level = parts
                self.assertIn(level, VALID_LEVELS)
                self.assertTrue(name.startswith("memt_stack.matrix_memory."), name)
                self.assertNotIn(name, seen, f"{name} is listed twice")
                seen.add(name)

    def test_public_names_resolve(self):
        for name in sorted(load_freeze_list()):
            with self.subTest(name=name):
                target = memt_stack.matrix_memory
                for part in name.split(".")[2:]:
                    target = getattr(target, part)
                module = getattr(target, "__module__", name.rsplit(".", 1)[0])
                self.assertFalse(
                    module.startswith("memt_stack.matrix_memory._"),
                    f"{name} leaks a private module",
                )

    def test_private_names_are_not_exported(self):
        for name in PRIVATE_NAMES:
            with self.subTest(name=name):
                self.assertNotIn(name, memt_stack.matrix_memory.__all__)
                self.assertFalse(
                    hasattr(memt_stack.matrix_memory, name),
                    f"memt_stack.matrix_memory.{name} must not be re-exported",
                )

    def test_every_stable_name_has_api_reference(self):
        missing = undocumented_names(load_freeze_list(), API_REFERENCE.read_text(encoding="utf-8"))
        self.assertEqual(missing, [], f"stable names without an API reference entry: {missing}")

    def test_undocumented_names_are_reported(self):
        # Self-check: an empty implementation would silently accept missing entries.
        missing = undocumented_names(
            {
                "memt_stack.matrix_memory.Runtime": "stable",
                "memt_stack.matrix_memory.NotThere": "stable",
            },
            "::: memt_stack.matrix_memory.Runtime\n",
        )
        self.assertEqual(missing, ["memt_stack.matrix_memory.NotThere"])

    def test_adapters_namespace_is_stable(self):
        frozen = load_freeze_list()
        self.assertEqual(len(adapters.__all__), 26)
        stable = [
            name
            for name in adapters.__all__
            if frozen[f"memt_stack.matrix_memory.adapters.{name}"] == "stable"
        ]
        self.assertEqual(len(stable), 15)
        for name in stable:
            with self.subTest(name=name):
                self.assertEqual(frozen[f"memt_stack.matrix_memory.adapters.{name}"], "stable")

    def test_managed_runtime_keyword_contract(self):
        cases = {
            "open": ("device", "budget", "storage"),
            "create_matrix": ("chunks",),
            "execute_update": ("sources", "options", "successor_regions", "stream"),
            "close": ("wait",),
        }
        for method, keywords in cases.items():
            signature = inspect.signature(getattr(memt_stack.matrix_memory.Runtime, method))
            for keyword in keywords:
                with self.subTest(method=method, keyword=keyword):
                    self.assertEqual(
                        signature.parameters[keyword].kind, inspect.Parameter.KEYWORD_ONLY
                    )

    def test_update_spi_remains_explicitly_experimental(self):
        frozen = load_freeze_list()
        for name in ("UpdateOperator", "UpdateExecutionOptions", "UpdateSpec", "UpdateResult"):
            self.assertEqual(frozen[f"memt_stack.matrix_memory.adapters.{name}"], "experimental")
        options = adapters.UpdateExecutionOptions()
        self.assertEqual(
            (options.schedule, options.ready_window, options.pipeline_depth), ("fifo", 8, 1)
        )
        for schedule in ("fifo", "vabp", "ve-vabp"):
            for depth in (1, 2):
                self.assertEqual(
                    adapters.UpdateExecutionOptions(
                        schedule=schedule, pipeline_depth=depth
                    ).schedule,
                    schedule,
                )

    def test_frozen_counts(self):
        frozen = load_freeze_list()
        levels = list(frozen.values())
        self.assertEqual(len(memt_stack.matrix_memory.__all__), 79)
        self.assertEqual(levels.count("stable"), 69)
        self.assertEqual(levels.count("experimental"), 36)


class ReduceContractTests(unittest.TestCase):
    def test_reduce_stays_sequential(self):
        """Q9: the overlapped executor must not change reduction order or results."""
        runtime = memt_stack.matrix_memory.Runtime.open(device="cpu")
        data = np.arange(64, dtype=np.float32).reshape(8, 8)
        descriptor = memt_stack.matrix_memory.MatrixDescriptor(
            dtype="float32",
            shape=(8, 8),
            page_shape=(4, 4),
            layout=memt_stack.matrix_memory.LayoutDescriptor("api-freeze", (0, 1), 0),
        )
        try:
            handle = runtime.create_matrix(descriptor, data)
            sequential = memt_stack.matrix_memory.StreamingExecutor(runtime).reduce(
                handle, memt_stack.matrix_memory.SumReducer()
            )
            with memt_stack.matrix_memory.OverlappedStreamingExecutor(runtime) as executor:
                overlapped = executor.reduce(handle, memt_stack.matrix_memory.SumReducer())
            self.assertEqual(overlapped.value, sequential.value)
            self.assertEqual(overlapped.value, float(np.sum(data, dtype=np.float64)))
            self.assertEqual(overlapped.report.tiles_processed, sequential.report.tiles_processed)
        finally:
            runtime.close()


class SpecificationTests(unittest.TestCase):
    def test_spec_v2_documents_exist(self):
        text = SPEC_V2.read_text(encoding="utf-8")
        for section in REQUIRED_SPEC_SECTIONS:
            with self.subTest(section=section):
                self.assertIn(section, text)


if __name__ == "__main__":
    unittest.main()
