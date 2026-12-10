import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from memt_stack.matrix_memory import AdapterLoadError, LayoutDescriptor, MatrixDescriptor, Runtime
from memt_stack.matrix_memory.adapters.conformance import run_conformance
from memt_stack.matrix_memory.adapters.contract import (
    MemoryDescriptor,
    NumericalPolicy,
    OperatorDescriptor,
    ResourceProfile,
)
from memt_stack.matrix_memory.adapters.reference import (
    CopyOperation,
    PageAlignedPolicy,
    ReferenceAdapter,
    ReferenceContract,
)
from memt_stack.matrix_memory.adapters.registry import AdapterInfo, load, registry

REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE = REPO_ROOT / "src" / "memt_stack"
TESTS = REPO_ROOT / "tests" / "matrix_memory"


class _BrokenEntryPoint:
    name = "broken"
    value = "not_a_module:Adapter"

    def load(self):
        raise ImportError("MemT is not installed")


class _ReferenceEntryPoint:
    name = "reference"
    value = "memt_stack.matrix_memory.adapters.reference:ReferenceAdapter"

    def load(self):
        return ReferenceAdapter


class RegistryTests(unittest.TestCase):
    def test_registry_lists_entry_point_targets(self):
        infos = registry(entry_points=[_ReferenceEntryPoint()])
        self.assertEqual(len(infos), 1)
        self.assertIsInstance(infos[0], AdapterInfo)
        self.assertEqual(infos[0].name, "reference")
        self.assertTrue(infos[0].target.endswith("ReferenceAdapter"))

    def test_load_instantiates_adapter(self):
        adapter = load("reference", entry_points=[_ReferenceEntryPoint()])
        self.assertEqual(adapter.name, "reference")

    def test_missing_entry_point_is_explicit(self):
        with self.assertRaises(AdapterLoadError) as caught:
            load("memt", entry_points=[_ReferenceEntryPoint()])
        self.assertIn("memt", str(caught.exception))

    def test_broken_entry_point_is_explicit(self):
        with self.assertRaises(AdapterLoadError) as caught:
            load("broken", entry_points=[_BrokenEntryPoint()])
        message = str(caught.exception)
        self.assertIn("broken", message)
        self.assertIn("failed to import", message)


class ContractValidationTests(unittest.TestCase):
    def test_memory_descriptor_rejects_unknown_update_mode(self):
        with self.assertRaises(ValueError):
            MemoryDescriptor("m", "float32", (2, 2), ((2, 2),), frozenset({"blur"}))

    def test_memory_descriptor_builds_concrete_matrix(self):
        memory = MemoryDescriptor(
            "m", "float32", (4, 4), ((2, 2), (4, 4)), frozenset({"overwrite"})
        )
        descriptor = memory.matrix_descriptor(1)
        self.assertEqual(descriptor.shape, (4, 4))
        self.assertEqual(descriptor.page_shape, (4, 4))
        self.assertIsInstance(descriptor, MatrixDescriptor)

    def test_page_candidate_rank_must_match(self):
        with self.assertRaises(ValueError):
            MemoryDescriptor("m", "float32", (4, 4), ((4,),), frozenset({"overwrite"}))


class ReferenceConformanceTests(unittest.TestCase):
    def test_reference_adapter_passes_conformance(self):
        report = run_conformance(ReferenceAdapter())
        self.assertTrue(report.passed, report.summary())
        self.assertEqual(len(report.checks), 10)
        self.assertEqual(report.failures(), ())

    def test_conformance_rejects_missing_reference(self):
        class _BadContract(ReferenceContract):
            def operators(self):
                return (
                    OperatorDescriptor(
                        name="bad.copy",
                        kind="map",
                        input_count=1,
                        factory=CopyOperation,
                        decomposition=PageAlignedPolicy(),
                        numerical=NumericalPolicy(),
                        resource=ResourceProfile(lambda shape: 0, 1 << 20),
                        reference=None,
                    ),
                )

        class _BadAdapter(ReferenceAdapter):
            name = "bad"
            version = "0.0"

            def open(self, handle):
                return _BadContract()

        report = run_conformance(_BadAdapter())
        self.assertFalse(report.passed)
        names = [check.name for check in report.failures()]
        self.assertIn("map", names)

    def test_memt_reference_example_runs_cpu(self):
        path = TESTS / "adapters" / "examples" / "memt_reference.py"
        spec = importlib.util.spec_from_file_location("memt_reference_example", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        report = run_conformance(module.build_adapter())
        self.assertTrue(report.passed, report.summary())


class IsolationTests(unittest.TestCase):
    def test_core_does_not_import_adapters(self):
        script = "import sys, memt_stack.matrix_memory; print('memt_stack.matrix_memory.adapters' in sys.modules)"
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(completed.stdout.strip(), "False")

    def test_adapter_sources_avoid_core_internals(self):
        paths = sorted((SOURCE / "matrix_memory" / "adapters").glob("*.py"))
        paths.append(TESTS / "adapters" / "examples" / "memt_reference.py")
        offenders = []
        for path in paths:
            text = path.read_text(encoding="utf-8")
            if "memt_stack.matrix_memory._" in text or "._internal" in text:
                offenders.append(path.name)
        self.assertEqual(offenders, [])

    def test_adapter_operators_run_through_public_api(self):
        runtime = Runtime.open(device="cpu")
        try:
            descriptor = MatrixDescriptor(
                "float32",
                (4, 4),
                (2, 2),
                LayoutDescriptor("logical-c-order", (0, 1), 0),
            )
            data = np.arange(16, dtype=np.float32).reshape(4, 4)
            handle = runtime.create_matrix(descriptor, data)
            contract = ReferenceAdapter().open(handle)
            copied = runtime.map(contract.operators()[0].build(), handle)
            np.testing.assert_array_equal(copied.handle.read(), data)
        finally:
            runtime.close()


if __name__ == "__main__":
    unittest.main()
