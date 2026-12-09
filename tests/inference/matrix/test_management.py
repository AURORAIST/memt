"""A/B/C use the same page, segment and transaction implementation."""

import ast
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from memt_stack.inference.runtime.matrix.compatibility import (
    Compatibility,
    CompatibilityDescriptor,
    ExactCompatibility,
)
from memt_stack.inference.runtime.matrix.contract import (
    MemoryContract,
    MemoryStatePool,
    MemoryStep,
)
from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor, Region
from memt_stack.inference.runtime.matrix.execution import MatrixRuntime, MatrixStep
from memt_stack.inference.runtime.matrix.pages import PageManager
from memt_stack.inference.runtime.matrix.plans import AccessPlan, ExecutionStage, UpdatePlan
from memt_stack.inference.runtime.matrix.pool import MatrixPoolBridge
from tests.inference.matrix.adapters import (
    Append,
    DynamicMatrixAdapter,
    FixedMatrixAdapter,
    LocalUpdate,
    Shrink,
    SparseUpdate,
)


class MatrixManagementTests(unittest.TestCase):
    def setUp(self):
        self.pages = PageManager(
            {(2, 2): 40, (3, 4): 20}, max_bytes=20000, scratch_bytes=1024
        )
        self.runtime = MatrixRuntime(self.pages)
        self.segments = self.runtime.segments
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for name in tuple(self.segments.active):
            self.segments.drop(name)
        self.pages.collect()
        self.assertFalse(self.pages.records)

    def read(self, object_id, matrix_id="matrix", snapshot=None):
        def materialize(segment):
            descriptor = segment.descriptors[matrix_id]
            output = torch.empty(descriptor.shape)
            self.segments.read_into(segment, descriptor.region, output)
            return output

        if snapshot is not None:
            return materialize(snapshot)
        with self.segments.snapshot(object_id) as segment:
            return materialize(segment)

    def create(self, name, adapter, value):
        self.segments.create(name, adapter.contract, {"matrix": value})

    def test_a_b_c_share_managers_and_preserve_historical_roots(self):
        a = FixedMatrixAdapter((MatrixDescriptor("matrix", (4, 4), (2, 2)),))
        b, c = DynamicMatrixAdapter(), DynamicMatrixAdapter((3, 4))
        originals = {
            "a": torch.arange(16).view(4, 4).float(),
            "b": torch.ones(4, 4),
            "c": torch.ones(3, 4),
        }
        for name, adapter in (("a", a), ("b", b), ("c", c)):
            self.create(name, adapter, originals[name])
        managers = (
            self.runtime.pages,
            self.runtime.segments,
            self.runtime.transactions,
        )
        with self.segments.snapshot("a") as old_a, self.segments.snapshot("c") as old_c:
            copies = self.pages.counters["copied_bytes"]
            self.runtime.execute("a", a, {"matrix": torch.full((4, 4), 7.0)})
            self.assertEqual(self.pages.counters["copied_bytes"], copies)
            untouched = self.segments.active["b"].table.get(
                next(iter(b.contract.matrices[0].tiles()))[0]
            )
            self.runtime.execute(
                "b",
                b,
                LocalUpdate(Region("matrix", 2, 3, 2, 4), torch.full((1, 2), 9.0)),
            )
            self.assertEqual(
                self.segments.active["b"].table.get(
                    next(iter(b.contract.matrices[0].tiles()))[0]
                ),
                untouched,
            )
            self.runtime.execute("c", c, Append(0, torch.full((2, 4), 3.0)))
            self.runtime.execute("c", c, Append(1, torch.full((5, 1), 5.0)))
            torch.testing.assert_close(self.read("a", snapshot=old_a), originals["a"])
            torch.testing.assert_close(self.read("c", snapshot=old_c), originals["c"])
        torch.testing.assert_close(self.read("a"), torch.full((4, 4), 7.0))
        expected_b = originals["b"].clone()
        expected_b[2:3, 2:4] = 9
        torch.testing.assert_close(self.read("b"), expected_b)
        expected_c = torch.cat((originals["c"], torch.full((2, 4), 3.0)))
        expected_c = torch.cat((expected_c, torch.full((5, 1), 5.0)), dim=1)
        torch.testing.assert_close(self.read("c"), expected_c)
        self.assertEqual(
            managers,
            (self.runtime.pages, self.runtime.segments, self.runtime.transactions),
        )

    def test_sparse_duplicates_shrink_and_append_after_edge_crop(self):
        adapter = DynamicMatrixAdapter((3, 3))
        self.create("x", adapter, torch.arange(9).view(3, 3).float())
        self.runtime.execute(
            "x",
            adapter,
            SparseUpdate(((0, 1), (2, 2), (0, 1)), torch.tensor([7.0, 8.0, 9.0])),
        )
        expected = torch.arange(9).view(3, 3).float()
        expected[0, 1] = 9
        expected[2, 2] = 8
        torch.testing.assert_close(self.read("x"), expected)
        with self.segments.snapshot("x") as old:
            self.runtime.execute("x", adapter, Shrink((2, 2)))
            torch.testing.assert_close(self.read("x", snapshot=old), expected)
        self.runtime.execute("x", adapter, Append(1, torch.full((2, 2), 11.0)))
        torch.testing.assert_close(
            self.read("x"),
            torch.cat((expected[:2, :2], torch.full((2, 2), 11.0)), dim=1),
        )

    def test_partial_candidate_and_failed_copy_never_publish(self):
        adapter = DynamicMatrixAdapter()
        self.create("x", adapter, torch.ones(4, 4))
        old = self.segments.active["x"]
        writes = (Region("matrix", 0, 4, 0, 4),)
        with self.runtime.transactions.begin("x", UpdatePlan(writes)) as transaction:
            transaction.write(Region("matrix", 0, 2, 0, 4), torch.zeros(2, 4))
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                transaction.commit()
        self.assertIs(self.segments.active["x"], old)
        with patch.object(
            self.pages, "copy", side_effect=RuntimeError("injected COW failure")
        ):
            with self.assertRaisesRegex(RuntimeError, "COW failure"):
                self.runtime.execute(
                    "x",
                    adapter,
                    LocalUpdate(Region("matrix", 0, 1, 0, 1), torch.zeros(1, 1)),
                )
        self.assertIs(self.segments.active["x"], old)
        self.assertEqual(len(self.pages.records), 4)
        self.assertFalse(self.segments.writers)

    def test_full_pool_rolls_back_reservations_before_writes(self):
        adapter = FixedMatrixAdapter((MatrixDescriptor("matrix", (4, 4), (2, 2)),))
        pages = PageManager({(2, 2): 6}, max_bytes=1584)
        runtime = MatrixRuntime(pages)
        runtime.segments.create("x", adapter.contract)
        old = runtime.segments.active["x"]
        with self.assertRaisesRegex(Exception, "No free"):
            runtime.execute("x", adapter, {"matrix": torch.ones(4, 4)})
        self.assertIs(runtime.segments.active["x"], old)
        self.assertEqual(len(pages.records), 4)
        self.assertEqual(pages.counters["written_bytes"], 0)
        runtime.segments.drop("x")
        self.assertFalse(pages.records)

    def test_step_clone_allocation_failure_preserves_existing_target(self):
        adapter = DynamicMatrixAdapter((2, 2))
        pages = PageManager({(2, 2): 2}, max_bytes=528)
        runtime = MatrixRuntime(pages)
        runtime.segments.create(
            "source", adapter.contract, {"matrix": torch.ones(2, 2)}
        )
        runtime.segments.create(
            "target", adapter.contract, {"matrix": torch.zeros(2, 2)}
        )
        old = runtime.segments.active["target"]
        region = adapter.contract.matrices[0].region
        step = MatrixStep(runtime, AccessPlan((region,), (region,)))
        try:
            with self.assertRaisesRegex(Exception, "No free"):
                step.add_writer("source", "target", UpdatePlan((region,)))
        finally:
            step.close()
        self.assertIs(runtime.segments.active["target"], old)
        with runtime.segments.snapshot("target") as segment:
            output = torch.empty(2, 2)
            runtime.segments.read_into(segment, region, output)
        torch.testing.assert_close(output, torch.zeros(2, 2))
        self.assertEqual(len(pages.records), 2)
        self.assertFalse(runtime.segments.writers)
        for name in ("source", "target"):
            runtime.segments.drop(name)
        self.assertFalse(pages.records)

    def test_step_clone_abort_does_not_replace_target(self):
        adapter = DynamicMatrixAdapter((2, 2))
        pages = PageManager({(2, 2): 3}, max_bytes=792)
        runtime = MatrixRuntime(pages)
        runtime.segments.create(
            "source", adapter.contract, {"matrix": torch.ones(2, 2)}
        )
        runtime.segments.create(
            "target", adapter.contract, {"matrix": torch.zeros(2, 2)}
        )
        old = runtime.segments.active["target"]
        region = adapter.contract.matrices[0].region
        step = MatrixStep(runtime, AccessPlan((region,), (region,)))
        step.add_writer("source", "target", UpdatePlan((region,)))
        self.assertIs(runtime.segments.active["target"], old)
        self.assertEqual(len(pages.records), 3)
        step.close()
        self.assertIs(runtime.segments.active["target"], old)
        self.assertEqual(len(pages.records), 2)

        source = runtime.segments.active["source"]
        step = MatrixStep(runtime, AccessPlan((region,), (region,)))
        step.add_writer("source", "target", UpdatePlan((region,)))
        step._writers["target"].write(region, torch.full((2, 2), 7.0))
        step.commit()
        step.close()
        self.assertIs(runtime.segments.active["source"], source)
        self.assertIsNot(runtime.segments.active["target"], old)
        for name, expected in (
            ("source", torch.ones(2, 2)),
            ("target", torch.full((2, 2), 7.0)),
        ):
            with runtime.segments.snapshot(name) as segment:
                output = torch.empty(2, 2)
                runtime.segments.read_into(segment, region, output)
            torch.testing.assert_close(output, expected)
        self.assertEqual(len(pages.records), 2)
        for name in ("source", "target"):
            runtime.segments.drop(name)
        self.assertFalse(pages.records)

    def test_step_bindings_accept_string_ids_and_padding(self):
        adapter = DynamicMatrixAdapter((2, 2))
        self.create("text", adapter, torch.ones(2, 2))
        region = adapter.contract.matrices[0].region
        step = MatrixStep(self.runtime, AccessPlan((region,), (region,)))
        try:
            step.add_writer("text", "text", UpdatePlan((region,)))
            keys = tuple(key for key, _ in adapter.contract.matrices[0].tiles())
            batch = step.bindings(
                ("text", None, -1), ("text", None, -1)
            )
            reads = batch.read_page_table(keys, "cpu")
            writes = batch.write_page_table(keys, "cpu")
            self.assertEqual(tuple(reads.shape), (3, len(keys)))
            self.assertEqual(tuple(writes.shape), (3, len(keys)))
            self.assertEqual(torch.count_nonzero(reads[1:]), 0)
            self.assertEqual(torch.count_nonzero(writes[1:]), 0)
        finally:
            step.close()

    def test_clone_is_structurally_shared_and_writes_are_independent(self):
        adapter = DynamicMatrixAdapter()
        self.create("a", adapter, torch.ones(4, 4))
        nodes = self.segments.index_nodes
        self.segments.clone("a", "b")
        self.assertEqual(len(self.pages.records), 4)
        self.assertEqual(self.segments.index_nodes, nodes)
        self.runtime.execute(
            "b", adapter, LocalUpdate(Region("matrix", 0, 1, 0, 1), torch.zeros(1, 1))
        )
        torch.testing.assert_close(self.read("a"), torch.ones(4, 4))
        self.assertEqual(self.read("b")[0, 0], 0)
        self.assertEqual(len(self.pages.records), 5)

    def test_scratch_rejection_precedes_execution(self):
        adapter = FixedMatrixAdapter((MatrixDescriptor("matrix", (4, 4), (2, 2)),))
        self.create("x", adapter, torch.ones(4, 4))
        with (
            patch.object(self.pages, "scratch_capacity", 1),
            patch.object(adapter, "execute") as execute,
        ):
            with self.assertRaisesRegex(MemoryError, "scratch budget"):
                self.runtime.execute("x", adapter, None)
            execute.assert_not_called()

    def test_local_update_does_not_scan_entire_persistent_table(self):
        from memt_stack.inference.runtime.matrix.page_table import PageTable

        adapter = DynamicMatrixAdapter()
        self.create("x", adapter, torch.ones(4, 4))
        with patch.object(
            PageTable, "items", side_effect=AssertionError("full table scan")
        ):
            self.runtime.execute(
                "x",
                adapter,
                LocalUpdate(Region("matrix", 0, 1, 0, 1), torch.zeros(1, 1)),
            )
        self.assertEqual(self.read("x")[0, 0], 0)

    def test_append_from_empty_and_shrink_to_empty(self):
        adapter = DynamicMatrixAdapter((0, 4))
        self.create("x", adapter, torch.empty(0, 4))
        self.assertFalse(self.pages.records)
        self.runtime.execute("x", adapter, Append(0, torch.ones(2, 4)))
        torch.testing.assert_close(self.read("x"), torch.ones(2, 4))
        self.runtime.execute("x", adapter, Shrink((0, 4)))
        self.assertFalse(self.pages.records)
        self.runtime.execute("x", adapter, Append(0, torch.full((1, 4), 5.0)))
        torch.testing.assert_close(self.read("x"), torch.full((1, 4), 5.0))

    def test_failed_fence_retains_then_recovers_physical_page(self):
        ref = self.pages.allocate((2, 2))
        with patch.object(
            self.pages, "fence", side_effect=RuntimeError("cannot confirm")
        ):
            self.pages.release(ref)
        self.assertIn(ref, self.pages.records)
        self.assertEqual(self.pages.metrics()["quarantined_pages"], 1)
        with self.assertRaises(RuntimeError):
            self.pages.retain(ref)
        self.pages.collect()
        self.assertNotIn(ref, self.pages.records)

    def test_failed_kernel_keeps_old_active_root(self):
        adapter = FixedMatrixAdapter((MatrixDescriptor("matrix", (4, 4), (2, 2)),))
        self.create("x", adapter, torch.ones(4, 4))
        old = self.segments.active["x"]

        def fail(bindings, request):
            bindings.write(Region("matrix", 0, 1, 0, 4), request["matrix"][:1])
            raise RuntimeError("kernel failed")

        with (
            patch.object(adapter, "execute", fail),
            self.assertRaisesRegex(RuntimeError, "kernel failed"),
        ):
            self.runtime.execute("x", adapter, {"matrix": torch.zeros(4, 4)})
        self.assertIs(self.segments.active["x"], old)
        self.assertEqual(len(self.pages.records), 4)

    def test_pending_use_holds_page_and_stale_lease_is_rejected(self):
        adapter = DynamicMatrixAdapter((2, 2))
        self.create("x", adapter, torch.ones(2, 2))
        ref = next(self.segments.active["x"].table.items())[1]
        physical = self.pages.records[ref].lease

        class Event:
            ready = False

            def query(self):
                return self.ready

        event = Event()
        with self.pages.use((ref,), completion=event):
            self.segments.drop("x")
        self.assertEqual(len(self.pages.records), 1)
        event.ready = True
        self.pages.poll()
        self.assertFalse(self.pages.records)
        with self.assertRaises(Exception):
            self.pages.pools[(2, 2)].validate(physical)

    def test_unknown_compatibility_and_undeclared_reads_fail_closed(self):
        adapter = FixedMatrixAdapter((MatrixDescriptor("matrix", (2, 2), (2, 2)),))
        self.create("x", adapter, torch.ones(2, 2))
        target = replace(
            adapter.contract,
            compatibility=replace(adapter.contract.compatibility, dependencies=()),
        )
        with self.assertRaisesRegex(ValueError, "unknown"):
            with self.segments.snapshot("x", consumer=target.compatibility):
                pass
        self.assertEqual(self.runtime.execute("x", adapter, None), {"matrix": 4.0})
        from memt_stack.inference.runtime.matrix.execution import MatrixBindings

        bindings = MatrixBindings(
            self.segments, self.segments.active["x"], AccessPlan()
        )
        with self.assertRaisesRegex(ValueError, "declared"):
            bindings.read(adapter.contract.matrices[0].region)

    def test_multi_matrix_atomicity_and_different_geometries(self):
        adapter = FixedMatrixAdapter(
            (
                MatrixDescriptor("left", (3, 3), (2, 2)),
                MatrixDescriptor("right", (5, 7), (3, 4)),
            )
        )
        self.segments.create("pair", adapter.contract)
        self.runtime.execute(
            "pair",
            adapter,
            {"left": torch.ones(3, 3), "right": torch.full((5, 7), 2.0)},
        )
        torch.testing.assert_close(self.read("pair", "right"), torch.full((5, 7), 2.0))
        old = self.segments.active["pair"]
        with self.assertRaises(ValueError):
            self.runtime.execute(
                "pair", adapter, {"left": torch.zeros(3, 3), "right": torch.zeros(1, 1)}
            )
        self.assertIs(self.segments.active["pair"], old)
        torch.testing.assert_close(self.read("pair", "left"), torch.ones(3, 3))

    def test_single_writer_and_stale_base(self):
        adapter = DynamicMatrixAdapter()
        self.create("x", adapter, torch.ones(4, 4))
        old = self.segments.active["x"]
        update = UpdatePlan((Region("matrix", 0, 1, 0, 1),))
        with self.runtime.transactions.begin("x", update) as transaction:
            with self.assertRaisesRegex(RuntimeError, "writer"):
                with self.runtime.transactions.begin("x", update):
                    pass
            transaction.write(update.writes[0], torch.zeros(1, 1))
            self.segments.publish("x", old, old.descriptors, old.table)
            with self.assertRaisesRegex(RuntimeError, "Base root"):
                transaction.commit()
        torch.testing.assert_close(self.read("x"), torch.ones(4, 4))

    def test_generic_core_imports_no_algorithm_modules(self):
        from memt_stack.inference.runtime import matrix

        for path in Path(matrix.__file__).parent.glob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(".models", node.module or "")
            for token in ("head_dim", "v_block", "full_k", "qwen", "deepseek"):
                self.assertNotIn(token, path.read_text().lower(), str(path))


class MatrixContractTests(unittest.TestCase):
    def test_rectangular_edges_and_layout_identity(self):
        descriptor = MatrixDescriptor("x", (5, 7), (3, 4))
        self.assertEqual(
            [r.shape for _, r in descriptor.tiles()], [(3, 4), (3, 3), (2, 4), (2, 3)]
        )
        for shape in ((-1, 4), (True, 4), (3,)):
            with self.assertRaises(ValueError):
                MatrixDescriptor("x", shape, (2, 2))

    def test_page_table_does_not_retain_dynamic_tile_keys(self):
        import gc
        import weakref

        from memt_stack.inference.runtime.matrix.descriptor import TileKey
        from memt_stack.inference.runtime.matrix.page_table import PageTable

        key = TileKey("dynamic", 0, 0, 0)
        table = PageTable().updated({key: object()})
        reference = weakref.ref(key)
        del table, key
        gc.collect()
        self.assertIsNone(reference())

    def test_dependency_cycles_and_scratch_budget(self):
        with self.assertRaises(ValueError):
            AccessPlan(
                stages=(ExecutionStage("a", ("b",)), ExecutionStage("b", ("a",)))
            )
        with self.assertRaises(MemoryError):
            PageManager({(2, 2): 2}, max_bytes=527)

    def test_no_implicit_compatibility_or_conversion(self):
        policy = ExactCompatibility()
        unknown = CompatibilityDescriptor("x", "v1", "math-v1")
        self.assertEqual(policy.check(unknown, unknown).status, Compatibility.UNKNOWN)
        known = replace(unknown, dependencies=(("weights", "sha256:known"),))
        self.assertEqual(policy.check(known, known).status, Compatibility.REUSABLE)
        self.assertEqual(
            policy.check(known, replace(known, semantics="math-v2")).status,
            Compatibility.INVALID,
        )
        MemoryContract((MatrixDescriptor("x", (2, 3), (2, 2)),), known)


class _FakePageBackend:
    def __init__(self, shape, capacity):
        self.capacity = capacity
        page_bytes = ((shape[0] * shape[1] * 4 + 255) // 256) * 256 + 8
        self.nbytes = capacity * page_bytes
        self.device = torch.device("cpu")


def _fake_pool():
    return SimpleNamespace(
        page_pools={(2, 2): _FakePageBackend((2, 2), 8)},
        matrix_hbm_bytes=0,
        host_backed=False,
        nbytes=4096,
        device="cpu",
        matrix_host_bytes=None,
        matrix_window_bytes=0,
        matrix_buffers=1,
    )


class MemoryStatePoolContractTests(unittest.TestCase):
    def test_bridge_and_step_satisfy_the_contract_protocols(self):
        contract = MemoryContract(
            (MatrixDescriptor("m", (2, 2), (2, 2)),),
            CompatibilityDescriptor("t", "v1", "math-v1"),
        )
        bridge = MatrixPoolBridge(_fake_pool(), contract, {"g": ("m",)})
        self.assertIsInstance(bridge, MemoryStatePool)
        step = bridge.step(AccessPlan())
        try:
            self.assertIsInstance(step, MemoryStep)
        finally:
            step.close()
        bridge.collect()

    def test_contract_import_loads_no_tensor_backend(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import memt_stack.inference.runtime.matrix.contract as c\n"
                "assert hasattr(c, 'MemoryStatePool')\n"
                "assert hasattr(c, 'MemoryStep')\n"
                "import sys\n"
                "assert 'torch' not in sys.modules\n"
                "assert 'sglang' not in sys.modules\n",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_default_runtime_is_single_tenant_and_admission_is_noop(self):
        pages = PageManager({(2, 2): 4}, max_bytes=1056)
        runtime = MatrixRuntime(pages)
        self.assertIsNone(runtime.tenancy)
        self.assertIsNone(runtime.admission(AccessPlan(), "req"))
        pages.collect()
