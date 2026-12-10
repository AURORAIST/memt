"""R3.3a: joint Page and phase-local Scratch admission and execution."""

import unittest

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
from memt_stack.matrix_memory.execution.compute_scope import ScratchLifetime, ScratchSpec
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning import (
    BatchExecutionError,
    BatchSpec,
    PageTaskOperation,
    TaskSpec,
    TileScratch,
    VABPExecutor,
)


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 3


def scratch_op(order, fail=False):
    specs = (ScratchSpec("q", "float32", (2,)), ScratchSpec("k", "float32", (2,)))
    life = (ScratchLifetime("q", 0, 0), ScratchLifetime("k", 1, 1))
    scratch = TileScratch(specs, life)

    def kernel(inputs, out, workspace, tile, stream, scope):
        order.append(tile.coordinate)
        q = scope.view("q")
        np.add(inputs.pages[0], 1, out=q)
        address = q.ctypes.data
        out[:] = q
        del q
        scope.advance(1)
        k = scope.view("k")
        if k.ctypes.data != address:
            raise AssertionError("disjoint phases must reuse the arena slot")
        np.multiply(out, 2, out=k)
        out[:] = k
        workspace.fill(0)
        if fail and tile.coordinate == (1,):
            raise ValueError("injected")

    return PageTaskOperation(Identity(), kernel, ready_window=3, scratch=scratch)


class TileScratchTests(unittest.TestCase):
    def setup_matrix(self, rt):
        d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
        data = np.arange(8, dtype=np.float32)
        return rt.create_matrix(d, data), data

    def test_joint_boundary_and_reordered_tiles(self):
        # 8-byte arena + 3 alignment; two 8-byte Pages + 6 alignment + 3 workspace.
        for capacity in (35, 36):
            with (
                self.subTest(capacity=capacity),
                Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=capacity)) as rt,
            ):
                h, data = self.setup_matrix(rt)
                order = []
                batch = BatchSpec(
                    (TaskSpec("step", "page", (h,), scratch_op(order), destination=h),)
                )
                with h.snapshot() as old:
                    if capacity == 35:
                        with self.assertRaisesRegex(ResourceBudgetExceeded, "require 36"):
                            VABPExecutor(rt).execute(batch)
                        self.assertEqual(order, [])
                        self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)
                        np.testing.assert_array_equal(h.read(), data)
                    else:
                        with h.lease_device_page((2,)):
                            pass
                        result = VABPExecutor(rt).execute(batch)
                        admission = result.admissions["step"].scratch_admission
                        self.assertEqual(
                            (
                                admission.arena_bytes,
                                admission.scratch_upper_bytes,
                                admission.page_upper_bytes,
                                admission.joint_upper_bytes,
                            ),
                            (8, 11, 25, 36),
                        )
                        self.assertEqual(result.results["step"].live.scratch_admission, admission)
                        self.assertEqual(order[0], (2,))
                        self.assertEqual(len(order), 4)
                        self.assertLessEqual(rt.device_pool.stats().peak_allocated_bytes, capacity)
                        np.testing.assert_array_equal(h.read(), (data + 1) * 2)
                    np.testing.assert_array_equal(h.read(snapshot=old), data)
                self.assertIsNone(rt._compute_scope)
                self.assertEqual(
                    rt.device_pool.stats().allocated_bytes,
                    rt.device_residency.stats().resident_bytes,
                )

    def test_infeasible_later_task_rejected_before_first_commit(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=35)) as rt:
            h, data = self.setup_matrix(rt)
            a = scratch_op([])

            def simple(inputs, out, workspace, tile, stream):
                np.add(inputs.pages[0], 1, out=out)

            batch = BatchSpec(
                (
                    TaskSpec(
                        "first", "page", (h,), PageTaskOperation(Identity(), simple), destination=h
                    ),
                    TaskSpec(
                        "second", "page", (h,), a, destination=h, read_mode="after_dependencies"
                    ),
                )
            )
            with self.assertRaises(ResourceBudgetExceeded):
                VABPExecutor(rt).execute(batch)
            np.testing.assert_array_equal(h.read(), data)

    def test_failure_releases_scratch_and_rolls_back(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            h, data = self.setup_matrix(rt)
            order = []
            batch = BatchSpec(
                (TaskSpec("step", "page", (h,), scratch_op(order, True), destination=h),)
            )
            with self.assertRaises(BatchExecutionError) as cm:
                VABPExecutor(rt).execute(batch)
            self.assertIsInstance(cm.exception.cause, ValueError)
            self.assertEqual(order, [(0,), (1,)])
            self.assertEqual(cm.exception.committed_task_ids, ())
            np.testing.assert_array_equal(h.read(), data)
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(
                rt.device_pool.stats().allocated_bytes, rt.device_residency.stats().resident_bytes
            )
