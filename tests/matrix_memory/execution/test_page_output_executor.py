"""R2c: real managed bytearray execution, not GPU performance evidence."""

import unittest

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.execution.page_output_executor import execute_page_output_plan
from memt_stack.matrix_memory.execution.page_output_plan import (
    BoundSource,
    PageOutputPlan,
    ReadRegion,
)


class Policy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 4


class PlannedExecutionTests(unittest.TestCase):
    def test_execute_stages_then_publishes_and_keeps_old_snapshot(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=40)) as rt:
            d = MatrixDescriptor("float32", (4, 4), (2, 2), LayoutDescriptor("c", (0, 1), 0))
            original = np.arange(16, dtype=np.float32).reshape(4, 4)
            h = rt.create_matrix(d, original)
            with h.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(h, tx.base_snapshot),), d, Policy())

                def kernel(inputs, out, workspace, tile, stream):
                    self.assertEqual(workspace.nbytes, 4)
                    self.assertFalse(inputs.pages[0].flags.writeable)
                    np.add(inputs.pages[0], 1, out=out)

                summary = execute_page_output_plan(tx, plan, kernel)
                self.assertEqual(summary.tile_count, 4)
                np.testing.assert_array_equal(h.read(), original)
                tx.commit()
            np.testing.assert_array_equal(h.read(), original + 1)
            self.assertLessEqual(rt.device_pool.stats().peak_allocated_bytes, 40)

    def test_kernel_failure_poisoned_transaction(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=40)) as rt:
            d = MatrixDescriptor("float32", (4, 4), (2, 2), LayoutDescriptor("c", (0, 1), 0))
            h = rt.create_matrix(d, np.zeros((4, 4), dtype=np.float32))
            with h.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(h, tx.base_snapshot),), d, Policy())

                def kernel(inputs, out, workspace, tile, stream):
                    out.fill(1)
                    if tile.coordinate == (0, 1):
                        raise ValueError("kernel failure")

                with self.assertRaisesRegex(ValueError, "kernel failure"):
                    execute_page_output_plan(tx, plan, kernel)
                with self.assertRaisesRegex(RuntimeError, "must roll back"):
                    tx.commit()
            np.testing.assert_array_equal(h.read(), np.zeros((4, 4), dtype=np.float32))
