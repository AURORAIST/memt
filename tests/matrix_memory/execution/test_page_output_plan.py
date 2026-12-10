"""Semantic read dependencies resolve to immutable physical pages."""

import unittest

import numpy as np

from memt_stack.matrix_memory import (
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
)
from memt_stack.matrix_memory.errors import StreamingPlanError
from memt_stack.matrix_memory.execution.page_output_plan import (
    BoundSource,
    PageOutputPlan,
    ReadRegion,
)


class Policy:
    def validate_output(self, descriptor):
        if descriptor.page_shape[0] != descriptor.shape[0]:
            raise ValueError("Must retain full dependency axis")

    def read_regions(self, output):
        # Two overlapping reads of the same version plus a distinct version.
        return (
            ReadRegion(0, output),
            ReadRegion(0, output),
            ReadRegion(1, output),
        )

    def workspace_bytes(self, output):
        return 16


def descriptor(page_shape):
    return MatrixDescriptor("float32", (4, 4), page_shape, LayoutDescriptor("c", (0, 1), 0))


class PageOutputPlanTests(unittest.TestCase):
    def test_dedup_versions_and_charge_full_physical_pages(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=256)) as rt:
            h = rt.create_matrix(descriptor((2, 4)), np.zeros((4, 4), dtype=np.float32))
            with h.snapshot() as old:
                with h.begin_transaction() as tx:
                    tx.overwrite(np.ones((4, 4), dtype=np.float32))
                    tx.commit()
                with h.snapshot() as new:
                    plan = PageOutputPlan(
                        rt, (BoundSource(h, old), BoundSource(h, new)), descriptor((4, 2)), Policy()
                    )
                    tile = plan.tile((0, 0))
                    self.assertEqual(len(tile.input_pages), 4)
                    self.assertEqual(len(tile.fragments), 6)
                    self.assertEqual(tile.input_bytes, 128)
                    self.assertEqual(tile.output_bytes, 32)
                    self.assertEqual(tile.minimum_pool_bytes, 176)
                    self.assertEqual(plan.preflight().tile_count, 2)
                    self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_reject_illegal_layout_and_budget(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=160)) as rt:
            h = rt.create_matrix(descriptor((2, 4)), np.zeros((4, 4), dtype=np.float32))
            with h.snapshot() as old:
                with h.begin_transaction() as tx:
                    tx.overwrite(np.ones((4, 4), dtype=np.float32))
                    tx.commit()
                with h.snapshot() as new:
                    bindings = (BoundSource(h, old), BoundSource(h, new))
                    with self.assertRaisesRegex(ValueError, "full dependency axis"):
                        PageOutputPlan(rt, bindings, descriptor((2, 2)), Policy())
                    plan = PageOutputPlan(rt, bindings, descriptor((4, 2)), Policy())
                    with self.assertRaises(StreamingPlanError):
                        plan.preflight()
                    self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)


if __name__ == "__main__":
    unittest.main()
