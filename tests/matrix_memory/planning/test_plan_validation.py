"""The runtime must reject invalid planner output before any publication."""

import unittest

import numpy as np

from memt_stack.matrix_memory import (
    AffineOperation,
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
)
from memt_stack.matrix_memory.planning import BatchSpec, PlanReport, TaskSpec, VABPExecutor


class FixedPlanner:
    def __init__(self, order):
        self.order = order

    def plan(self, batch):
        return PlanReport(self.order, 0, 0.0, 0, "test")


class PlanValidationTests(unittest.TestCase):
    def test_invalid_orders_do_not_publish(self):
        data = np.arange(8, dtype=np.float32)
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128)) as rt:
            d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            h = rt.create_matrix(d, data)
            batch = BatchSpec(
                (
                    TaskSpec("first", "map", (h,), AffineOperation(1, 1), destination=h),
                    TaskSpec(
                        "second",
                        "map",
                        (h,),
                        AffineOperation(2, 0),
                        destination=h,
                        read_mode="after_dependencies",
                    ),
                )
            )
            with h.snapshot() as old:
                for order in (
                    ("first",),
                    ("first", "first"),
                    ("first", "unknown"),
                    ("second", "first"),
                ):
                    with self.subTest(order=order):
                        with self.assertRaisesRegex(ValueError, "Invalid planner order"):
                            VABPExecutor(rt, planner=FixedPlanner(order)).execute(batch)
                        with h.snapshot() as current:
                            self.assertEqual(current.manifest_id, old.manifest_id)
                        np.testing.assert_array_equal(h.read(), data)
                result = VABPExecutor(rt, planner=FixedPlanner(("first", "second"))).execute(batch)
                self.assertEqual(result.completed_task_ids, ("first", "second"))
                np.testing.assert_array_equal(h.read(), (data + 1) * 2)
                np.testing.assert_array_equal(h.read(snapshot=old), data)

    def test_explicit_dependency_between_independent_objects(self):
        data = np.arange(8, dtype=np.float32)
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128)) as rt:
            d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            a = rt.create_matrix(d, data)
            b = rt.create_matrix(d, data)
            batch = BatchSpec(
                (
                    TaskSpec("first", "map", (a,), AffineOperation(1, 1), destination=a),
                    TaskSpec(
                        "second",
                        "map",
                        (b,),
                        AffineOperation(1, 2),
                        destination=b,
                        after=("first",),
                    ),
                )
            )
            with self.assertRaisesRegex(ValueError, "Invalid planner order"):
                VABPExecutor(rt, planner=FixedPlanner(("second", "first"))).execute(batch)
            np.testing.assert_array_equal(a.read(), data)
            np.testing.assert_array_equal(b.read(), data)
