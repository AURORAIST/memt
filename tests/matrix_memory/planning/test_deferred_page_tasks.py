"""Live semantic Page tasks bind versions at dispatch, not admission."""

import unittest

import numpy as np

from memt_stack.matrix_memory import (
    AffineOperation,
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
)
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning import (
    BatchExecutionError,
    BatchSpec,
    PageTaskOperation,
    TaskSpec,
    VABPExecutor,
)


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


def page_op(scale, bias, seen, fail=False):
    def kernel(inputs, out, workspace, tile, stream):
        seen.append(tile.input_pages[0].page_version_id)
        np.multiply(inputs.pages[0], scale, out=out)
        out += bias
        if fail and tile.coordinate == (1,):
            raise ValueError("injected")

    return PageTaskOperation(Identity(), kernel, ready_window=2)


class DeferredPageTests(unittest.TestCase):
    def test_new_and_old_versions_in_one_batch(self):
        data = np.arange(8, dtype=np.float32)
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            h = rt.create_matrix(d, data)
            copy = rt.create_matrix(d, np.zeros_like(data))
            seen_first, seen_second, seen_frozen = [], [], []
            with h.snapshot() as old:
                batch = BatchSpec(
                    (
                        TaskSpec("first", "page", (h,), page_op(1, 1, seen_first), destination=h),
                        TaskSpec(
                            "second",
                            "page",
                            (h,),
                            page_op(2, 0, seen_second),
                            destination=h,
                            read_mode="after_dependencies",
                        ),
                        TaskSpec(
                            "frozen", "page", (h,), page_op(1, 0, seen_frozen), destination=copy
                        ),
                    )
                )
                result = VABPExecutor(rt).execute(batch)
                first, second, frozen = (result.results[k] for k in ("first", "second", "frozen"))
                self.assertEqual(result.plan.policy, "hierarchical-live-page-batch")
                self.assertEqual(result.committed_task_ids, ("first", "second", "frozen"))
                self.assertEqual(first.source_manifest_ids, (old.manifest_id,))
                self.assertEqual(second.source_manifest_ids, (first.commit.manifest_id,))
                self.assertEqual(frozen.source_manifest_ids, (old.manifest_id,))
                self.assertTrue(set(seen_first).isdisjoint(seen_second))
                self.assertEqual(set(seen_first), set(seen_frozen))
                self.assertEqual(second.live.completed_tiles, 4)
                np.testing.assert_array_equal(h.read(), (data + 1) * 2)
                np.testing.assert_array_equal(copy.read(), data)
                np.testing.assert_array_equal(h.read(snapshot=old), data)

    def test_later_failure_preserves_first_commit(self):
        data = np.arange(8, dtype=np.float32)
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            h = rt.create_matrix(d, data)
            batch = BatchSpec(
                (
                    TaskSpec("first", "map", (h,), AffineOperation(1, 1), destination=h),
                    TaskSpec(
                        "second",
                        "page",
                        (h,),
                        page_op(2, 0, [], fail=True),
                        destination=h,
                        read_mode="after_dependencies",
                    ),
                )
            )
            with self.assertRaises(BatchExecutionError) as cm:
                VABPExecutor(rt).execute(batch)
            self.assertEqual(cm.exception.completed_task_ids, ("first",))
            self.assertEqual(cm.exception.committed_task_ids, ("first",))
            self.assertIsInstance(cm.exception.cause, ValueError)
            np.testing.assert_array_equal(h.read(), data + 1)
