import unittest

import numpy as np

from memt_stack.matrix_memory import (
    AffineOperation,
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
    SumReducer,
)
from memt_stack.matrix_memory.planning import (
    BatchBindings,
    BatchSpec,
    TaskSpec,
    VABPPlanner,
    VersionAwareCostModel,
)


def open_cpu():
    return Runtime.open(
        device="cpu",
        budget=ResourceBudget(
            device_bytes=4096,
            host_payload_bytes=16_384,
            pinned_bytes=0,
            storage_bytes=1 << 20,
            cached_metadata_entries=1024,
        ),
    )


def descriptor():
    return MatrixDescriptor(
        "float32",
        (4, 4),
        (2, 2),
        LayoutDescriptor("logical-c", (0, 1), 0),
    )


class VABPFootprintTests(unittest.TestCase):
    def test_batch_tasks_share_one_snapshot_and_bind_real_page_versions(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(descriptor(), data)
            batch = BatchSpec(
                (
                    TaskSpec("read-a", "reduce", (handle,), SumReducer()),
                    TaskSpec("read-b", "reduce", (handle,), SumReducer()),
                )
            )

            with BatchBindings(runtime, batch) as bindings:
                self.assertEqual(runtime.stats().active_snapshot_count, 1)
                first = tuple(bindings.footprint_for("read-a").iter_pages())
                second = tuple(bindings.footprint_for("read-b").iter_pages())
                self.assertEqual(len(first), 4)
                self.assertEqual(
                    [page.page_version_id for page in first],
                    [page.page_version_id for page in second],
                )
                self.assertEqual(sum(page.nbytes for page in first), data.nbytes)
                self.assertEqual(
                    bindings.snapshot_for("read-a", handle).manifest_id,
                    bindings.snapshot_for("read-b", handle).manifest_id,
                )

                old_ids = {page.page_version_id for page in first}
                with handle.begin_transaction() as transaction:
                    transaction.overwrite(data + 10)
                    transaction.commit()

                runtime.collect_garbage()
                updated = BatchSpec((TaskSpec("read-new", "reduce", (handle,), SumReducer()),))
                with BatchBindings(runtime, updated) as new_bindings:
                    new_ids = {
                        page.page_version_id
                        for page in new_bindings.footprint_for("read-new").iter_pages()
                    }
                    self.assertTrue(old_ids.isdisjoint(new_ids))
                    # The old admission Snapshot still pins the original versions.
                    self.assertEqual(
                        {
                            page.page_version_id
                            for page in bindings.footprint_for("read-a").iter_pages()
                        },
                        old_ids,
                    )

            self.assertEqual(runtime.stats().active_snapshot_count, 0)

    def test_cost_model_counts_a_shared_page_version_only_once(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(descriptor(), data)
            with handle.snapshot() as snapshot:
                page_version = handle._resolve_page_version((0, 0), snapshot)
                runtime.device_residency.prefetch(page_version)

            batch = BatchSpec(
                (
                    TaskSpec("a", "reduce", (handle,), SumReducer()),
                    TaskSpec("b", "reduce", (handle,), SumReducer()),
                )
            )
            with BatchBindings(runtime, batch) as bindings:
                model = VersionAwareCostModel(bindings)
                report = VABPPlanner(cost=model).plan(batch)
                # One 2x2 float32 Page is already resident. The remaining three
                # Pages are charged once for the first task, then reused.
                self.assertEqual(report.order, ("a", "b"))
                self.assertEqual(report.estimated_transfer_bytes, 3 * 2 * 2 * 4)

    def test_after_dependencies_footprint_is_explicitly_deferred(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(descriptor(), data)
            batch = BatchSpec(
                (
                    TaskSpec(
                        "writer",
                        "map",
                        (handle,),
                        AffineOperation(1, 1),
                        destination=handle,
                    ),
                    TaskSpec(
                        "read-after-write",
                        "reduce",
                        (handle,),
                        SumReducer(),
                        after=("writer",),
                        read_mode="after_dependencies",
                    ),
                )
            )
            self.assertEqual(
                VABPPlanner().plan(batch).order,
                ("writer", "read-after-write"),
            )
            with BatchBindings(runtime, batch) as bindings:
                footprint = bindings.footprint_for("read-after-write")
                self.assertTrue(footprint.deferred)
                self.assertEqual(footprint.deferred_object_ids, (handle.object_id,))
                self.assertIsNone(bindings.snapshot_for("read-after-write", handle))
                with self.assertRaisesRegex(
                    RuntimeError, "must be bound after predecessor commits"
                ):
                    tuple(footprint.iter_pages())
                self.assertEqual(
                    VersionAwareCostModel(bindings)(batch.by_id()["read-after-write"], frozenset()),
                    data.nbytes,
                )

    def test_bindings_reject_handles_from_another_runtime(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as first, open_cpu() as second:
            foreign = second.create_matrix(descriptor(), data)
            batch = BatchSpec((TaskSpec("foreign", "reduce", (foreign,), SumReducer()),))
            with self.assertRaisesRegex(ValueError, "belong to the bound Runtime"):
                BatchBindings(first, batch)


if __name__ == "__main__":
    unittest.main()
