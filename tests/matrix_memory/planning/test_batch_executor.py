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
from memt_stack.matrix_memory.adapters.contract import (
    MemoryDescriptor,
    NumericalPolicy,
    OperatorDescriptor,
    ResourceProfile,
)
from memt_stack.matrix_memory.adapters.reference import ReferenceAdapter
from memt_stack.matrix_memory.core.region import Region
from memt_stack.matrix_memory.errors import StreamingPlanError
from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
from memt_stack.matrix_memory.planning import (
    BatchExecutionError,
    BatchSpec,
    TaskSpec,
    execute_batch,
)
from memt_stack.matrix_memory.planning.update.update_compiler import UpdateSpec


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


class BrokenReducer:
    name = "test.broken-reducer"

    def consume_tile(self, page, workspace, tile, stream):
        raise RuntimeError("injected reducer failure")


class _UpdatePolicy:
    def validate_output(self, descriptor):
        return None

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class _IncrementUpdate:
    policy = _UpdatePolicy()

    def describe_update(self, base, sources):
        if sources:
            raise ValueError("this test update accepts destination base only")
        return UpdateSpec(base, writes=(Region.full(base.shape),))

    def kernel(self, inputs, output, workspace, tile, stream, transition, *scope):
        output[...] = inputs.pages[0] + 1


class _UpdateContract:
    def describe(self, handle):
        d = handle.descriptor()
        return MemoryDescriptor(
            name="test.update",
            dtype=d.dtype,
            shape=d.shape,
            page_shape_candidates=(d.page_shape,),
            update_modes=frozenset({"overwrite"}),
        )

    def operators(self):
        return (
            OperatorDescriptor(
                name="test.increment",
                kind="update",
                input_count=1,
                factory=_IncrementUpdate,
                decomposition=object(),
                numerical=NumericalPolicy(),
                resource=ResourceProfile(lambda shape: 0, 1 << 20),
                reference=lambda inputs: inputs[0] + 1,
            ),
        )


class VABPBatchExecutorTests(unittest.TestCase):
    def test_dynamic_update_task_binds_destination_after_predecessor_commit(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(descriptor(), data)
            contract = _UpdateContract()
            batch = BatchSpec(
                (
                    TaskSpec(
                        "pre-update",
                        "map",
                        (handle,),
                        AffineOperation(1, 5),
                        destination=handle,
                    ),
                    TaskSpec.from_adapter(
                        "dynamic-increment",
                        contract,
                        "test.increment",
                        (),
                        destination=handle,
                        after=("pre-update",),
                        read_mode="after_dependencies",
                    ),
                    TaskSpec(
                        "verify",
                        "reduce",
                        (handle,),
                        SumReducer(),
                        after=("dynamic-increment",),
                        read_mode="after_dependencies",
                    ),
                )
            )
            result = execute_batch(runtime, batch)
            expected = data + 6
            np.testing.assert_array_equal(handle.read(), expected)
            self.assertEqual(result.results["verify"].value, float(expected.sum()))
            self.assertEqual(result.committed_task_ids, ("pre-update", "dynamic-increment"))
            self.assertEqual(runtime.stats().active_snapshot_count, 0)

    def test_read_only_batch_uses_shared_snapshot_and_releases_it(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(descriptor(), data)
            batch = BatchSpec(
                (
                    TaskSpec("sum-a", "reduce", (handle,), SumReducer()),
                    TaskSpec("sum-b", "reduce", (handle,), SumReducer()),
                )
            )

            result = execute_batch(runtime, batch)

            self.assertEqual(result.completed_task_ids, ("sum-a", "sum-b"))
            self.assertEqual(result.committed_task_ids, ())
            self.assertEqual(result.results["sum-a"].value, float(data.sum()))
            self.assertEqual(result.results["sum-b"].value, float(data.sum()))
            self.assertEqual(set(result.admissions), {"sum-a", "sum-b"})
            self.assertEqual(result.admissions["sum-a"].access_plan.tile_count, 4)
            self.assertEqual(runtime.stats().active_snapshot_count, 0)

    def test_writer_commit_is_visible_to_after_dependencies_reader(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(descriptor(), data)
            batch = BatchSpec(
                (
                    TaskSpec(
                        "scale",
                        "map",
                        (handle,),
                        AffineOperation(2, 1),
                        destination=handle,
                    ),
                    TaskSpec(
                        "sum-updated",
                        "reduce",
                        (handle,),
                        SumReducer(),
                        after=("scale",),
                        read_mode="after_dependencies",
                    ),
                )
            )

            result = execute_batch(runtime, batch)
            expected = data * 2 + 1

            np.testing.assert_array_equal(handle.read(), expected)
            self.assertEqual(result.results["sum-updated"].value, float(expected.sum()))
            self.assertEqual(result.committed_task_ids, ("scale",))
            self.assertEqual(runtime.stats().active_snapshot_count, 0)

    def test_multiple_in_place_updates_use_fresh_post_commit_snapshots(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(descriptor(), data)
            batch = BatchSpec(
                (
                    TaskSpec(
                        "first-update",
                        "map",
                        (handle,),
                        AffineOperation(2, 0),
                        destination=handle,
                    ),
                    TaskSpec(
                        "second-update",
                        "map",
                        (handle,),
                        AffineOperation(1, 3),
                        destination=handle,
                        after=("first-update",),
                        read_mode="after_dependencies",
                    ),
                    TaskSpec(
                        "final-sum",
                        "reduce",
                        (handle,),
                        SumReducer(),
                        after=("second-update",),
                        read_mode="after_dependencies",
                    ),
                )
            )

            result = execute_batch(runtime, batch)
            expected = data * 2 + 3

            np.testing.assert_array_equal(handle.read(), expected)
            self.assertEqual(result.results["final-sum"].value, float(expected.sum()))
            self.assertEqual(
                result.committed_task_ids,
                ("first-update", "second-update"),
            )
            self.assertEqual(runtime.stats().active_snapshot_count, 0)

    def test_failed_task_reports_prior_commits_without_claiming_batch_atomicity(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(descriptor(), data)
            batch = BatchSpec(
                (
                    TaskSpec(
                        "committed-update",
                        "map",
                        (handle,),
                        AffineOperation(1, 5),
                        destination=handle,
                    ),
                    TaskSpec(
                        "broken-read",
                        "reduce",
                        (handle,),
                        BrokenReducer(),
                        after=("committed-update",),
                        read_mode="after_dependencies",
                    ),
                )
            )

            with self.assertRaises(BatchExecutionError) as caught:
                execute_batch(runtime, batch)

            error = caught.exception
            self.assertEqual(error.task_id, "broken-read")
            self.assertEqual(error.completed_task_ids, ("committed-update",))
            self.assertEqual(error.committed_task_ids, ("committed-update",))
            np.testing.assert_array_equal(handle.read(), data + 5)
            self.assertEqual(runtime.stats().active_snapshot_count, 0)

    def test_adapter_contract_builds_and_executes_declared_operators(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(descriptor(), data)
            adapter = ReferenceAdapter()
            contract = adapter.open(handle)
            batch = BatchSpec(
                (
                    TaskSpec.from_adapter(
                        "adapter-affine",
                        contract,
                        "reference.affine",
                        (handle,),
                        destination=handle,
                    ),
                    TaskSpec.from_adapter(
                        "adapter-sum",
                        contract,
                        "reference.sum",
                        (handle,),
                        after=("adapter-affine",),
                        read_mode="after_dependencies",
                    ),
                )
            )

            result = execute_batch(runtime, batch)
            expected = data * 2 + 1

            np.testing.assert_array_equal(handle.read(), expected)
            self.assertEqual(
                result.results["adapter-sum"].value,
                float(expected.sum()),
            )
            self.assertEqual(
                result.committed_task_ids,
                ("adapter-affine",),
            )

    def test_vabp_reorders_interleaved_reads_to_reduce_actual_uploads(self):
        budget = ResourceBudget(
            device_bytes=64,
            host_payload_bytes=65_536,
            pinned_bytes=0,
            storage_bytes=1 << 20,
            cached_metadata_entries=1024,
        )
        data_a = np.arange(16, dtype=np.float32).reshape(4, 4)
        data_b = data_a + 100

        with Runtime.open(device="cpu", budget=budget) as runtime:
            matrix_a = runtime.create_matrix(descriptor(), data_a)
            matrix_b = runtime.create_matrix(descriptor(), data_b)
            batch = BatchSpec(
                (
                    TaskSpec("a1", "reduce", (matrix_a,), SumReducer()),
                    TaskSpec("b1", "reduce", (matrix_b,), SumReducer()),
                    TaskSpec("a2", "reduce", (matrix_a,), SumReducer()),
                    TaskSpec("b2", "reduce", (matrix_b,), SumReducer()),
                )
            )

            result = execute_batch(runtime, batch)

            self.assertEqual(result.plan.order, ("a1", "a2", "b1", "b2"))
            self.assertEqual(result.plan.estimated_transfer_bytes, 128)
            self.assertEqual(runtime.device_residency.stats().upload_count, 8)

        # The declaration-order baseline alternates A/B/A/B. With a four-Page
        # cache, each switch evicts the previous matrix and forces a full reload.
        with Runtime.open(device="cpu", budget=budget) as baseline:
            matrix_a = baseline.create_matrix(descriptor(), data_a)
            matrix_b = baseline.create_matrix(descriptor(), data_b)
            for handle in (matrix_a, matrix_b, matrix_a, matrix_b):
                baseline.reduce(handle)
            self.assertEqual(baseline.device_residency.stats().upload_count, 16)

    def test_access_plan_lru_estimate_matches_streaming_page_evictions(self):
        budget = ResourceBudget(
            device_bytes=64,
            host_payload_bytes=65_536,
            pinned_bytes=0,
            storage_bytes=1 << 20,
            cached_metadata_entries=1024,
        )
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        zeros = np.zeros_like(data)
        with Runtime.open(device="cpu", budget=budget) as runtime:
            source = runtime.create_matrix(descriptor(), data)
            destination_a = runtime.create_matrix(descriptor(), zeros)
            destination_b = runtime.create_matrix(descriptor(), zeros)
            batch = BatchSpec(
                (
                    TaskSpec(
                        "a",
                        "map",
                        (source,),
                        AffineOperation(1, 1),
                        destination=destination_a,
                    ),
                    TaskSpec(
                        "b",
                        "map",
                        (source,),
                        AffineOperation(1, 2),
                        destination=destination_b,
                    ),
                )
            )

            result = execute_batch(runtime, batch)

            # Each map reads four 16-byte Pages. A 16-byte output Tile leaves
            # room for only three cached input Pages, so the second forward
            # scan reloads all four after LRU eviction.
            self.assertEqual(result.plan.estimated_transfer_bytes, 128)
            self.assertEqual(runtime.device_residency.stats().upload_count, 8)
            np.testing.assert_array_equal(destination_a.read(), data + 1)
            np.testing.assert_array_equal(destination_b.read(), data + 2)

    def test_resource_preflight_rejects_late_infeasible_task_before_any_commit(self):
        budget = ResourceBudget(
            device_bytes=4096,
            host_payload_bytes=65_536,
            pinned_bytes=0,
            storage_bytes=1 << 20,
            cached_metadata_entries=1024,
        )
        with Runtime.open(device="cpu", budget=budget) as runtime:
            small_desc = MatrixDescriptor(
                "float32", (4, 4), (2, 2), LayoutDescriptor("logical-c", (0, 1), 0)
            )
            large_desc = MatrixDescriptor(
                "float32", (32, 32), (32, 32), LayoutDescriptor("logical-c", (0, 1), 0)
            )
            small_data = np.arange(16, dtype=np.float32).reshape(4, 4)
            large_data = np.arange(1024, dtype=np.float32).reshape(32, 32)
            small = runtime.create_matrix(small_desc, small_data)
            large = runtime.create_matrix(large_desc, large_data)
            batch = BatchSpec(
                (
                    TaskSpec(
                        "small-update",
                        "map",
                        (small,),
                        AffineOperation(1, 2),
                        destination=small,
                    ),
                    TaskSpec(
                        "large-update",
                        "map",
                        (large,),
                        AffineOperation(1, 2),
                        destination=large,
                    ),
                )
            )

            with self.assertRaises(StreamingPlanError):
                execute_batch(runtime, batch)

            np.testing.assert_array_equal(small.read(), small_data)
            np.testing.assert_array_equal(large.read(), large_data)
            self.assertEqual(runtime.stats().active_snapshot_count, 0)

    def test_stale_in_place_update_mode_is_rejected_before_any_commit(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(descriptor(), data)
            batch = BatchSpec(
                (
                    TaskSpec(
                        "first",
                        "map",
                        (handle,),
                        AffineOperation(2, 0),
                        destination=handle,
                    ),
                    TaskSpec(
                        "stale-second",
                        "map",
                        (handle,),
                        AffineOperation(1, 3),
                        destination=handle,
                    ),
                )
            )

            with self.assertRaisesRegex(ValueError, "after_dependencies"):
                execute_batch(runtime, batch)

            np.testing.assert_array_equal(handle.read(), data)
            self.assertEqual(runtime.stats().active_snapshot_count, 0)


if __name__ == "__main__":
    unittest.main()
