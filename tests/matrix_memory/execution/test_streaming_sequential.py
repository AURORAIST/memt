import unittest

import numpy as np

from memt_stack.matrix_memory import (
    AccessPlan,
    AddOperation,
    AffineOperation,
    BytearrayDeviceBackend,
    DevicePool,
    LayoutDescriptor,
    MatrixDescriptor,
    Region,
    Runtime,
    StencilOperation,
    StreamingExecutionError,
    StreamingExecutor,
    StreamingPlanError,
    SumReducer,
    TransactionConflict,
)


class ScratchCopyOperation:
    workspace_bytes = 16
    name = "scratch-copy"

    def process_tile(self, inputs, output, workspace, tile, stream):
        source = np.ascontiguousarray(inputs[0])
        workspace[:] = source.view(np.uint8).reshape(-1)
        np.copyto(output, source)


class ScratchSumReducer:
    workspace_bytes = 8
    name = "scratch-sum"

    def initial(self):
        return 0.0

    def consume_tile(self, page, workspace, tile, stream):
        workspace[:8] = np.asarray([tile.region.size], dtype=np.int64).view(np.uint8)
        return float(np.sum(page, dtype=np.float64))

    def combine(self, accumulator, partial):
        return accumulator + partial

    def finalize(self, accumulator):
        return accumulator


class FailAfterTiles:
    workspace_bytes = 0

    def __init__(self, fail_after=2):
        self.fail_after = fail_after
        self.calls = 0

    def process_tile(self, inputs, output, workspace, tile, stream):
        self.calls += 1
        if self.calls > self.fail_after:
            raise RuntimeError("injected tile failure")
        np.copyto(output, inputs[0])


class ConcurrentCommitOperation:
    workspace_bytes = 0

    def __init__(self, destination):
        self.destination = destination
        self.did_commit = False

    def process_tile(self, inputs, output, workspace, tile, stream):
        np.copyto(output, inputs[0])
        if not self.did_commit:
            with self.destination.begin_transaction() as tx:
                tx.write(Region((0, 0), (2, 2)), np.full((2, 2), 999, dtype=np.float32))
                tx.commit()
            self.did_commit = True


class Step9StreamingTests(unittest.TestCase):
    def make_descriptor(self, shape=(16, 16), page_shape=(2, 2), dtype="float32", axis_order=None):
        rank = len(shape)
        if axis_order is None:
            axis_order = tuple(range(rank))
        return MatrixDescriptor(
            dtype=dtype,
            shape=shape,
            page_shape=page_shape,
            layout=LayoutDescriptor("stream-test", tuple(axis_order), 0),
        )

    def make_runtime(self, pool_bytes=32, cache_bytes=None, alignment=1, host_bytes=128):
        pool = DevicePool(pool_bytes, backend=BytearrayDeviceBackend(), alignment=alignment)
        runtime = Runtime(
            working_set_bytes=host_bytes,
            device_pool=pool,
            device_cache_bytes=pool_bytes if cache_bytes is None else cache_bytes,
            owns_device_pool=False,
        )
        return runtime, pool

    def test_access_plan_is_lazy_and_respects_axis_order(self):
        descriptor = self.make_descriptor(
            shape=(4, 6, 4), page_shape=(2, 3, 2), axis_order=(1, 0, 2)
        )
        plan = AccessPlan.for_map(
            (descriptor,),
            descriptor,
            workspace_bytes=0,
            pool_capacity_bytes=96,
            residency_capacity_bytes=48,
            alignment=1,
        )
        tiles = list(plan.iter_tiles())
        self.assertEqual(plan.tile_count, 8)
        self.assertEqual(tiles[0].coordinate, (0, 0, 0))
        self.assertEqual(tiles[1].coordinate, (0, 0, 1))
        self.assertEqual(tiles[2].coordinate, (1, 0, 0))
        self.assertEqual(tiles[0].region.shape, (2, 3, 2))

    def test_plan_rejects_a_tile_that_cannot_fit_before_allocating_output(self):
        runtime, pool = self.make_runtime(pool_bytes=31)
        try:
            descriptor = self.make_descriptor(shape=(4, 4), page_shape=(2, 2))
            source = runtime.create_matrix(descriptor, np.ones((4, 4), np.float32))
            before = runtime.object_store.count()
            with self.assertRaises(StreamingPlanError):
                StreamingExecutor(runtime).transform(source, AffineOperation())
            self.assertEqual(runtime.object_store.count(), before)
        finally:
            runtime.close()
            pool.close()

    def test_matrix_larger_than_pool_completes_full_affine_update(self):
        runtime, pool = self.make_runtime(pool_bytes=32)
        source_data = np.arange(16 * 16, dtype=np.float32).reshape(16, 16)
        descriptor = self.make_descriptor()
        source = runtime.create_matrix(descriptor, source_data)
        try:
            executor = StreamingExecutor(runtime)
            result = executor.transform(source, AffineOperation(scale=1.5, bias=-2.0))
            np.testing.assert_allclose(result.handle.read(), source_data * 1.5 - 2.0)
            report = result.report
            self.assertEqual(report.tile_count, descriptor.page_count)
            self.assertEqual(report.tiles_processed, descriptor.page_count)
            self.assertEqual(report.input_bytes_processed, source_data.nbytes)
            self.assertEqual(report.output_bytes_written, source_data.nbytes)
            self.assertLess(source_data.nbytes, 0x7FFFFFFF)
            self.assertGreater(source_data.nbytes, pool.capacity_bytes)
            self.assertLessEqual(report.peak_pool_allocated_bytes, pool.capacity_bytes)
            self.assertLessEqual(report.peak_resident_page_bytes, pool.capacity_bytes)
            self.assertEqual(report.max_host_output_page_bytes, 16)
            self.assertEqual(report.max_staged_page_bytes, 16)
            self.assertGreater(report.device_evictions, 0)
            self.assertTrue(report.committed)
            self.assertEqual(result.handle.descriptor().shape, descriptor.shape)
        finally:
            runtime.close()
            pool.close()

    def test_reduce_sum_queries_full_matrix_without_assembling_it(self):
        runtime, pool = self.make_runtime(pool_bytes=16, cache_bytes=16)
        data = np.arange(16 * 16, dtype=np.float32).reshape(16, 16)
        descriptor = self.make_descriptor()
        handle = runtime.create_matrix(descriptor, data)
        try:
            result = StreamingExecutor(runtime).reduce(handle, SumReducer())
            self.assertEqual(result.value, float(np.sum(data, dtype=np.float64)))
            self.assertEqual(result.report.tiles_processed, descriptor.page_count)
            self.assertEqual(result.report.input_bytes_processed, data.nbytes)
            self.assertEqual(result.report.output_bytes_written, 0)
            self.assertLessEqual(result.report.peak_pool_allocated_bytes, pool.capacity_bytes)
            self.assertGreater(data.nbytes, pool.capacity_bytes)
        finally:
            runtime.close()
            pool.close()

    def test_two_input_add_uses_a_single_bounded_tile_working_set(self):
        runtime, pool = self.make_runtime(pool_bytes=48, cache_bytes=48, host_bytes=64)
        descriptor = self.make_descriptor(shape=(4, 4), page_shape=(2, 2))
        left_data = np.arange(16, dtype=np.float32).reshape(4, 4)
        right_data = np.full((4, 4), 10, dtype=np.float32)
        left = runtime.create_matrix(descriptor, left_data)
        right = runtime.create_matrix(descriptor, right_data)
        try:
            result = StreamingExecutor(runtime).transform((left, right), AddOperation())
            np.testing.assert_array_equal(result.handle.read(), left_data + right_data)
            self.assertEqual(result.report.minimum_pool_bytes, 48)
            self.assertLessEqual(result.report.peak_pool_allocated_bytes, 48)
            self.assertEqual(result.report.input_bytes_processed, 2 * left_data.nbytes)
        finally:
            runtime.close()
            pool.close()

    def test_existing_destination_is_updated_atomically_and_snapshot_is_stable(self):
        runtime, pool = self.make_runtime(pool_bytes=32, host_bytes=64)
        descriptor = self.make_descriptor(shape=(4, 4), page_shape=(2, 2))
        original = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(descriptor, original)
        old_snapshot = handle.snapshot()
        try:
            result = StreamingExecutor(runtime).transform(
                handle, AffineOperation(scale=2, bias=1), destination=handle
            )
            self.assertIs(result.handle, handle)
            np.testing.assert_array_equal(handle.read(), original * 2 + 1)
            np.testing.assert_array_equal(handle.read(snapshot=old_snapshot), original)
            self.assertTrue(result.report.committed)
        finally:
            old_snapshot.close()
            runtime.collect_garbage()
            runtime.close()
            pool.close()

    def test_custom_operation_workspace_is_allocated_from_device_pool(self):
        runtime, pool = self.make_runtime(pool_bytes=48, cache_bytes=48)
        descriptor = self.make_descriptor(shape=(4, 4), page_shape=(2, 2))
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(descriptor, data)
        try:
            result = StreamingExecutor(runtime).transform(handle, ScratchCopyOperation())
            np.testing.assert_array_equal(result.handle.read(), data)
            self.assertEqual(result.report.workspace_bytes_per_tile, 16)
            self.assertEqual(result.report.minimum_pool_bytes, 48)
            self.assertLessEqual(result.report.peak_pool_allocated_bytes, pool.capacity_bytes)
        finally:
            runtime.close()
            pool.close()

    def test_failed_new_output_is_removed_and_source_is_unchanged(self):
        runtime, pool = self.make_runtime(pool_bytes=32)
        descriptor = self.make_descriptor(shape=(8, 8), page_shape=(2, 2))
        data = np.arange(64, dtype=np.float32).reshape(8, 8)
        source = runtime.create_matrix(descriptor, data)
        before_objects = runtime.object_store.count()
        try:
            with self.assertRaises(StreamingExecutionError):
                StreamingExecutor(runtime).transform(source, FailAfterTiles(2))
            self.assertEqual(runtime.object_store.count(), before_objects)
            np.testing.assert_array_equal(source.read(), data)
            self.assertEqual(runtime.lifecycle.active_lease_count, 0)
            self.assertEqual(runtime.stats().device_residency.active_page_leases, 0)
        finally:
            runtime.close()
            pool.close()

    def test_failed_existing_destination_update_rolls_back(self):
        runtime, pool = self.make_runtime(pool_bytes=32)
        descriptor = self.make_descriptor(shape=(8, 8), page_shape=(2, 2))
        source_data = np.arange(64, dtype=np.float32).reshape(8, 8)
        destination_data = np.full((8, 8), -7, dtype=np.float32)
        source = runtime.create_matrix(descriptor, source_data)
        destination = runtime.create_matrix(descriptor, destination_data)
        try:
            with self.assertRaises(StreamingExecutionError):
                StreamingExecutor(runtime).transform(
                    source, FailAfterTiles(3), destination=destination
                )
            np.testing.assert_array_equal(destination.read(), destination_data)
            np.testing.assert_array_equal(source.read(), source_data)
            self.assertEqual(runtime.lifecycle.active_lease_count, 0)
        finally:
            runtime.close()
            pool.close()

    def test_output_dtype_can_differ_from_input_dtype(self):
        runtime, pool = self.make_runtime(pool_bytes=64, host_bytes=64)
        input_descriptor = self.make_descriptor(shape=(4, 4), page_shape=(2, 2), dtype="float32")
        output_descriptor = self.make_descriptor(shape=(4, 4), page_shape=(2, 2), dtype="float64")
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        source = runtime.create_matrix(input_descriptor, data)
        try:
            result = StreamingExecutor(runtime).transform(
                source,
                AffineOperation(scale=2, bias=0.5),
                output_descriptor=output_descriptor,
            )
            self.assertEqual(result.handle.descriptor().dtype, "float64")
            np.testing.assert_allclose(result.handle.read(), data.astype(np.float64) * 2 + 0.5)
        finally:
            runtime.close()
            pool.close()

    def test_rank3_boundary_pages_stream_correctly(self):
        runtime, pool = self.make_runtime(pool_bytes=128, cache_bytes=64, host_bytes=64)
        descriptor = self.make_descriptor(shape=(3, 5, 4), page_shape=(2, 3, 2), dtype="float32")
        data = np.arange(60, dtype=np.float32).reshape(3, 5, 4)
        source = runtime.create_matrix(descriptor, data)
        try:
            result = StreamingExecutor(runtime).transform(
                source, AffineOperation(scale=-0.5, bias=4.0)
            )
            np.testing.assert_allclose(result.handle.read(), data * -0.5 + 4.0)
            self.assertEqual(result.report.tiles_processed, descriptor.page_count)
            self.assertLessEqual(result.report.peak_pool_allocated_bytes, pool.capacity_bytes)
        finally:
            runtime.close()
            pool.close()

    def test_reducer_workspace_is_accounted_and_released(self):
        runtime, pool = self.make_runtime(pool_bytes=24, cache_bytes=16)
        descriptor = self.make_descriptor(shape=(4, 4), page_shape=(2, 2))
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        source = runtime.create_matrix(descriptor, data)
        try:
            result = StreamingExecutor(runtime).reduce(source, ScratchSumReducer())
            self.assertEqual(result.value, float(np.sum(data, dtype=np.float64)))
            self.assertEqual(result.report.workspace_bytes_per_tile, 8)
            self.assertEqual(result.report.minimum_pool_bytes, 24)
            self.assertLessEqual(result.report.peak_pool_allocated_bytes, pool.capacity_bytes)
            self.assertEqual(
                pool.stats().allocated_bytes, runtime.device_residency.stats().resident_bytes
            )
        finally:
            runtime.close()
            pool.close()

    def test_alignment_gap_is_included_in_minimum_pool_requirement(self):
        runtime, pool = self.make_runtime(pool_bytes=320, cache_bytes=64, alignment=256)
        descriptor = self.make_descriptor(shape=(4, 4), page_shape=(4, 4))
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        source = runtime.create_matrix(descriptor, data)
        try:
            result = StreamingExecutor(runtime).transform(source, AffineOperation())
            self.assertEqual(result.report.minimum_pool_bytes, 320)
            np.testing.assert_array_equal(result.handle.read(), data)
            self.assertLessEqual(result.report.peak_pool_allocated_bytes, 320)
        finally:
            runtime.close()
            pool.close()

    def test_concurrent_destination_commit_causes_conflict_not_partial_publish(self):
        runtime, pool = self.make_runtime(pool_bytes=32, host_bytes=64)
        descriptor = self.make_descriptor(shape=(4, 4), page_shape=(2, 2))
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(descriptor, data)
        try:
            with self.assertRaises(TransactionConflict):
                StreamingExecutor(runtime).transform(
                    handle, ConcurrentCommitOperation(handle), destination=handle
                )
            expected = data.copy()
            expected[:2, :2] = 999
            np.testing.assert_array_equal(handle.read(), expected)
            self.assertEqual(runtime.lifecycle.active_lease_count, 0)
            self.assertEqual(runtime.stats().device_residency.active_page_leases, 0)
        finally:
            runtime.collect_garbage()
            runtime.close()
            pool.close()

    def test_complex_matrix_streaming_and_reduction_preserve_imaginary_values(self):
        runtime, pool = self.make_runtime(pool_bytes=64, cache_bytes=32)
        descriptor = self.make_descriptor(shape=(4, 4), page_shape=(2, 2), dtype="complex64")
        data = (
            np.arange(16, dtype=np.float32).reshape(4, 4)
            + 1j * np.arange(16, 32, dtype=np.float32).reshape(4, 4)
        ).astype(np.complex64)
        source = runtime.create_matrix(descriptor, data)
        try:
            with StreamingExecutor(runtime) as executor:
                transformed = executor.transform(source, AffineOperation(scale=2.0, bias=1.0))
                reduced = executor.reduce(source, SumReducer())
            np.testing.assert_array_equal(transformed.handle.read(), data * 2.0 + 1.0)
            self.assertEqual(reduced.value, complex(np.sum(data, dtype=np.complex128)))
        finally:
            runtime.close()
            pool.close()

    def test_zero_sized_matrix_completes_without_allocating_device_pages(self):
        runtime, pool = self.make_runtime(pool_bytes=32)
        descriptor = self.make_descriptor(shape=(0, 4), page_shape=(2, 2))
        source = runtime.create_matrix(descriptor, np.empty((0, 4), dtype=np.float32))
        try:
            result = StreamingExecutor(runtime).transform(source, AffineOperation())
            self.assertEqual(result.report.tile_count, 0)
            self.assertEqual(result.report.tiles_processed, 0)
            self.assertEqual(result.handle.read().shape, (0, 4))
            self.assertEqual(
                pool.stats().allocated_bytes, runtime.device_residency.stats().resident_bytes
            )
        finally:
            runtime.close()
            pool.close()

    def test_iter_tiles_reverse_matches_the_reversed_forward_sequence(self):
        for axis_order in ((0, 1), (1, 0)):
            descriptor = self.make_descriptor(
                shape=(5, 7), page_shape=(2, 3), axis_order=axis_order
            )
            plan = AccessPlan.for_map(
                (descriptor,),
                descriptor,
                workspace_bytes=0,
                pool_capacity_bytes=64,
                residency_capacity_bytes=64,
                alignment=1,
            )
            forward = [
                (
                    tile.coordinate,
                    tile.region.starts,
                    tile.region.stops,
                    tile.input_bytes,
                    tile.output_bytes,
                )
                for tile in plan.iter_tiles()
            ]
            backward = [
                (
                    tile.coordinate,
                    tile.region.starts,
                    tile.region.stops,
                    tile.input_bytes,
                    tile.output_bytes,
                )
                for tile in plan.iter_tiles(reverse=True)
            ]
            self.assertEqual(plan.tile_count, 9)
            self.assertEqual(backward, list(reversed(forward)))

    def test_iter_tiles_reverse_of_an_empty_plan_yields_nothing(self):
        descriptor = self.make_descriptor(shape=(0, 4), page_shape=(2, 2))
        plan = AccessPlan.for_map(
            (descriptor,),
            descriptor,
            workspace_bytes=0,
            pool_capacity_bytes=64,
            residency_capacity_bytes=64,
            alignment=1,
        )
        self.assertEqual(plan.tile_count, 0)
        self.assertEqual(list(plan.iter_tiles()), [])
        self.assertEqual(list(plan.iter_tiles(reverse=True)), [])

    def test_repeated_map_alternates_scan_direction_and_reduces_h2d(self):
        # Eight 16-byte Pages with room for six of them: a forward pass over a
        # cold or fully rotated cache misses on every Page.
        runtime, pool = self.make_runtime(pool_bytes=160, cache_bytes=96)
        descriptor = self.make_descriptor(shape=(4, 8), page_shape=(2, 2))
        data = np.arange(32, dtype=np.float32).reshape(4, 8)
        source = runtime.create_matrix(descriptor, data)
        operation = AffineOperation(scale=2.0, bias=1.0)

        def run():
            before = runtime.stats().device_residency.upload_count
            result = StreamingExecutor(runtime).transform(source, operation)
            uploads = runtime.stats().device_residency.upload_count - before
            np.testing.assert_array_equal(result.handle.read(), data * 2.0 + 1.0)
            return uploads

        try:
            first = run()
            second = run()
            third = run()
            self.assertEqual(first, descriptor.page_count)
            self.assertLess(second, first)
            self.assertLessEqual(third, second)
        finally:
            runtime.close()
            pool.close()

    def test_halo_dependency_map_keeps_forward_scan_order(self):
        runtime, pool = self.make_runtime(pool_bytes=256, cache_bytes=192, host_bytes=64)
        descriptor = self.make_descriptor(shape=(9, 9), page_shape=(3, 3))
        data = np.arange(81, dtype=np.float32).reshape(9, 9)
        source = runtime.create_matrix(descriptor, data)
        padded = np.pad(data.astype(np.float64), 1)
        expected = sum(padded[dy : dy + 9, dx : dx + 9] for dy in range(3) for dx in range(3)) / 9.0

        def run():
            before = runtime.stats().device_residency.upload_count
            result = StreamingExecutor(runtime).transform(source, StencilOperation())
            uploads = runtime.stats().device_residency.upload_count - before
            np.testing.assert_allclose(result.handle.read(), expected, rtol=1e-6)
            return uploads

        try:
            first = run()
            second = run()
            self.assertEqual(first, descriptor.page_count)
            self.assertGreaterEqual(second, first)
        finally:
            runtime.close()
            pool.close()


if __name__ == "__main__":
    unittest.main()
