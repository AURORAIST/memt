import unittest
from unittest.mock import patch

import numpy as np

from memt_stack.matrix_memory import (
    AddOperation,
    AffineOperation,
    LayoutDescriptor,
    MatrixDescriptor,
    Region,
    ResourceBudget,
    ResourceBudgetExceeded,
    Runtime,
    StreamingExecutionError,
    StreamingPlanError,
    TransactionConflict,
)
from memt_stack.matrix_memory.errors import DataCorruption, ObjectNotFound


def matrix(shape, pages, dtype="float32"):
    return MatrixDescriptor(
        dtype, shape, pages, LayoutDescriptor("logical-c", tuple(range(len(shape))), 0)
    )


def open_cpu(**limits):
    values = dict(
        device_bytes=4096,
        host_payload_bytes=16_384,
        pinned_bytes=0,
        storage_bytes=1 << 20,
        cached_metadata_entries=1024,
    )
    values.update(limits)
    return Runtime.open(device="cpu", budget=ResourceBudget(**values))


class StandaloneRuntimeTests(unittest.TestCase):
    def test_packed_commit_adopts_extents_without_rereading_or_copying_output(self):
        data = np.arange(64, dtype=np.float32).reshape(8, 8)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(matrix(data.shape, (4, 4)), data)
            original = handle.snapshot()
            try:
                self.assertEqual(runtime.stats().disk_bytes, data.nbytes)
                self.assertEqual(len(list(runtime.disk_store.directory.glob("*.pack"))), 1)
                with handle.begin_transaction() as tx:
                    tx.overwrite(data + 1)
                    with patch.object(
                        runtime.disk_store,
                        "read_extent",
                        side_effect=AssertionError("commit reread"),
                    ):
                        commit = tx.commit()
                self.assertTrue(commit.committed)
                self.assertEqual(commit.candidate_payload_bytes_written, data.nbytes)
                self.assertEqual(commit.published_payload_bytes, data.nbytes)
                self.assertEqual(runtime.stats().disk_bytes, 2 * data.nbytes)
                np.testing.assert_array_equal(handle.read(snapshot=original), data)
                np.testing.assert_array_equal(handle.read(), data + 1)
            finally:
                original.close()
            runtime.collect_garbage()
            self.assertEqual(runtime.stats().disk_bytes, data.nbytes)
            self.assertFalse(list(runtime.disk_store.directory.glob("*.page")))

    def test_single_page_larger_than_pool_splits_without_staging_rewrites(self):
        data = np.arange(64, dtype=np.int64).reshape(8, 8)
        with open_cpu(device_bytes=64) as runtime:
            source = runtime.create_matrix(matrix(data.shape, (4, 4), "int64"), data)
            result = runtime.map(AffineOperation(2, 1), source)
            np.testing.assert_array_equal(result.handle.read(), data * 2 + 1)
            self.assertEqual(runtime.reduce(result.handle).value, int((data * 2 + 1).sum()))
            self.assertEqual(result.report.logical_page_shape, (4, 4))
            self.assertLess(np.prod(result.report.execution_tile_shape), 16)
            self.assertLessEqual(result.report.peak_pool_allocated_bytes, 64)
            self.assertEqual(result.report.candidate_payload_bytes_written, data.nbytes)
            self.assertEqual(result.report.published_payload_bytes, data.nbytes)

    def test_grouped_tiles_and_different_logical_page_layouts(self):
        left_data = np.arange(63, dtype=np.float32).reshape(7, 9)
        right_data = np.full((7, 9), 4, dtype=np.float32)
        with open_cpu() as runtime:
            left = runtime.create_matrix(matrix(left_data.shape, (2, 3)), left_data)
            right = runtime.create_matrix(matrix(right_data.shape, (3, 4)), right_data)
            result = runtime.map(AddOperation(), left, right, tile_shape=(4, 6))
            self.assertEqual(result.report.execution_tile_shape, (4, 6))
            self.assertEqual(result.report.logical_page_shape, (2, 3))
            self.assertEqual(result.report.tiles_processed, 4)
            self.assertEqual(result.report.candidate_payload_bytes_written, left_data.nbytes)
            np.testing.assert_array_equal(result.handle.read(), left_data + right_data)

    def test_hidden_candidate_is_never_observable_and_rolls_back(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            handle = runtime.create_matrix(matrix(data.shape, (2, 2)), data)
            original_count = runtime.stats().object_count
            original_bytes = runtime.stats().disk_bytes
            test = self

            class BrokenOperation(AffineOperation):
                def process_tile(self, inputs, output, workspace, tile, stream):
                    super().process_tile(inputs, output, workspace, tile, stream)
                    test.assertEqual(runtime.stats().object_count, original_count)
                    hidden_id = next(iter(runtime._unpublished_roots))
                    with test.assertRaises(ObjectNotFound):
                        runtime.open_matrix(hidden_id)
                    if tile.coordinate == (0, 1):
                        raise RuntimeError("injected tile failure")

            with self.assertRaisesRegex(StreamingExecutionError, "injected tile failure"):
                runtime.map(BrokenOperation(2, 0), handle)
            self.assertEqual(runtime.stats().object_count, original_count)
            self.assertEqual(runtime.stats().disk_bytes, original_bytes)
            self.assertFalse(runtime._unpublished_roots)
            np.testing.assert_array_equal(handle.read(), data)

    def test_storage_quota_and_commit_conflict_preserve_published_data(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu(storage_bytes=90) as runtime:
            handle = runtime.create_matrix(matrix(data.shape, (2, 2)), data)
            with self.assertRaises(ResourceBudgetExceeded):
                runtime.map(AffineOperation(2, 0), handle, destination=handle)
            with self.assertRaises(ResourceBudgetExceeded):
                with handle.begin_transaction() as tx:
                    tx.overwrite(data + 7)
            self.assertEqual(runtime.stats().disk_bytes, data.nbytes)
            np.testing.assert_array_equal(handle.read(), data)

        with open_cpu() as runtime:
            handle = runtime.create_matrix(matrix(data.shape, (2, 2)), data)
            patch_region = Region((0, 0), (2, 2))
            with handle.begin_transaction() as first, handle.begin_transaction() as second:
                first.write(patch_region, np.full((2, 2), 9, np.float32))
                second.write(patch_region, np.full((2, 2), 7, np.float32))
                first.commit()
                with self.assertRaises(TransactionConflict):
                    second.commit()
            np.testing.assert_array_equal(handle.read(patch_region), np.full((2, 2), 9, np.float32))
            self.assertEqual(runtime.stats().disk_bytes, data.nbytes + 16)

    def test_import_chunks_requires_full_coverage_and_accepts_out_of_order_pages(self):
        descriptor = matrix((2, 4), (2, 2))
        first = (Region((0, 0), (2, 2)), np.ones((2, 2), np.float32))
        second = (Region((0, 2), (2, 4)), np.full((2, 2), 2, np.float32))
        with open_cpu() as runtime:
            with self.assertRaisesRegex(RuntimeError, "has no staged payload"):
                runtime.create_matrix(descriptor, chunks=iter((first,)))
            self.assertEqual(runtime.stats().disk_bytes, 0)
            self.assertEqual(runtime.stats().object_count, 0)
            handle = runtime.create_matrix(descriptor, chunks=iter((second, first)))
            np.testing.assert_array_equal(handle.read(), [[1, 1, 2, 2], [1, 1, 2, 2]])
            self.assertEqual(runtime.stats().object_count, 1)

    def test_append_and_sparse_update_share_unchanged_page_versions(self):
        data = np.arange(15, dtype=np.float32).reshape(5, 3)
        with open_cpu() as runtime:
            source = runtime.create_matrix(matrix(data.shape, (3, 2)), data)
            with source.snapshot() as old:
                with source.begin_transaction() as tx:
                    tx.append(0, np.full((2, 3), 5, np.float32))
                    tx.write_sparse([[0, 0], [6, 1]], [53, 77])
                    result = tx.commit()
                self.assertGreater(result.reused_pages, 0)
                expected = np.vstack((data, np.full((2, 3), 5, np.float32)))
                expected[0, 0], expected[6, 1] = 53, 77
                np.testing.assert_array_equal(source.read(), expected)
                np.testing.assert_array_equal(source.read(snapshot=old), data)

    def test_resize_shrink_then_grow_does_not_resurrect_discarded_cells(self):
        data = np.arange(35, dtype=np.float32).reshape(5, 7)
        with open_cpu() as runtime:
            source = runtime.create_matrix(matrix(data.shape, (2, 3)), data)
            with source.snapshot() as old, source.begin_transaction() as tx:
                tx.resize((3, 4))
                tx.resize((6, 8), fill_value=-1)
                expected = np.full((6, 8), -1, np.float32)
                expected[:3, :4] = data[:3, :4]
                np.testing.assert_array_equal(tx.read(), expected)
                tx.commit()
                np.testing.assert_array_equal(source.read(), expected)
                np.testing.assert_array_equal(source.read(snapshot=old), data)

    def test_map_rejects_destination_change_between_binding_and_transaction(self):
        data = np.arange(16, dtype=np.float32).reshape(4, 4)
        with open_cpu() as runtime:
            source = runtime.create_matrix(matrix(data.shape, (2, 2)), data)
            destination = runtime.create_matrix(matrix(data.shape, (2, 2)), data)
            begin = destination.begin_transaction
            with begin() as writer:
                writer.overwrite(data + 7)

                def after_competing_publish():
                    writer.commit()
                    return begin()

                with patch.object(
                    destination, "begin_transaction", side_effect=after_competing_publish
                ):
                    with self.assertRaises(TransactionConflict):
                        runtime.map(AffineOperation(2, 0), source, destination=destination)
            np.testing.assert_array_equal(destination.read(), data + 7)

    def test_large_read_requires_iterator_and_pack_checksum_is_checked(self):
        data = np.arange(512, dtype=np.float32).reshape(32, 16)
        with open_cpu(host_payload_bytes=2048) as runtime:
            handle = runtime.create_matrix(matrix(data.shape, (4, 4)), data)
            with self.assertRaises(ResourceBudgetExceeded):
                handle.read()
            for region, page in handle.iter_pages():
                slices = tuple(slice(a, b) for a, b in zip(region.starts, region.stops))
                np.testing.assert_array_equal(page, data[slices])
            path = next(runtime.disk_store.directory.glob("*.pack"))
            with path.open("r+b") as stream:
                stream.write(b"bad!")
            with self.assertRaises(DataCorruption):
                handle.read(Region((0, 0), (1, 1)))

    def test_cuda_native_overlap_and_subpage_paths(self):
        try:
            import torch
        except ImportError:
            torch = None
        if torch is None or not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        data = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
        budget = ResourceBudget(device_bytes=16 << 10, host_payload_bytes=1 << 20, pinned_bytes=0)
        with Runtime.open(device="cuda:0", budget=budget) as runtime:
            source = runtime.create_matrix(matrix(data.shape, (128, 64)), data)
            result = runtime.map(AffineOperation(2, 1), source)
            self.assertFalse(result.report.overlap_enabled)
            self.assertLessEqual(result.report.peak_pool_allocated_bytes, budget.device_bytes)
            np.testing.assert_array_equal(result.handle.read(), data * 2 + 1)
            self.assertEqual(
                runtime.reduce(result.handle).value, float((data * 2 + 1).sum(dtype=np.float64))
            )
            with self.assertRaises(StreamingPlanError):
                runtime.map(AffineOperation(), source, execution="overlapped")

        budget = ResourceBudget(
            device_bytes=64 << 10, host_payload_bytes=1 << 20, pinned_bytes=64 << 10
        )
        with Runtime.open(device="cuda:0", budget=budget) as runtime:
            source = runtime.create_matrix(matrix(data.shape, (32, 64)), data)
            result = runtime.map(AffineOperation(2, 1), source)
            self.assertTrue(result.report.overlap_enabled)
            self.assertLessEqual(result.report.pinned_staging_capacity_bytes, budget.pinned_bytes)
            np.testing.assert_array_equal(result.handle.read(), data * 2 + 1)


if __name__ == "__main__":
    unittest.main()
