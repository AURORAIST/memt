import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Region, Runtime
from memt_stack.matrix_memory.errors import DataUnavailable, TransactionConflict


def descriptor(shape, page_shape, dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


class BoundedWorkingSetTests(unittest.TestCase):
    def test_large_matrix_is_backed_by_disk_and_host_cache_stays_bounded(self):
        source = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
        runtime = Runtime(working_set_bytes=16)  # exactly one 2x2 float32 Page
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            created = runtime.stats()
            self.assertEqual(created.working_set_limit_bytes, 16)
            self.assertLessEqual(created.host_bytes, 16)
            self.assertEqual(created.disk_bytes, source.nbytes)
            self.assertEqual(created.disk_replica_count, 16)
            self.assertEqual(created.resident_page_count, 1)

            streamed = np.empty_like(source)
            chunks = 0
            for global_region, payload in handle.iter_pages():
                slices = tuple(
                    slice(start, stop)
                    for start, stop in zip(global_region.starts, global_region.stops)
                )
                streamed[slices] = payload
                chunks += 1
                self.assertLessEqual(runtime.stats().host_bytes, 16)

            self.assertEqual(chunks, 16)
            np.testing.assert_array_equal(streamed, source)
            np.testing.assert_array_equal(handle.read(), source)

            stats = runtime.stats()
            self.assertLessEqual(stats.host_bytes, stats.working_set_limit_bytes)
            self.assertLessEqual(stats.host_peak_bytes, stats.working_set_limit_bytes)
            self.assertGreater(stats.cache_miss_count, 0)
            self.assertGreater(stats.eviction_count, 0)
        finally:
            runtime.close()

    def test_zero_capacity_reads_directly_from_backing_store(self):
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        runtime = Runtime(working_set_bytes=0)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            stats = runtime.stats()
            self.assertEqual(stats.host_bytes, 0)
            self.assertEqual(stats.resident_page_count, 0)
            np.testing.assert_array_equal(handle.read(), source)
            self.assertEqual(runtime.stats().host_bytes, 0)
            self.assertGreater(runtime.stats().cache_miss_count, 0)
        finally:
            runtime.close()

    def test_page_larger_than_working_set_is_not_cached(self):
        source = np.arange(64, dtype=np.float32).reshape(8, 8)
        runtime = Runtime(working_set_bytes=16)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (4, 4)), source)
            self.assertEqual(runtime.stats().host_bytes, 0)
            self.assertEqual(runtime.stats().resident_page_count, 0)
            np.testing.assert_array_equal(handle.read(), source)
            self.assertEqual(runtime.stats().host_bytes, 0)
        finally:
            runtime.close()

    def test_transaction_staging_is_file_backed_and_commit_is_bounded(self):
        source = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
        replacement = np.full_like(source, -5)
        runtime = Runtime(working_set_bytes=16)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            tx = handle.begin_transaction()
            tx.overwrite(replacement)

            self.assertEqual(tx.staging_disk_bytes, replacement.nbytes)
            self.assertLessEqual(tx.staging_max_page_buffer_bytes, 16)
            self.assertLessEqual(runtime.stats().host_bytes, 16)

            result = tx.commit()
            self.assertTrue(result.committed)
            np.testing.assert_array_equal(handle.read(), replacement)
            stats = runtime.stats()
            self.assertLessEqual(stats.host_bytes, 16)
            self.assertLessEqual(stats.host_peak_bytes, 16)
            self.assertEqual(stats.working_set_limit_bytes, 16)
        finally:
            runtime.close()

    def test_sparse_and_dense_updates_cross_many_pages_under_small_budget(self):
        source = np.zeros((10, 10), dtype=np.int64)
        runtime = Runtime(working_set_bytes=32)  # two 2x2 int64 Pages
        try:
            handle = runtime.create_matrix(
                descriptor(source.shape, (2, 2), "int64"), source
            )
            expected = source.copy()
            patch = np.arange(36, dtype=np.int64).reshape(6, 6) + 100
            expected[1:7, 1:7] = patch
            coords = np.array([[0, 0], [9, 9], [4, 8]], dtype=np.int64)
            values = np.array([501, 502, 503], dtype=np.int64)
            for coordinate, value in zip(coords, values):
                expected[tuple(coordinate)] = value

            tx = handle.begin_transaction()
            tx.write(Region((1, 1), (7, 7)), patch)
            tx.write_sparse(coords, values)
            self.assertGreater(tx.staging_disk_bytes, 32)
            self.assertLessEqual(tx.staging_max_page_buffer_bytes, 32)
            tx.commit()

            np.testing.assert_array_equal(handle.read(), expected)
            self.assertLessEqual(runtime.stats().host_bytes, 32)
        finally:
            runtime.close()

    def test_old_snapshot_remains_readable_after_cache_evictions_and_commit(self):
        source = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
        runtime = Runtime(working_set_bytes=16)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            old = handle.snapshot()
            replacement = np.full_like(source, 77)
            with handle.begin_transaction() as tx:
                tx.overwrite(replacement)
                tx.commit()

            np.testing.assert_array_equal(handle.read(snapshot=old), source)
            np.testing.assert_array_equal(handle.read(), replacement)
            self.assertLessEqual(runtime.stats().host_bytes, 16)
            old.close()
        finally:
            runtime.close()

    def test_rollback_removes_staging_files_and_does_not_publish(self):
        source = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
        runtime = Runtime(working_set_bytes=16)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            root_before = runtime.object_store.get(handle.object_id).published_manifest_id
            tx = handle.begin_transaction()
            tx.overwrite(np.full_like(source, -1))
            staging_dir = tx._staged_pages.directory
            self.assertTrue(staging_dir.exists())
            self.assertGreater(tx.staging_disk_bytes, 0)
            tx.rollback()

            self.assertFalse(staging_dir.exists())
            self.assertEqual(
                runtime.object_store.get(handle.object_id).published_manifest_id,
                root_before,
            )
            np.testing.assert_array_equal(handle.read(), source)
            self.assertLessEqual(runtime.stats().host_bytes, 16)
        finally:
            runtime.close()

    def test_runtime_close_removes_temporary_backing_files(self):
        runtime = Runtime(working_set_bytes=16)
        runtime.create_matrix(
            descriptor((4, 4), (2, 2)), np.ones((4, 4), dtype=np.float32)
        )
        backing_dir = runtime.disk_store.directory
        self.assertTrue(backing_dir.exists())
        runtime.close()
        self.assertFalse(backing_dir.exists())

    def test_iter_pages_holds_snapshot_until_generator_finishes(self):
        runtime = Runtime(working_set_bytes=16)
        handle = runtime.create_matrix(
            descriptor((4, 4), (2, 2)), np.ones((4, 4), dtype=np.float32)
        )
        try:
            iterator = handle.iter_pages()
            self.assertEqual(runtime.snapshot_manager.active_count, 0)
            next(iterator)
            self.assertEqual(runtime.snapshot_manager.active_count, 1)
            with self.assertRaises(RuntimeError):
                runtime.close()
            iterator.close()
            self.assertEqual(runtime.snapshot_manager.active_count, 0)
        finally:
            runtime.close()

    def test_invalid_resident_copy_is_recovered_from_backing(self):
        source = np.ones((2, 2), dtype=np.float32)
        runtime = Runtime(working_set_bytes=16)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            page_version_id = next(iter(
                runtime.manifest_store.get_segment(
                    runtime.manifest_store.get_manifest(
                        runtime.object_store.get(handle.object_id).published_manifest_id
                    ).segment_version_id
                ).page_map.entries
            ))[1]
            replica = runtime.host_store.catalog.find_valid_host_replica(page_version_id)
            runtime.host_store.invalidate_replica(replica.replica_id)
            np.testing.assert_array_equal(handle.read(), source)
            self.assertEqual(runtime.stats().cache_recovery_count, 1)
        finally:
            runtime.close()



    def test_lru_hit_refreshes_recency_before_the_next_eviction(self):
        source = np.arange(12, dtype=np.float32).reshape(2, 6)
        runtime = Runtime(working_set_bytes=32)  # two 2x2 Pages
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            # Creation leaves logical Pages 1 and 2 resident.
            self.assertEqual(runtime.stats().resident_page_count, 2)
            # Touch Page 1, then Page 0. Page 2 should be the eviction victim.
            np.testing.assert_array_equal(
                handle.read(Region((0, 2), (2, 4))), source[:, 2:4]
            )
            np.testing.assert_array_equal(
                handle.read(Region((0, 0), (2, 2))), source[:, 0:2]
            )
            before = runtime.stats()
            # Page 1 must still be resident because its hit refreshed recency.
            np.testing.assert_array_equal(
                handle.read(Region((0, 2), (2, 4))), source[:, 2:4]
            )
            after = runtime.stats()
            self.assertEqual(after.eviction_count, before.eviction_count)
            self.assertGreaterEqual(after.cache_hit_count, 2)
            self.assertLessEqual(after.host_bytes, 32)
        finally:
            runtime.close()

    def test_concurrent_readers_share_a_tiny_cache_safely(self):
        source = np.arange(24 * 24, dtype=np.float32).reshape(24, 24)
        runtime = Runtime(working_set_bytes=16)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            regions = [
                Region((0, 0), (8, 8)),
                Region((8, 8), (16, 16)),
                Region((16, 16), (24, 24)),
                Region((2, 10), (14, 22)),
            ] * 4

            def read_region(region):
                return handle.read(region)

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(read_region, regions))

            for region, result in zip(regions, results):
                slices = tuple(
                    slice(start, stop)
                    for start, stop in zip(region.starts, region.stops)
                )
                np.testing.assert_array_equal(result, source[slices])
            self.assertLessEqual(runtime.stats().host_bytes, 16)
            self.assertLessEqual(runtime.stats().host_peak_bytes, 16)
        finally:
            runtime.close()

    def test_conflicting_transaction_removes_unpublished_disk_pages(self):
        source = np.zeros((8, 8), dtype=np.float32)
        runtime = Runtime(working_set_bytes=16)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            tx1 = handle.begin_transaction()
            tx2 = handle.begin_transaction()
            tx1.write(Region((0, 0), (1, 1)), np.array([[1]], dtype=np.float32))
            tx2.write(Region((7, 7), (8, 8)), np.array([[2]], dtype=np.float32))
            tx1.commit()
            before_loser = runtime.stats()
            with self.assertRaises(TransactionConflict):
                tx2.commit()
            after_loser = runtime.stats()
            self.assertEqual(after_loser.disk_bytes, before_loser.disk_bytes)
            self.assertEqual(
                after_loser.disk_replica_count, before_loser.disk_replica_count
            )
            self.assertLessEqual(after_loser.host_bytes, 16)
        finally:
            runtime.close()

    def test_append_works_when_old_and_new_pages_exceed_budget(self):
        original = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
        appended = np.full((3, 4), 88, dtype=np.float32)
        runtime = Runtime(working_set_bytes=16)
        try:
            handle = runtime.create_matrix(
                descriptor(original.shape, (2, 2)), original
            )
            expected = np.concatenate([original, appended], axis=0)
            with handle.begin_transaction() as tx:
                tx.append(axis=0, data=appended)
                self.assertGreater(tx.staging_disk_bytes, 16)
                tx.commit()
            np.testing.assert_array_equal(handle.read(), expected)
            self.assertEqual(handle.descriptor().shape, (6, 4))
            self.assertLessEqual(runtime.stats().host_bytes, 16)
        finally:
            runtime.close()



    def test_missing_backing_file_is_reported_as_unavailable(self):
        source = np.ones((2, 2), dtype=np.float32)
        runtime = Runtime(working_set_bytes=0)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            page_version_id = next(iter(
                runtime.manifest_store.get_segment(
                    runtime.manifest_store.get_manifest(
                        runtime.object_store.get(handle.object_id).published_manifest_id
                    ).segment_version_id
                ).page_map.entries
            ))[1]
            runtime.disk_store._paths[page_version_id].unlink()
            with self.assertRaises(DataUnavailable):
                handle.read()
        finally:
            runtime.close()

    def test_backing_checksum_detects_corrupted_page_after_eviction(self):
        source = np.arange(4, dtype=np.float32).reshape(2, 2)
        runtime = Runtime(working_set_bytes=0)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            page_version_id = next(iter(
                runtime.manifest_store.get_segment(
                    runtime.manifest_store.get_manifest(
                        runtime.object_store.get(handle.object_id).published_manifest_id
                    ).segment_version_id
                ).page_map.entries
            ))[1]
            path = runtime.disk_store._paths[page_version_id]
            with path.open("r+b") as file:
                first = file.read(1)
                file.seek(0)
                file.write(bytes([first[0] ^ 0xFF]))
            from memt_stack.matrix_memory.errors import DataCorruption
            with self.assertRaises(DataCorruption):
                handle.read()
        finally:
            runtime.close()

    def test_unlimited_mode_is_explicit_and_keeps_all_pages_resident(self):
        source = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
        runtime = Runtime(working_set_bytes=None)
        try:
            handle = runtime.create_matrix(descriptor(source.shape, (2, 2)), source)
            stats = runtime.stats()
            self.assertIsNone(stats.working_set_limit_bytes)
            self.assertEqual(stats.resident_page_count, 16)
            self.assertEqual(stats.host_bytes, source.nbytes)
            self.assertEqual(stats.eviction_count, 0)
            np.testing.assert_array_equal(handle.read(), source)
        finally:
            runtime.close()

    def test_zero_initialization_allocates_and_writes_one_page_at_a_time(self):
        runtime = Runtime(working_set_bytes=16)
        try:
            handle = runtime.create_matrix(descriptor((8, 8), (2, 2)))
            self.assertEqual(runtime.stats().disk_bytes, 8 * 8 * 4)
            self.assertLessEqual(runtime.stats().host_bytes, 16)
            np.testing.assert_array_equal(handle.read(), np.zeros((8, 8), np.float32))
        finally:
            runtime.close()

    def test_invalid_working_set_capacity_rejected(self):
        for invalid in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                Runtime(working_set_bytes=invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
