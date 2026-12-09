import unittest
import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Region, Runtime
from memt_stack.matrix_memory.errors import TransactionConflict


def make_descriptor(shape, page_shape, dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


class TransactionOverwriteTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()

    def tearDown(self):
        self.runtime.close()

    def test_full_overwrite_and_old_snapshot_isolation(self):
        original = np.arange(35, dtype=np.float32).reshape(5, 7)
        replacement = np.full((5, 7), 3.25, dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (2, 3)), original
        )
        old_snapshot = handle.snapshot()

        tx = handle.begin_transaction()
        tx.overwrite(replacement)
        np.testing.assert_array_equal(tx.read(), replacement)
        result = tx.commit()

        self.assertTrue(result.committed)
        self.assertEqual(result.generation, 1)
        self.assertEqual(result.changed_pages, 9)
        self.assertEqual(result.reused_pages, 0)
        np.testing.assert_array_equal(handle.read(), replacement)
        np.testing.assert_array_equal(
            handle.read(snapshot=old_snapshot), original
        )
        self.assertEqual(handle.descriptor().shape, original.shape)
        self.assertEqual(handle.descriptor(snapshot=old_snapshot).shape, original.shape)
        old_snapshot.close()


    def test_full_overwrite_does_not_read_old_page_payloads(self):
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        original_read_page = self.runtime.host_store.read_page

        def forbidden_old_page_read(*args, **kwargs):
            raise AssertionError("full-page overwrite must not read old page data")

        self.runtime.host_store.read_page = forbidden_old_page_read
        tx = handle.begin_transaction()
        tx.overwrite(np.full_like(source, 8))
        result = tx.commit()
        self.runtime.host_store.read_page = original_read_page
        self.assertEqual(result.changed_pages, 4)
        np.testing.assert_array_equal(handle.read(), np.full_like(source, 8))

    def test_overwrite_rejects_shape_change(self):
        source = np.ones((3, 4), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        tx = handle.begin_transaction()
        with self.assertRaises(ValueError):
            tx.overwrite(np.ones((4, 4), dtype=np.float32))
        tx.rollback()


class TransactionPartialUpdateTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()

    def tearDown(self):
        self.runtime.close()

    def test_single_page_sparse_update_reuses_unmodified_pages(self):
        original = np.arange(64, dtype=np.float32).reshape(8, 8)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (4, 4)), original
        )
        old_snapshot = handle.snapshot()
        patch = np.array([[900, 901], [902, 903]], dtype=np.float32)

        tx = handle.begin_transaction()
        tx.write(Region((1, 1), (3, 3)), patch)
        result = tx.commit()

        expected = original.copy()
        expected[1:3, 1:3] = patch
        np.testing.assert_array_equal(handle.read(), expected)
        np.testing.assert_array_equal(handle.read(snapshot=old_snapshot), original)
        self.assertEqual(result.changed_pages, 1)
        self.assertEqual(result.reused_pages, 3)
        old_snapshot.close()

    def test_cross_page_partial_update(self):
        original = np.arange(100, dtype=np.int64).reshape(10, 10)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (4, 4), "int64"), original
        )
        patch = np.full((5, 6), -7, dtype=np.int64)
        tx = handle.begin_transaction()
        tx.write(Region((3, 2), (8, 8)), patch)
        np.testing.assert_array_equal(
            tx.read(Region((2, 1), (9, 9))),
            self._expected_region(original, patch),
        )
        result = tx.commit()
        expected = original.copy()
        expected[3:8, 2:8] = patch
        np.testing.assert_array_equal(handle.read(), expected)
        self.assertGreaterEqual(result.changed_pages, 4)

    @staticmethod
    def _expected_region(original, patch):
        expected = original.copy()
        expected[3:8, 2:8] = patch
        return expected[2:9, 1:9]


    def test_rank3_sparse_scatter_updates_arbitrary_points(self):
        original = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (2, 3, 4)), original
        )
        coordinates = np.array(
            [[0, 0, 0], [1, 4, 5], [3, 2, 1], [2, 3, 4]], dtype=np.int64
        )
        values = np.array([-1, -2, -3, -4], dtype=np.float32)
        tx = handle.begin_transaction()
        tx.write_sparse(coordinates, values)
        expected = original.copy()
        for coord, value in zip(coordinates, values):
            expected[tuple(coord)] = value
        np.testing.assert_array_equal(tx.read(), expected)
        result = tx.commit()
        np.testing.assert_array_equal(handle.read(), expected)
        self.assertGreater(result.changed_pages, 1)
        self.assertGreater(result.reused_pages, 0)

    def test_sparse_scatter_rejects_duplicate_and_out_of_bounds_indices(self):
        original = np.zeros((3, 3), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (2, 2)), original
        )
        tx = handle.begin_transaction()
        with self.assertRaises(ValueError):
            tx.write_sparse([[1, 1], [1, 1]], [2, 3])
        with self.assertRaises(IndexError):
            tx.write_sparse([[3, 0]], [2])
        with self.assertRaises(TypeError):
            tx.write_sparse([[1.5, 0]], [2])
        tx.rollback()

    def test_sparse_scatter_empty_input_is_noop(self):
        original = np.ones((2, 3), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (2, 2)), original
        )
        tx = handle.begin_transaction()
        tx.write_sparse(np.empty((0, 2), dtype=np.int64), np.empty((0,), dtype=np.float32))
        result = tx.commit()
        self.assertFalse(result.committed)
        np.testing.assert_array_equal(handle.read(), original)


    def test_randomized_composed_updates_match_numpy_reference(self):
        rng = np.random.default_rng(20261206)
        original = rng.normal(size=(7, 9, 5)).astype(np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (3, 4, 2)), original
        )
        expected = original.copy()
        tx = handle.begin_transaction()

        for _ in range(25):
            starts = tuple(
                int(rng.integers(0, dim)) for dim in expected.shape
            )
            stops = tuple(
                int(rng.integers(start + 1, dim + 1))
                for start, dim in zip(starts, expected.shape)
            )
            region = Region(starts, stops)
            patch = rng.normal(size=region.shape).astype(np.float32)
            tx.write(region, patch)
            slices = tuple(slice(start, stop) for start, stop in zip(starts, stops))
            expected[slices] = patch

        flat_indices = rng.choice(expected.size, size=18, replace=False)
        sparse_coords = np.column_stack(
            np.unravel_index(flat_indices, expected.shape)
        ).astype(np.int64)
        sparse_values = rng.normal(size=18).astype(np.float32)
        tx.write_sparse(sparse_coords, sparse_values)
        for coordinate, value in zip(sparse_coords, sparse_values):
            expected[tuple(coordinate)] = value

        np.testing.assert_allclose(tx.read(), expected, rtol=0, atol=0)
        tx.commit()
        np.testing.assert_allclose(handle.read(), expected, rtol=0, atol=0)

    def test_write_shape_and_bounds_validation(self):
        source = np.ones((4, 4), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        tx = handle.begin_transaction()
        with self.assertRaises(ValueError):
            tx.write(Region((0, 0), (2, 2)), np.ones((2, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            tx.write(Region((3, 0), (5, 2)), np.ones((2, 2), dtype=np.float32))
        tx.rollback()


class TransactionAppendTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()

    def tearDown(self):
        self.runtime.close()

    def test_append_axis0_rebuilds_partial_boundary_page(self):
        original = np.arange(12, dtype=np.float32).reshape(3, 4)
        appended = np.arange(8, dtype=np.float32).reshape(2, 4) + 100
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (4, 3)), original
        )
        old_snapshot = handle.snapshot()

        tx = handle.begin_transaction()
        tx.append(axis=0, data=appended)
        expected = np.concatenate([original, appended], axis=0)
        np.testing.assert_array_equal(tx.read(), expected)
        result = tx.commit()

        np.testing.assert_array_equal(handle.read(), expected)
        np.testing.assert_array_equal(handle.read(snapshot=old_snapshot), original)
        self.assertEqual(handle.descriptor().shape, (5, 4))
        self.assertEqual(handle.descriptor(snapshot=old_snapshot).shape, (3, 4))
        # The old tail pages expand and the new row-page is allocated.
        self.assertEqual(result.changed_pages, 4)
        self.assertEqual(result.reused_pages, 0)
        old_snapshot.close()

    def test_append_axis1_rebuilds_partial_boundary_page(self):
        original = np.arange(12, dtype=np.float32).reshape(3, 4)
        appended = np.full((3, 2), 55, dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (2, 3)), original
        )
        tx = handle.begin_transaction()
        tx.append(axis=1, data=appended)
        expected = np.concatenate([original, appended], axis=1)
        np.testing.assert_array_equal(tx.read(), expected)
        result = tx.commit()
        np.testing.assert_array_equal(handle.read(), expected)
        self.assertEqual(handle.descriptor().shape, (3, 6))
        self.assertEqual(result.changed_pages, 2)
        self.assertEqual(result.reused_pages, 2)

    def test_append_aligned_to_page_boundary_reuses_old_pages(self):
        original = np.arange(16, dtype=np.float32).reshape(4, 4)
        appended = np.full((2, 4), 99, dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (2, 2)), original
        )
        tx = handle.begin_transaction()
        tx.append(axis=0, data=appended)
        result = tx.commit()
        expected = np.concatenate([original, appended], axis=0)
        np.testing.assert_array_equal(handle.read(), expected)
        self.assertEqual(result.changed_pages, 2)
        self.assertEqual(result.reused_pages, 4)


    def test_append_from_zero_length_axis(self):
        original = np.empty((0, 3), dtype=np.float32)
        appended = np.arange(6, dtype=np.float32).reshape(2, 3)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (2, 2)), original
        )
        old_snapshot = handle.snapshot()
        tx = handle.begin_transaction()
        tx.append(axis=0, data=appended)
        result = tx.commit()
        self.assertTrue(result.committed)
        np.testing.assert_array_equal(handle.read(), appended)
        self.assertEqual(handle.descriptor().shape, (2, 3))
        self.assertEqual(handle.read(snapshot=old_snapshot).shape, (0, 3))
        old_snapshot.close()

    def test_append_negative_axis_and_multiple_appends(self):
        original = np.ones((2, 2), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(original.shape, (2, 2)), original
        )
        tx = handle.begin_transaction()
        tx.append(axis=-1, data=np.full((2, 1), 2, dtype=np.float32))
        tx.append(axis=0, data=np.full((1, 3), 3, dtype=np.float32))
        expected = np.concatenate(
            [
                np.concatenate([original, np.full((2, 1), 2, dtype=np.float32)], axis=1),
                np.full((1, 3), 3, dtype=np.float32),
            ],
            axis=0,
        )
        np.testing.assert_array_equal(tx.read(), expected)
        tx.commit()
        np.testing.assert_array_equal(handle.read(), expected)


class TransactionLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()

    def tearDown(self):
        self.runtime.close()

    def test_rollback_does_not_publish_or_allocate(self):
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        before = self.runtime.stats()
        segments_before = self.runtime.manifest_store.segment_count()
        root_before = self.runtime.object_store.get(handle.object_id).published_manifest_id

        tx = handle.begin_transaction()
        tx.overwrite(np.full_like(source, -1))
        tx.rollback()

        after = self.runtime.stats()
        root_after = self.runtime.object_store.get(handle.object_id).published_manifest_id
        self.assertEqual(root_after, root_before)
        self.assertEqual(after.host_bytes, before.host_bytes)
        self.assertEqual(after.page_version_count, before.page_version_count)
        self.assertEqual(after.manifest_count, before.manifest_count)
        self.assertEqual(after.replica_count, before.replica_count)
        self.assertEqual(
            self.runtime.manifest_store.segment_count(), segments_before
        )
        np.testing.assert_array_equal(handle.read(), source)

    def test_noop_commit_does_not_create_generation(self):
        source = np.ones((3, 3), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        before = self.runtime.stats()
        tx = handle.begin_transaction()
        result = tx.commit()
        after = self.runtime.stats()
        self.assertFalse(result.committed)
        self.assertEqual(result.generation, 0)
        self.assertEqual(before.manifest_count, after.manifest_count)

    def test_context_manager_rolls_back_uncommitted_transaction(self):
        source = np.ones((3, 3), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        with handle.begin_transaction() as tx:
            tx.write(Region((0, 0), (1, 1)), np.array([[9]], dtype=np.float32))
        np.testing.assert_array_equal(handle.read(), source)

    def test_conflicting_transactions_second_commit_aborts_cleanly(self):
        source = np.zeros((4, 4), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        tx1 = handle.begin_transaction()
        tx2 = handle.begin_transaction()
        tx1.write(Region((0, 0), (1, 1)), np.array([[1]], dtype=np.float32))
        tx2.write(Region((3, 3), (4, 4)), np.array([[2]], dtype=np.float32))
        tx1.commit()
        after_first = self.runtime.stats()
        segments_after_first = self.runtime.manifest_store.segment_count()

        with self.assertRaises(TransactionConflict):
            tx2.commit()

        after_second = self.runtime.stats()
        self.assertEqual(after_second.host_bytes, after_first.host_bytes)
        self.assertEqual(after_second.page_version_count, after_first.page_version_count)
        self.assertEqual(after_second.replica_count, after_first.replica_count)
        self.assertEqual(
            self.runtime.manifest_store.segment_count(), segments_after_first
        )
        expected = np.zeros((4, 4), dtype=np.float32)
        expected[0, 0] = 1
        np.testing.assert_array_equal(handle.read(), expected)

    def test_failed_commit_cleans_private_pages_and_keeps_root(self):
        source = np.zeros((4, 4), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        before = self.runtime.stats()
        segments_before = self.runtime.manifest_store.segment_count()
        root_before = self.runtime.object_store.get(handle.object_id).published_manifest_id
        original_create = self.runtime.host_store.create_host_replica
        calls = {"count": 0}

        def fail_second(page_version, payload):
            calls["count"] += 1
            if calls["count"] == 2:
                raise RuntimeError("injected replica allocation failure")
            return original_create(page_version, payload)

        self.runtime.host_store.create_host_replica = fail_second
        tx = handle.begin_transaction()
        tx.overwrite(np.ones_like(source))
        with self.assertRaisesRegex(RuntimeError, "injected replica allocation failure"):
            tx.commit()
        self.runtime.host_store.create_host_replica = original_create

        after = self.runtime.stats()
        root_after = self.runtime.object_store.get(handle.object_id).published_manifest_id
        self.assertEqual(root_after, root_before)
        self.assertEqual(after.host_bytes, before.host_bytes)
        self.assertEqual(after.page_version_count, before.page_version_count)
        self.assertEqual(after.manifest_count, before.manifest_count)
        self.assertEqual(after.replica_count, before.replica_count)
        self.assertEqual(
            self.runtime.manifest_store.segment_count(), segments_before
        )
        np.testing.assert_array_equal(handle.read(), source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
