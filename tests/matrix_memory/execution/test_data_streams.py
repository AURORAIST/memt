import unittest

import numpy as np

from memt_stack.matrix_memory import (
    AppendStreamWriter, LayoutDescriptor, MatrixDescriptor, Runtime,
    SparseStreamWriter, stream_gather,
)


def descriptor(shape=(6, 6), page_shape=(2, 3), dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


class StreamGatherTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime.open(device="cpu")
        self.data = np.arange(36, dtype=np.float32).reshape(6, 6)
        self.handle = self.runtime.create_matrix(
            descriptor(), self.data
        )

    def tearDown(self):
        try:
            self.runtime.close()
        except Exception:
            pass

    def test_gather_rows_matches_numpy(self):
        indices = np.array([5, 4, 3, 2, 1, 0])
        gathered = stream_gather(self.handle, indices)
        self.assertEqual(gathered.descriptor().shape, (6, 6))
        np.testing.assert_array_equal(gathered.read(), self.data[indices])

    def test_gather_supports_duplicates_and_columns(self):
        indices = np.array([0, 2, 2])
        gathered = stream_gather(self.handle, indices, axis=1)
        self.assertEqual(gathered.descriptor().shape, (6, 3))
        np.testing.assert_array_equal(gathered.read(), self.data[:, indices])

    def test_gather_publishes_one_generation(self):
        before = self.handle.snapshot()
        try:
            gathered = stream_gather(self.handle, np.array([1, 2]))
            snapshot = gathered.snapshot()
            try:
                manifest = self.runtime.manifest_store.get_manifest(
                    snapshot.manifest_id
                )
            finally:
                snapshot.close()
            self.assertEqual(manifest.generation, 1)
            np.testing.assert_array_equal(self.handle.read(snapshot=before), self.data)
        finally:
            before.close()

    def test_gather_rejects_out_of_range_index(self):
        before = self.runtime.object_store.count()
        with self.assertRaises(ValueError):
            stream_gather(self.handle, np.array([0, 6]))
        self.assertEqual(self.runtime.object_store.count(), before)

    def test_gather_failure_discards_output(self):
        before = self.runtime.object_store.count()

        def failing(*args, **kwargs):
            raise RuntimeError("injected gather failure")

        self.handle.read = failing
        try:
            with self.assertRaises(RuntimeError):
                stream_gather(self.handle, np.array([0, 1]))
        finally:
            del self.handle.read
        self.assertEqual(self.runtime.object_store.count(), before)
        self.assertEqual(self.runtime.stats().active_snapshot_count, 0)


class SparseStreamWriterTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime.open(device="cpu")
        self.data = np.zeros((6, 6), dtype=np.float32)
        self.handle = self.runtime.create_matrix(descriptor(), self.data)

    def tearDown(self):
        try:
            self.runtime.close()
        except Exception:
            pass

    def test_sparse_stream_matches_expected_scatter(self):
        expected = self.data.copy()
        writer = SparseStreamWriter(self.handle, buffer_entries=3)
        writer.extend(
            np.array([[0, 0], [1, 2]]), np.array([1.0, 2.0], dtype=np.float32)
        )
        writer.extend(
            np.array([[5, 5], [3, 1]]), np.array([3.0, 4.0], dtype=np.float32)
        )
        expected[0, 0] = 1.0
        expected[1, 2] = 2.0
        expected[5, 5] = 3.0
        expected[3, 1] = 4.0
        result = writer.commit()
        self.assertTrue(result.committed)
        np.testing.assert_array_equal(self.handle.read(), expected)

    def test_sparse_stream_rejects_duplicate_coordinate(self):
        writer = SparseStreamWriter(self.handle, buffer_entries=8)
        writer.extend(np.array([[0, 0]]), np.array([1.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            writer.extend(np.array([[0, 0]]), np.array([2.0], dtype=np.float32))
        writer.rollback()
        np.testing.assert_array_equal(self.handle.read(), self.data)

    def test_sparse_stream_rejects_out_of_bounds(self):
        pages_before = self.runtime.stats().page_version_count
        writer = SparseStreamWriter(self.handle, buffer_entries=8)
        with self.assertRaises(IndexError):
            writer.extend(np.array([[6, 0]]), np.array([1.0], dtype=np.float32))
        writer.rollback()
        np.testing.assert_array_equal(self.handle.read(), self.data)
        self.assertEqual(self.runtime.stats().page_version_count, pages_before)


class AppendStreamWriterTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime.open(device="cpu")
        self.data = np.arange(12, dtype=np.float32).reshape(3, 4)
        self.handle = self.runtime.create_matrix(
            descriptor((3, 4), (2, 2)), self.data
        )

    def tearDown(self):
        try:
            self.runtime.close()
        except Exception:
            pass

    def test_append_stream_matches_concatenate(self):
        before = self.handle.snapshot()
        chunks = [
            np.full((2, 4), 1.0, dtype=np.float32),
            np.full((1, 4), 2.0, dtype=np.float32),
            np.full((2, 4), 3.0, dtype=np.float32),
        ]
        writer = AppendStreamWriter(self.handle, 0, chunk_limit_bytes=64)
        for chunk in chunks:
            writer.extend(chunk)
        result = writer.commit()
        self.assertTrue(result.committed)
        self.assertEqual(self.handle.descriptor().shape, (8, 4))
        np.testing.assert_array_equal(
            self.handle.read(), np.concatenate([self.data] + chunks, axis=0)
        )
        np.testing.assert_array_equal(self.handle.read(snapshot=before), self.data)
        before.close()

    def test_append_stream_rejects_oversized_chunk(self):
        writer = AppendStreamWriter(self.handle, 0, chunk_limit_bytes=8)
        with self.assertRaises(ValueError):
            writer.extend(np.zeros((2, 4), dtype=np.float32))
        writer.rollback()
        np.testing.assert_array_equal(self.handle.read(), self.data)
        self.assertEqual(self.handle.descriptor().shape, (3, 4))

    def test_append_stream_rolls_back_on_shape_mismatch(self):
        writer = AppendStreamWriter(self.handle, 0, chunk_limit_bytes=1024)
        writer.extend(np.zeros((1, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            writer.extend(np.zeros((1, 3), dtype=np.float32))
        np.testing.assert_array_equal(self.handle.read(), self.data)
        self.assertEqual(self.handle.descriptor().shape, (3, 4))


if __name__ == "__main__":
    unittest.main()
