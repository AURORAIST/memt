import unittest
import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Region, Runtime
from memt_stack.matrix_memory.errors import SnapshotClosed, SnapshotObjectMismatch
from memt_stack.matrix_memory.core.snapshot import Snapshot


def make_descriptor(shape, page_shape, dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


class HostStorageTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()

    def tearDown(self):
        if self.runtime.snapshot_manager.active_count == 0:
            self.runtime.close()

    def test_unregistered_snapshot_with_matching_ids_is_rejected(self):
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(make_descriptor((4, 4), (2, 2)), source)
        active = handle.snapshot()
        forged = Snapshot(
            self.runtime.runtime_id, handle.object_id,
            active.manifest_id, active.generation, lambda snapshot: None,
        )
        try:
            with self.assertRaises(SnapshotClosed):
                handle.descriptor(forged)
            with self.assertRaises(SnapshotClosed):
                handle.read(snapshot=forged)
        finally:
            forged.close()
            active.close()

    def test_create_and_read_full_rank2(self):
        source = np.arange(70, dtype=np.float32).reshape(10, 7)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (4, 3)), source
        )
        np.testing.assert_array_equal(handle.read(), source)
        stats = self.runtime.stats()
        self.assertEqual(stats.page_version_count, 9)
        self.assertEqual(stats.valid_replica_count, 9)
        self.assertEqual(stats.host_bytes, source.nbytes)

    def test_create_and_read_rank3(self):
        source = np.arange(8 * 64 * 128, dtype=np.float32).reshape(8, 64, 128)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (1, 64, 32)), source
        )
        np.testing.assert_array_equal(handle.read(), source)
        self.assertEqual(self.runtime.stats().page_version_count, 32)

    def test_cross_page_region_read(self):
        source = np.arange(10 * 7, dtype=np.int64).reshape(10, 7)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (4, 3), "int64"), source
        )
        region = Region((3, 2), (9, 6))
        np.testing.assert_array_equal(handle.read(region), source[3:9, 2:6])

    def test_read_does_not_alias_storage(self):
        source = np.arange(30, dtype=np.float32).reshape(5, 6)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        returned = handle.read()
        returned[:] = -999
        np.testing.assert_array_equal(handle.read(), source)

    def test_creation_copies_input(self):
        source = np.arange(20, dtype=np.float32).reshape(4, 5)
        expected = source.copy()
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 3)), source
        )
        source[:] = 0
        np.testing.assert_array_equal(handle.read(), expected)

    def test_empty_shape(self):
        source = np.empty((0, 7), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (4, 3)), source
        )
        result = handle.read()
        self.assertEqual(result.shape, (0, 7))
        self.assertEqual(self.runtime.stats().page_version_count, 0)


    def test_missing_host_replica_recovers_from_backing_store(self):
        source = np.arange(9, dtype=np.float32).reshape(3, 3)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        first_page_version_id = next(
            iter(self.runtime.manifest_store.get_segment(
                self.runtime.manifest_store.get_manifest(
                    self.runtime.object_store.get(handle.object_id).published_manifest_id
                ).segment_version_id
            ).page_map.entries)
        )[1]
        replica = self.runtime.host_store.catalog.find_valid_host_replica(
            first_page_version_id
        )
        self.runtime.host_store.invalidate_replica(replica.replica_id)
        np.testing.assert_array_equal(handle.read(), source)
        self.assertEqual(self.runtime.stats().cache_recovery_count, 1)
        self.assertIsNotNone(
            self.runtime.host_store.catalog.find_valid_host_replica(first_page_version_id)
        )

    def test_checksum_detects_corrupted_host_page(self):
        source = np.arange(9, dtype=np.float32).reshape(3, 3)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        first_entry = self.runtime.manifest_store.get_segment(
            self.runtime.manifest_store.get_manifest(
                self.runtime.object_store.get(handle.object_id).published_manifest_id
            ).segment_version_id
        ).page_map.entries[0]
        page_version_id = first_entry[1]
        replica = self.runtime.host_store.catalog.find_valid_host_replica(
            page_version_id
        )
        internal_array = self.runtime.host_store._arrays[replica.replica_id]
        internal_array.setflags(write=True)  # deliberate white-box fault injection
        internal_array[0, 0] = -12345
        internal_array.setflags(write=False)

        np.testing.assert_array_equal(
            handle.read(Region((0, 0), (1, 1))), source[0:1, 0:1]
        )
        self.assertEqual(self.runtime.stats().cache_recovery_count, 1)
        self.assertIsNotNone(
            self.runtime.host_store.catalog.find_valid_host_replica(page_version_id)
        )


    def test_partial_create_failure_cleans_up_host_allocations(self):
        original_create = self.runtime.host_store.create_host_replica
        calls = {"count": 0}

        def fail_on_second_page(page_version, data):
            calls["count"] += 1
            if calls["count"] == 2:
                raise RuntimeError("injected Host allocation failure")
            return original_create(page_version, data)

        self.runtime.host_store.create_host_replica = fail_on_second_page
        with self.assertRaisesRegex(RuntimeError, "injected Host allocation failure"):
            self.runtime.create_matrix(
                make_descriptor((4, 4), (2, 2)),
                np.arange(16, dtype=np.float32).reshape(4, 4),
            )

        stats = self.runtime.stats()
        self.assertEqual(stats.object_count, 0)
        self.assertEqual(stats.page_version_count, 0)
        self.assertEqual(stats.replica_count, 1)
        self.assertEqual(stats.valid_replica_count, 0)
        self.assertEqual(stats.host_bytes, 0)

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self.runtime.create_matrix(
                make_descriptor((3, 4), (2, 2)),
                np.zeros((4, 3), dtype=np.float32),
            )

    def test_dtype_conversion_is_explicit_and_consistent(self):
        source = np.arange(12, dtype=np.float64).reshape(3, 4)
        handle = self.runtime.create_matrix(
            make_descriptor((3, 4), (2, 2), "float32"), source
        )
        result = handle.read()
        self.assertEqual(result.dtype, np.dtype("float32"))
        np.testing.assert_array_equal(result, source.astype(np.float32))


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()

    def tearDown(self):
        if self.runtime.snapshot_manager.active_count == 0:
            self.runtime.close()

    def test_snapshot_pins_manifest_until_closed(self):
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        snapshot = handle.snapshot()
        self.assertEqual(
            self.runtime.snapshot_manager.refcount(snapshot.manifest_id), 1
        )
        snapshot.close()
        snapshot.close()  # idempotent
        self.assertEqual(
            self.runtime.snapshot_manager.refcount(snapshot.manifest_id), 0
        )
        self.assertEqual(self.runtime.stats().active_snapshot_count, 0)

    def test_read_with_explicit_snapshot(self):
        source = np.arange(25, dtype=np.float32).reshape(5, 5)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 3)), source
        )
        with handle.snapshot() as snapshot:
            np.testing.assert_array_equal(handle.read(snapshot=snapshot), source)
            np.testing.assert_array_equal(
                handle.read(Region((1, 2), (5, 5)), snapshot),
                source[1:5, 2:5],
            )

    def test_closed_snapshot_rejected(self):
        source = np.ones((3, 3), dtype=np.float32)
        handle = self.runtime.create_matrix(
            make_descriptor(source.shape, (2, 2)), source
        )
        snapshot = handle.snapshot()
        snapshot.close()
        with self.assertRaises(SnapshotClosed):
            handle.read(snapshot=snapshot)

    def test_snapshot_from_another_object_rejected(self):
        a = self.runtime.create_matrix(
            make_descriptor((2, 2), (1, 1)), np.ones((2, 2), dtype=np.float32)
        )
        b = self.runtime.create_matrix(
            make_descriptor((2, 2), (1, 1)), np.zeros((2, 2), dtype=np.float32)
        )
        snapshot = a.snapshot()
        try:
            with self.assertRaises(SnapshotObjectMismatch):
                b.read(snapshot=snapshot)
        finally:
            snapshot.close()

    def test_snapshot_from_another_runtime_rejected(self):
        source = np.ones((2, 2), dtype=np.float32)
        handle_a = self.runtime.create_matrix(
            make_descriptor((2, 2), (1, 1)), source
        )
        other_runtime = Runtime()
        handle_b = other_runtime.create_matrix(
            make_descriptor((2, 2), (1, 1)), source
        )
        snapshot = handle_a.snapshot()
        try:
            with self.assertRaises(SnapshotObjectMismatch):
                handle_b.read(snapshot=snapshot)
        finally:
            snapshot.close()
            other_runtime.close()

    def test_runtime_refuses_close_with_active_snapshot(self):
        handle = self.runtime.create_matrix(
            make_descriptor((2, 2), (1, 1)), np.ones((2, 2), dtype=np.float32)
        )
        snapshot = handle.snapshot()
        with self.assertRaises(RuntimeError):
            self.runtime.close()
        snapshot.close()


class SnapshotVersionBindingTests(unittest.TestCase):
    def test_old_snapshot_reads_its_manifest_after_root_switch(self):
        """Exercise snapshot binding using the internal root CAS primitive.

        Public Update/Commit APIs are intentionally deferred to Step 3.
        """
        from uuid import uuid4
        from memt_stack.matrix_memory.core.metadata import Manifest, PageMap, PageVersion, SegmentVersion
        from memt_stack.matrix_memory.storage.storage import content_checksum

        runtime = Runtime()
        source = np.arange(4, dtype=np.float32).reshape(2, 2)
        handle = runtime.create_matrix(
            make_descriptor((2, 2), (2, 2)), source
        )
        old_snapshot = handle.snapshot()
        old_manifest_id = old_snapshot.manifest_id

        old_manifest = runtime.manifest_store.get_manifest(old_manifest_id)
        old_segment = runtime.manifest_store.get_segment(old_manifest.segment_version_id)
        key = old_segment.page_map.entries[0][0]

        replacement = np.full((2, 2), 77, dtype=np.float32)
        page_version = PageVersion(
            page_version_id=f"pv-{uuid4().hex}",
            page_key=key,
            content_generation=1,
            valid_region=Region((0, 0), (2, 2)),
            dtype="float32",
            content_checksum=content_checksum(replacement),
        )
        runtime.page_version_store.put(page_version)
        runtime.disk_store.create_disk_replica(page_version, replacement)

        new_segment = SegmentVersion(
            segment_version_id=f"sv-{uuid4().hex}",
            shape=(2, 2),
            layout_epoch=0,
            page_map=PageMap(((key, page_version.page_version_id),)),
            segment_id=key.segment_id,
            descriptor=handle.descriptor(),
        )
        runtime.manifest_store.put_segment(new_segment)
        new_manifest = Manifest(
            manifest_id=f"m-{uuid4().hex}",
            object_id=handle.object_id,
            generation=1,
            parent_manifest_id=old_manifest_id,
            segment_version_id=new_segment.segment_version_id,
        )
        runtime.manifest_store.put_manifest(new_manifest)

        self.assertTrue(
            runtime.object_store.compare_and_swap_root(
                handle.object_id, old_manifest_id, new_manifest.manifest_id
            )
        )

        new_snapshot = handle.snapshot()
        try:
            np.testing.assert_array_equal(handle.read(snapshot=old_snapshot), source)
            np.testing.assert_array_equal(
                handle.read(snapshot=new_snapshot), replacement
            )
            self.assertEqual(old_snapshot.manifest_id, old_manifest_id)
            self.assertEqual(new_snapshot.manifest_id, new_manifest.manifest_id)
        finally:
            old_snapshot.close()
            new_snapshot.close()
            runtime.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
