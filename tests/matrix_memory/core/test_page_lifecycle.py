import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np

from memt_stack.matrix_memory import (
    LayoutDescriptor, MatrixDescriptor, PageVersion, Region, Runtime,
)
from memt_stack.matrix_memory.errors import PageVersionNotFound, SnapshotClosed, TransactionConflict


def descriptor(shape, page_shape, dtype="float32"):
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(len(shape))), 0),
    )


class PageLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime(working_set_bytes=16)

    def tearDown(self):
        if self.runtime.snapshot_manager.active_count == 0:
            if self.runtime.lifecycle.active_lease_count == 0:
                self.runtime.close()

    def _page_ids(self, handle, snapshot=None):
        snap = snapshot or handle.snapshot()
        owns = snapshot is None
        try:
            manifest = self.runtime.manifest_store.get_manifest(snap.manifest_id)
            segment = self.runtime.manifest_store.get_segment(
                manifest.segment_version_id
            )
            return [version_id for _, version_id in segment.page_map.entries]
        finally:
            if owns:
                snap.close()

    def test_snapshot_is_a_gc_root_until_closed(self):
        original = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(
            descriptor(original.shape, (2, 2)), original
        )
        old_snapshot = handle.snapshot()
        old_ids = self._page_ids(handle, old_snapshot)

        replacement = original + 100
        with handle.begin_transaction() as tx:
            tx.overwrite(replacement)
            tx.commit()

        report = self.runtime.collect_garbage()
        self.assertEqual(report.manifests_removed, 0)
        self.assertEqual(report.page_versions_reclaimed, 0)
        self.assertTrue(
            all(self.runtime.page_version_store.get(pid) for pid in old_ids)
        )
        np.testing.assert_array_equal(handle.read(snapshot=old_snapshot), original)

        old_snapshot.close()
        report = self.runtime.collect_garbage()
        self.assertEqual(report.manifests_removed, 1)
        self.assertEqual(report.segments_removed, 1)
        self.assertEqual(report.page_versions_reclaimed, 4)
        self.assertEqual(self.runtime.manifest_store.manifest_count(), 1)
        self.assertEqual(self.runtime.manifest_store.segment_count(), 1)
        self.assertEqual(self.runtime.page_version_store.count(), 4)
        np.testing.assert_array_equal(handle.read(), replacement)
        self.assertEqual(
            self.runtime.collect_garbage().page_versions_reclaimed, 0
        )
        with self.assertRaises(SnapshotClosed):
            handle.read(snapshot=old_snapshot)

    def test_cow_shared_pages_survive_gc_but_replaced_page_is_reclaimed(self):
        original = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(
            descriptor(original.shape, (2, 2)), original
        )
        old_snapshot = handle.snapshot()
        old_ids = self._page_ids(handle, old_snapshot)

        with handle.begin_transaction() as tx:
            tx.write(Region((0, 0), (1, 1)), np.array([[999]], np.float32))
            tx.commit()

        new_ids = self._page_ids(handle)
        self.assertEqual(len(set(old_ids) & set(new_ids)), 3)
        old_snapshot.close()
        report = self.runtime.collect_garbage()
        self.assertEqual(report.page_versions_reclaimed, 1)
        self.assertEqual(self.runtime.page_version_store.count(), 4)
        self.assertTrue(all(self.runtime.page_version_store.get(pid) for pid in new_ids))
        expected = original.copy()
        expected[0, 0] = 999
        np.testing.assert_array_equal(handle.read(), expected)

    def test_page_lease_defers_gc_until_last_lease_closes(self):
        original = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(
            descriptor(original.shape, (2, 2)), original
        )
        old_snapshot = handle.snapshot()
        lease = handle.lease_page((0, 0), snapshot=old_snapshot, owner="test-kernel")
        old_page_version_id = lease.page_version_id
        np.testing.assert_array_equal(lease.read(), original[:2, :2])

        with handle.begin_transaction() as tx:
            tx.overwrite(original + 10)
            tx.commit()
        old_snapshot.close()

        report = self.runtime.collect_garbage()
        self.assertEqual(report.page_versions_deferred, 1)
        self.assertEqual(self.runtime.lifecycle.state(old_page_version_id), "RETIRING")
        self.assertEqual(self.runtime.lifecycle.active_lease_count, 1)
        self.assertIsNotNone(self.runtime.page_version_store.get(old_page_version_id))
        np.testing.assert_array_equal(lease.read(), original[:2, :2])

        with self.assertRaises(RuntimeError):
            self.runtime.lifecycle.acquire(
                lease.page_version, owner="late-user",
                read_callback=self.runtime.page_store.read_page,
            )

        lease.close()
        lease.close()  # release is idempotent
        self.assertEqual(self.runtime.lifecycle.active_lease_count, 0)
        self.assertEqual(self.runtime.lifecycle.state(old_page_version_id), "UNREGISTERED")
        self.assertEqual(self.runtime.page_version_store.count(), 4)
        self.assertEqual(self.runtime.disk_store.used_bytes, original.nbytes)

    def test_page_lease_prevents_lru_eviction(self):
        original = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(
            descriptor(original.shape, (2, 2)), original
        )
        lease = handle.lease_page((0, 0), owner="held-page")
        np.testing.assert_array_equal(lease.read(), original[:2, :2])
        pinned_id = lease.page_version_id
        stats_before = self.runtime.stats()
        self.assertEqual(stats_before.host_bytes, 16)
        self.assertEqual(stats_before.active_page_lease_count, 1)

        # A different Page cannot evict the only resident Page while it is pinned.
        np.testing.assert_array_equal(
            handle.read(Region((0, 2), (2, 4))), original[:2, 2:4]
        )
        stats_after = self.runtime.stats()
        self.assertEqual(stats_after.host_bytes, 16)
        self.assertEqual(stats_after.eviction_count, stats_before.eviction_count)
        self.assertTrue(self.runtime.lifecycle.is_pinned(pinned_id))
        np.testing.assert_array_equal(lease.read(), original[:2, :2])
        lease.close()

        # Once unpinned, normal LRU replacement resumes.
        handle.read(Region((2, 0), (4, 2)))
        self.assertGreater(self.runtime.stats().eviction_count, stats_after.eviction_count)


    def test_lease_acquisition_waits_for_an_in_progress_eviction(self):
        handle = self.runtime.create_matrix(
            descriptor((2, 2), (2, 2)), np.ones((2, 2), np.float32)
        )
        page_version_id = self._page_ids(handle)[0]
        page_version = self.runtime.page_version_store.get(page_version_id)
        self.assertTrue(self.runtime.lifecycle.begin_eviction(page_version_id))

        started = Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            def acquire_after_eviction():
                started.set()
                return self.runtime.lifecycle.acquire(
                    page_version,
                    owner="racing-reader",
                    read_callback=self.runtime.page_store.read_page,
                )

            future = pool.submit(acquire_after_eviction)
            self.assertTrue(started.wait(timeout=1))
            self.assertFalse(future.done())
            self.runtime.lifecycle.end_eviction(page_version_id)
            lease = future.result(timeout=2)

        try:
            self.assertTrue(self.runtime.lifecycle.is_pinned(page_version_id))
            np.testing.assert_array_equal(lease.read(), np.ones((2, 2), np.float32))
        finally:
            lease.close()

    def test_runtime_cannot_close_with_active_page_lease(self):
        handle = self.runtime.create_matrix(
            descriptor((2, 2), (2, 2)), np.ones((2, 2), np.float32)
        )
        lease = handle.lease_page((0, 0))
        with self.assertRaisesRegex(RuntimeError, "active PageLease"):
            self.runtime.close()
        lease.close()
        self.runtime.close()

    def test_pending_page_version_is_not_collected_before_publication_or_abort(self):
        source = np.ones((2, 2), dtype=np.float32)
        handle = self.runtime.create_matrix(
            descriptor(source.shape, (2, 2)), source
        )
        from memt_stack.matrix_memory import PageKey
        from memt_stack.matrix_memory.storage.storage import content_checksum

        payload = np.full((2, 2), 7, dtype=np.float32)
        key = PageKey(handle.object_id, "unpublished-segment", (0, 0))
        pv = PageVersion(
            page_version_id="page-version-pending-test",
            page_key=key,
            content_generation=99,
            valid_region=Region((0, 0), (2, 2)),
            dtype="float32",
            content_checksum=content_checksum(payload),
        )
        self.runtime.lifecycle.register_page_version(pv.page_version_id, pending=True)
        self.runtime.page_version_store.put(pv)
        self.runtime.page_store.create_page(pv, payload)

        report = self.runtime.collect_garbage()
        self.assertEqual(report.pending_page_versions, 1)
        self.assertIsNotNone(self.runtime.page_version_store.get(pv.page_version_id))

        self.runtime.lifecycle.release_pending(pv.page_version_id)
        report = self.runtime.collect_garbage()
        self.assertEqual(report.page_versions_reclaimed, 1)
        self.assertEqual(self.runtime.lifecycle.state(pv.page_version_id), "UNREGISTERED")
        np.testing.assert_array_equal(handle.read(), source)

    def test_gc_preserves_all_current_root_pages_and_is_idempotent(self):
        source = np.arange(64, dtype=np.float32).reshape(8, 8)
        handle = self.runtime.create_matrix(
            descriptor(source.shape, (2, 2)), source
        )
        first = self.runtime.collect_garbage()
        second = self.runtime.collect_garbage()
        self.assertEqual(first.page_versions_reclaimed, 0)
        self.assertEqual(second.page_versions_reclaimed, 0)
        self.assertEqual(self.runtime.page_version_store.count(), 16)
        np.testing.assert_array_equal(handle.read(), source)


    def test_multiple_leases_defer_reclamation_until_the_last_release(self):
        original = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(
            descriptor(original.shape, (2, 2)), original
        )
        old_snapshot = handle.snapshot()
        first = handle.lease_page((0, 0), snapshot=old_snapshot, owner="reader-a")
        second = handle.lease_page((0, 0), snapshot=old_snapshot, owner="reader-b")
        page_version_id = first.page_version_id

        with handle.begin_transaction() as tx:
            tx.overwrite(original + 1)
            tx.commit()
        old_snapshot.close()

        report = self.runtime.collect_garbage()
        self.assertEqual(report.page_versions_deferred, 1)
        first.close()
        self.assertEqual(self.runtime.lifecycle.state(page_version_id), "RETIRING")
        self.assertIsNotNone(self.runtime.page_version_store.get(page_version_id))
        second.close()
        self.assertEqual(self.runtime.lifecycle.state(page_version_id), "UNREGISTERED")
        with self.assertRaises(PageVersionNotFound):
            self.runtime.page_version_store.get(page_version_id)

    def test_failed_initial_manifest_publication_cleans_all_pending_pages(self):
        original = np.arange(16, dtype=np.float32).reshape(4, 4)
        original_put = self.runtime.manifest_store.put_manifest

        def fail_manifest(_manifest):
            raise RuntimeError("injected manifest publication failure")

        self.runtime.manifest_store.put_manifest = fail_manifest
        with self.assertRaisesRegex(RuntimeError, "injected manifest publication failure"):
            self.runtime.create_matrix(descriptor(original.shape, (2, 2)), original)
        self.runtime.manifest_store.put_manifest = original_put

        stats = self.runtime.stats()
        self.assertEqual(stats.object_count, 0)
        self.assertEqual(stats.page_version_count, 0)
        self.assertEqual(stats.pending_page_version_count, 0)
        self.assertEqual(stats.disk_bytes, 0)
        self.assertEqual(self.runtime.manifest_store.segment_count(), 0)

    def test_concurrent_gc_and_commit_preserve_published_data(self):
        from concurrent.futures import ThreadPoolExecutor

        original = np.zeros((8, 8), dtype=np.float32)
        handle = self.runtime.create_matrix(
            descriptor(original.shape, (2, 2)), original
        )
        expected = original.copy()

        def collect_repeatedly():
            for _ in range(30):
                self.runtime.collect_garbage()

        with ThreadPoolExecutor(max_workers=2) as pool:
            gc_future = pool.submit(collect_repeatedly)
            for index in range(12):
                value = float(index + 1)
                patch = np.full((2, 2), value, dtype=np.float32)
                with handle.begin_transaction() as tx:
                    tx.write(Region((0, 0), (2, 2)), patch)
                    tx.commit()
                expected[:2, :2] = patch
            gc_future.result(timeout=10)

        np.testing.assert_array_equal(handle.read(), expected)
        final = self.runtime.collect_garbage()
        self.assertEqual(final.page_versions_deferred, 0)
        self.assertEqual(self.runtime.lifecycle.pending_page_count, 0)
        self.assertEqual(self.runtime.page_version_store.count(), 16)


    def test_reclamation_failure_is_retryable_without_leaking_a_lease(self):
        original = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(
            descriptor(original.shape, (2, 2)), original
        )
        old_snapshot = handle.snapshot()
        lease = handle.lease_page((0, 0), snapshot=old_snapshot)
        page_version_id = lease.page_version_id
        with handle.begin_transaction() as tx:
            tx.overwrite(original + 5)
            tx.commit()
        old_snapshot.close()
        self.runtime.collect_garbage()  # mark the leased PageVersion RETIRING

        original_discard = self.runtime.page_store.discard_page_version
        calls = {"count": 0}

        def fail_once(version_id):
            if version_id == page_version_id and calls["count"] == 0:
                calls["count"] += 1
                raise OSError("injected reclaim failure")
            return original_discard(version_id)

        self.runtime.page_store.discard_page_version = fail_once
        with self.assertRaisesRegex(OSError, "injected reclaim failure"):
            lease.close()
        self.assertTrue(lease.closed)
        self.assertEqual(self.runtime.lifecycle.active_lease_count, 0)
        self.assertEqual(self.runtime.lifecycle.state(page_version_id), "RETIRING")
        self.assertIsNotNone(self.runtime.page_version_store.get(page_version_id))

        self.runtime.page_store.discard_page_version = original_discard
        self.runtime.collect_garbage()
        self.assertEqual(self.runtime.lifecycle.state(page_version_id), "UNREGISTERED")
        with self.assertRaises(PageVersionNotFound):
            self.runtime.page_version_store.get(page_version_id)

    def test_transaction_conflict_releases_all_pending_page_roots(self):
        original = np.zeros((4, 4), dtype=np.float32)
        handle = self.runtime.create_matrix(
            descriptor(original.shape, (2, 2)), original
        )
        tx1 = handle.begin_transaction()
        tx2 = handle.begin_transaction()
        tx1.overwrite(np.ones_like(original))
        tx2.overwrite(np.full_like(original, 2))
        tx1.commit()
        with self.assertRaises(TransactionConflict):
            tx2.commit()

        stats = self.runtime.stats()
        self.assertEqual(stats.pending_page_version_count, 0)
        self.assertEqual(stats.active_page_lease_count, 0)
        self.runtime.collect_garbage()
        self.assertEqual(self.runtime.lifecycle.pending_page_count, 0)
        np.testing.assert_array_equal(handle.read(), np.ones_like(original))


    def test_concurrent_gc_and_final_lease_release_do_not_resurrect_versions(self):
        from concurrent.futures import ThreadPoolExecutor

        original = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = self.runtime.create_matrix(
            descriptor(original.shape, (2, 2)), original
        )
        snapshot = handle.snapshot()
        leases = [
            handle.lease_page((0, 0), snapshot=snapshot, owner=f"reader-{i}")
            for i in range(3)
        ]
        old_ids = self._page_ids(handle, snapshot)
        with handle.begin_transaction() as tx:
            tx.overwrite(original + 50)
            tx.commit()
        snapshot.close()
        self.runtime.collect_garbage()

        with ThreadPoolExecutor(max_workers=2) as pool:
            gc_future = pool.submit(
                lambda: [self.runtime.collect_garbage() for _ in range(40)]
            )
            release_future = pool.submit(
                lambda: [lease.close() for lease in leases]
            )
            gc_future.result(timeout=10)
            release_future.result(timeout=10)

        self.runtime.collect_garbage()
        self.assertEqual(self.runtime.lifecycle.active_lease_count, 0)
        self.assertEqual(self.runtime.lifecycle.retiring_page_count, 0)
        self.assertEqual(self.runtime.page_version_store.count(), 4)
        for page_version_id in old_ids:
            with self.assertRaises(PageVersionNotFound):
                self.runtime.page_version_store.get(page_version_id)
        np.testing.assert_array_equal(handle.read(), original + 50)

    def test_lease_page_validates_snapshot_and_coordinate(self):
        handle = self.runtime.create_matrix(
            descriptor((4, 4), (2, 2)), np.zeros((4, 4), np.float32)
        )
        snapshot = handle.snapshot()
        with self.assertRaises(IndexError):
            handle.lease_page((2, 0), snapshot=snapshot)
        with self.assertRaises(ValueError):
            handle.lease_page((0,), snapshot=snapshot)
        snapshot.close()
