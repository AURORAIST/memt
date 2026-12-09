import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from memt_stack.matrix_memory import (
    BytearrayDeviceBackend,
    DevicePool,
    LayoutDescriptor,
    ManualDeviceEvent,
    MatrixDescriptor,
    Runtime,
)
from memt_stack.matrix_memory.errors import (
    DataCorruption,
    DeviceBufferLeased,
    DeviceOutOfMemory,
    PageResidencyBusy,
    PageVersionNotFound,
    DeviceEventError,
)


class ControlledEventBackend(BytearrayDeviceBackend):
    def __init__(self):
        self.events = []

    def record_event(self, stream=None):
        event = ManualDeviceEvent()
        event.stream = stream
        self.events.append(event)
        return event


class PageResidencyTests(unittest.TestCase):
    def descriptor(self, shape=(4, 4), page_shape=(2, 2), dtype="float32"):
        rank = len(shape)
        return MatrixDescriptor(
            dtype=dtype,
            shape=shape,
            page_shape=page_shape,
            layout=LayoutDescriptor("logical-c", tuple(range(rank)), 0),
        )

    def make_runtime(self, pool_bytes=256, *, backend=None, cache_bytes=None, owns=False):
        backend = backend or BytearrayDeviceBackend()
        pool = DevicePool(pool_bytes, backend=backend, alignment=1)
        runtime = Runtime(
            working_set_bytes=64,
            device_pool=pool,
            device_cache_bytes=cache_bytes,
            owns_device_pool=owns,
        )
        return runtime, pool, backend


    def test_rank3_non_float_boundary_page_residency(self):
        descriptor = self.descriptor(
            shape=(3, 4, 5), page_shape=(2, 3, 2), dtype="int16"
        )
        source = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
        runtime, pool, _ = self.make_runtime(64)
        handle = runtime.create_matrix(descriptor, source)
        try:
            info = handle.prefetch_device_page((1, 1, 2))
            self.assertEqual(info.shape, (1, 1, 1))
            self.assertEqual(info.dtype, "int16")
            with handle.lease_device_page((1, 1, 2)) as lease:
                view = lease.view()
                self.assertEqual(view.dtype, np.dtype("int16"))
                np.testing.assert_array_equal(view, source[2:3, 3:4, 4:5])
            np.testing.assert_array_equal(
                handle.read_device_page((1, 1, 2)), source[2:3, 3:4, 4:5]
            )
        finally:
            runtime.close()
            pool.close()

    def test_prefetch_readback_and_replica_mapping(self):
        runtime, pool, _ = self.make_runtime(128)
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(self.descriptor(), source)
        try:
            info1 = handle.prefetch_device_page((0, 0))
            info2 = handle.prefetch_device_page((0, 0))
            self.assertEqual(info1.replica_id, info2.replica_id)
            self.assertEqual(info1.page_version_id, info2.page_version_id)
            self.assertEqual(info1.shape, (2, 2))
            np.testing.assert_array_equal(
                handle.read_device_page((0, 0)), source[:2, :2]
            )
            stats = runtime.stats().device_residency
            self.assertEqual(stats.upload_count, 1)
            self.assertEqual(stats.upload_bytes, 16)
            self.assertEqual(stats.readback_count, 1)
            self.assertEqual(stats.cache_hit_count, 2)
            self.assertEqual(stats.resident_pages, 1)
        finally:
            runtime.close()
            pool.close()

    def test_memory_handle_device_lease_exposes_read_only_page_view(self):
        runtime, pool, _ = self.make_runtime(128)
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(self.descriptor(), source)
        try:
            with handle.lease_device_page((1, 0), owner="kernel") as lease:
                view = lease.view()
                np.testing.assert_array_equal(view, source[2:4, 0:2])
                self.assertFalse(view.flags.writeable)
            self.assertEqual(runtime.lifecycle.active_lease_count, 0)
            self.assertEqual(runtime.device_residency.stats().active_page_leases, 0)
        finally:
            runtime.close()
            pool.close()

    def test_lru_evicts_oldest_unleased_replica_and_reloads_from_backing(self):
        runtime, pool, _ = self.make_runtime(32, cache_bytes=32)
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(self.descriptor(), source)
        try:
            first = handle.prefetch_device_page((0, 0))
            handle.prefetch_device_page((0, 1))
            # Touch page (0,0), so page (0,1) becomes the LRU victim.
            handle.read_device_page((0, 0))
            handle.prefetch_device_page((1, 0))
            self.assertIsNotNone(runtime.device_residency.get_replica(first.page_version_id))
            self.assertEqual(runtime.device_residency.stats().eviction_count, 1)
            # The evicted page can be loaded again from the authoritative PageStore.
            result = handle.read_device_page((0, 1))
            np.testing.assert_array_equal(result, source[:2, 2:4])
            self.assertEqual(runtime.device_residency.stats().upload_count, 4)
        finally:
            runtime.close()
            pool.close()

    def test_active_device_lease_prevents_lru_eviction_and_reports_oom(self):
        runtime, pool, _ = self.make_runtime(16, cache_bytes=16)
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(self.descriptor(), source)
        try:
            lease = handle.lease_device_page((0, 0))
            with self.assertRaises(DeviceOutOfMemory):
                handle.prefetch_device_page((0, 1))
            np.testing.assert_array_equal(lease.view(), source[:2, :2])
            lease.close()
            handle.prefetch_device_page((0, 1))
            self.assertEqual(runtime.device_residency.stats().resident_pages, 1)
        finally:
            runtime.close()
            pool.close()

    def test_explicit_evict_refuses_active_lease(self):
        runtime, pool, _ = self.make_runtime(64)
        handle = runtime.create_matrix(
            self.descriptor(), np.arange(16, dtype=np.float32).reshape(4, 4)
        )
        try:
            handle.prefetch_device_page((0, 0))
            lease = handle.lease_device_page((0, 0))
            with self.assertRaises(PageResidencyBusy):
                handle.evict_device_page((0, 0))
            lease.close()
            self.assertTrue(handle.evict_device_page((0, 0)))
            self.assertFalse(handle.evict_device_page((0, 0)))
        finally:
            runtime.close()
            pool.close()

    def test_snapshot_old_device_replica_survives_cow_until_snapshot_closes(self):
        runtime, pool, _ = self.make_runtime(128)
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(self.descriptor(), source)
        snapshot = handle.snapshot()
        try:
            old_info = handle.prefetch_device_page((0, 0), snapshot=snapshot)
            with handle.begin_transaction() as tx:
                tx.overwrite(source + 100)
                tx.commit()
            report = runtime.collect_garbage()
            self.assertEqual(report.page_versions_reclaimed, 0)
            old_page = runtime.page_version_store.get(old_info.page_version_id)
            np.testing.assert_array_equal(
                runtime.device_residency.readback(old_page), source[:2, :2]
            )
            snapshot.close()
            runtime.collect_garbage()
            self.assertIsNone(runtime.device_residency.get_replica(old_info.page_version_id))
            np.testing.assert_array_equal(handle.read(), source + 100)
        finally:
            if not snapshot.closed:
                snapshot.close()
            runtime.close()
            pool.close()

    def test_gc_defers_page_and_device_allocation_until_event_completion(self):
        backend = ControlledEventBackend()
        runtime, pool, _ = self.make_runtime(128, backend=backend)
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(self.descriptor(), source)
        snapshot = handle.snapshot()
        lease = None
        try:
            lease = handle.lease_device_page((0, 0), snapshot=snapshot)
            with lease.use_on("compute-stream"):
                np.testing.assert_array_equal(lease.view(), source[:2, :2])
            event = backend.events[-1]

            with handle.begin_transaction() as tx:
                tx.overwrite(source + 1)
                tx.commit()
            snapshot.close()
            report = runtime.collect_garbage()
            self.assertEqual(report.page_versions_deferred, 1)
            self.assertEqual(runtime.lifecycle.active_lease_count, 1)
            self.assertEqual(pool.stats().allocated_bytes, 16)

            lease.close()
            self.assertEqual(runtime.device_residency.stats().pending_page_leases, 1)
            self.assertEqual(runtime.lifecycle.active_lease_count, 1)
            event.set_complete()
            runtime.device_residency.reap()
            self.assertEqual(runtime.lifecycle.active_lease_count, 0)
            self.assertEqual(runtime.lifecycle.retiring_page_count, 0)
            self.assertEqual(pool.stats().allocated_bytes, 0)
            with self.assertRaises(PageVersionNotFound):
                runtime.page_version_store.get(lease.page_version_id)
            np.testing.assert_array_equal(handle.read(), source + 1)
        finally:
            if lease is not None and not lease.closed:
                lease.close(wait=True)
            if not snapshot.closed:
                snapshot.close()
            runtime.close(wait=True)
            pool.close()

    def test_readback_is_rejected_while_device_lease_is_active(self):
        runtime, pool, _ = self.make_runtime(64)
        handle = runtime.create_matrix(
            self.descriptor(), np.arange(16, dtype=np.float32).reshape(4, 4)
        )
        try:
            lease = handle.lease_device_page((0, 0))
            with self.assertRaises(DeviceBufferLeased):
                handle.read_device_page((0, 0))
            lease.close()
            self.assertEqual(handle.read_device_page((0, 0)).shape, (2, 2))
        finally:
            runtime.close()
            pool.close()

    def test_concurrent_prefetch_of_same_page_creates_one_replica(self):
        runtime, pool, _ = self.make_runtime(128)
        handle = runtime.create_matrix(
            self.descriptor(), np.arange(16, dtype=np.float32).reshape(4, 4)
        )
        try:
            with ThreadPoolExecutor(max_workers=8) as executor:
                infos = list(executor.map(lambda _: handle.prefetch_device_page((0, 0)), range(32)))
            self.assertEqual(len({item.replica_id for item in infos}), 1)
            self.assertEqual(pool.stats().active_allocations, 1)
            self.assertEqual(runtime.device_residency.stats().upload_count, 1)
        finally:
            runtime.close()
            pool.close()

    def test_runtime_close_refuses_open_device_lease_and_closes_owned_pool(self):
        pool = DevicePool(64, backend=BytearrayDeviceBackend(), alignment=1)
        runtime = Runtime(device_pool=pool, owns_device_pool=True)
        handle = runtime.create_matrix(
            self.descriptor(), np.arange(16, dtype=np.float32).reshape(4, 4)
        )
        lease = handle.lease_device_page((0, 0))
        with self.assertRaises(RuntimeError):
            runtime.close()
        lease.close()
        runtime.close()
        self.assertTrue(pool.stats().closed)


    def test_event_query_failure_keeps_logical_page_lease_until_retry(self):
        runtime, pool, _ = self.make_runtime(64)
        handle = runtime.create_matrix(
            self.descriptor(), np.arange(16, dtype=np.float32).reshape(4, 4)
        )
        lease = handle.lease_device_page((0, 0))

        class FaultEvent:
            def __init__(self):
                self.fail = True

            def query(self):
                if self.fail:
                    raise RuntimeError("injected event query failure")
                return True

            def synchronize(self, timeout=None):
                self.fail = False

        event = FaultEvent()
        lease.track_event(event)
        with self.assertRaises(DeviceEventError):
            lease.close()
        self.assertTrue(lease.closed)
        self.assertEqual(runtime.lifecycle.active_lease_count, 1)
        self.assertEqual(runtime.device_residency.stats().pending_page_leases, 1)
        runtime.device_residency.reap(wait=True)
        self.assertEqual(runtime.lifecycle.active_lease_count, 0)
        self.assertEqual(runtime.device_residency.stats().pending_page_leases, 0)
        runtime.close()
        pool.close()

    def test_runtime_close_waits_for_closed_page_device_lease_events(self):
        backend = ControlledEventBackend()
        pool = DevicePool(64, backend=backend, alignment=1)
        runtime = Runtime(device_pool=pool, owns_device_pool=True)
        handle = runtime.create_matrix(
            self.descriptor(), np.arange(16, dtype=np.float32).reshape(4, 4)
        )
        lease = handle.lease_device_page((0, 0))
        with lease.use_on("stream"):
            lease.view()
        event = backend.events[-1]
        lease.close()
        with self.assertRaises(RuntimeError):
            runtime.close()
        event.set_complete()
        runtime.close(wait=True)
        self.assertTrue(pool.stats().closed)


    def test_runtime_close_reaps_completed_pending_device_lease_without_manual_poll(self):
        backend = ControlledEventBackend()
        pool = DevicePool(64, backend=backend, alignment=1)
        runtime = Runtime(device_pool=pool, owns_device_pool=True)
        handle = runtime.create_matrix(
            self.descriptor(), np.arange(16, dtype=np.float32).reshape(4, 4)
        )
        lease = handle.lease_device_page((0, 0))
        with lease.use_on("stream"):
            lease.view()
        event = backend.events[-1]
        lease.close()
        self.assertEqual(runtime.lifecycle.active_lease_count, 1)
        event.set_complete()
        # Runtime.close polls the manager once before checking PageLease counts.
        runtime.close()
        self.assertTrue(pool.stats().closed)

    def test_device_replica_checksum_detects_mutated_published_page(self):
        runtime, pool, _ = self.make_runtime(64)
        handle = runtime.create_matrix(
            self.descriptor(), np.arange(16, dtype=np.float32).reshape(4, 4)
        )
        try:
            info = handle.prefetch_device_page((0, 0))
            record = runtime.device_residency._records[info.page_version_id]
            record.buffer.write(np.array([999], dtype=np.float32), relative_offset=0)
            with self.assertRaises(DataCorruption):
                handle.read_device_page((0, 0))
            self.assertIsNone(runtime.device_residency.get_replica(info.page_version_id))
            self.assertEqual(pool.stats().allocated_bytes, 0)
        finally:
            runtime.close()
            pool.close()


    def test_device_pool_can_be_attached_after_matrix_creation(self):
        runtime = Runtime(working_set_bytes=64)
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(self.descriptor(), source)
        pool = DevicePool(64, backend=BytearrayDeviceBackend(), alignment=1)
        try:
            manager = runtime.attach_device_pool(pool, owns_pool=False)
            self.assertIs(manager, runtime.device_residency)
            info = handle.prefetch_device_page((1, 1))
            self.assertEqual(info.shape, (2, 2))
            np.testing.assert_array_equal(
                handle.read_device_page((1, 1)), source[2:4, 2:4]
            )
            runtime.close()
            self.assertFalse(pool.stats().closed)
        finally:
            if not runtime._closed:
                runtime.close()
            pool.close()

    def test_failed_device_upload_releases_partial_allocation(self):
        class FailingWriteBackend(BytearrayDeviceBackend):
            def write(self, storage, offset, payload):
                raise OSError("injected H2D upload failure")

        backend = FailingWriteBackend()
        runtime, pool, _ = self.make_runtime(64, backend=backend)
        handle = runtime.create_matrix(
            self.descriptor(), np.arange(16, dtype=np.float32).reshape(4, 4)
        )
        try:
            with self.assertRaisesRegex(OSError, "injected H2D upload failure"):
                handle.prefetch_device_page((0, 0))
            self.assertEqual(pool.stats().allocated_bytes, 0)
            self.assertEqual(runtime.device_residency.stats().resident_pages, 0)
            self.assertEqual(runtime.lifecycle.active_lease_count, 0)
        finally:
            runtime.close()
            pool.close()

    def test_invalid_cache_budget_and_missing_device_pool(self):
        pool = DevicePool(64, backend=BytearrayDeviceBackend(), alignment=1)
        try:
            with self.assertRaises(ValueError):
                Runtime(device_pool=pool, device_cache_bytes=65)
            runtime = Runtime()
            handle = runtime.create_matrix(
                self.descriptor(), np.arange(16, dtype=np.float32).reshape(4, 4)
            )
            with self.assertRaisesRegex(RuntimeError, "no DevicePool"):
                handle.prefetch_device_page((0, 0))
            runtime.close()
        finally:
            pool.close()

    def test_gc_retirement_invalidates_device_replica_without_active_leases(self):
        runtime, pool, _ = self.make_runtime(128)
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        handle = runtime.create_matrix(self.descriptor(), source)
        old = handle.snapshot()
        try:
            info = handle.prefetch_device_page((0, 0), snapshot=old)
            old.close()
            with handle.begin_transaction() as tx:
                tx.overwrite(source + 5)
                tx.commit()
            report = runtime.collect_garbage()
            self.assertGreaterEqual(report.page_versions_reclaimed, 1)
            self.assertIsNone(runtime.device_residency.get_replica(info.page_version_id))
            self.assertEqual(pool.stats().allocated_bytes, 0)
        finally:
            if not old.closed:
                old.close()
            runtime.close()
            pool.close()


if __name__ == "__main__":
    unittest.main()
