import unittest
from unittest.mock import patch

import numpy as np

from memt_stack.matrix_memory import (
    AddOperation,
    AffineOperation,
    BytearrayDeviceBackend,
    DevicePool,
    LayoutDescriptor,
    ManualDeviceEvent,
    MatrixDescriptor,
    OverlappedStreamingExecutor,
    PinnedHostStagingPool,
    Runtime,
    StreamingPlanError,
)


class FailOnTile:
    workspace_bytes = 0

    def __init__(self, fail_at=3):
        self.calls = 0
        self.fail_at = fail_at

    def process_tile(self, inputs, output, workspace, tile, stream):
        self.calls += 1
        np.copyto(output, inputs[0])
        if self.calls == self.fail_at:
            raise RuntimeError("injected overlap failure")


class DeferredUploadBackend(BytearrayDeviceBackend):
    """CPU storage backend exposing a manually completed upload Event."""

    device = "cuda-test"

    def __init__(self):
        self.upload_events = []

    def copy_from_host_async(self, storage, offset, host_buffer, length, stream=None):
        storage[offset : offset + length] = bytes(host_buffer[:length])
        event = ManualDeviceEvent(complete=False)
        self.upload_events.append(event)
        return event


class ReadbackSyncFailureBackend(BytearrayDeviceBackend):
    class Event(ManualDeviceEvent):
        def __init__(self):
            super().__init__(complete=False)
            self.attempts = 0

        def synchronize(self):
            self.attempts += 1
            if self.attempts == 1:
                raise OSError("transient D2H wait failure")
            self.set_complete()

    def copy_to_host_async(self, storage, offset, host_buffer, length, stream=None):
        super().copy_to_host_async(storage, offset, host_buffer, length, stream)
        return self.Event()


class Step10OverlapTests(unittest.TestCase):
    def make_descriptor(self, shape=(8, 8), page_shape=(2, 2), dtype="float32"):
        return MatrixDescriptor(
            dtype=dtype,
            shape=shape,
            page_shape=page_shape,
            layout=LayoutDescriptor("overlap-test", tuple(range(len(shape))), 0),
        )

    def make_runtime(self, pool_bytes=64, cache_bytes=32, alignment=1):
        pool = DevicePool(pool_bytes, backend=BytearrayDeviceBackend(), alignment=alignment)
        runtime = Runtime(
            working_set_bytes=128,
            device_pool=pool,
            device_cache_bytes=cache_bytes,
            owns_device_pool=False,
        )
        return runtime, pool

    def test_two_slot_pipeline_transforms_matrix_larger_than_pool(self):
        runtime, pool = self.make_runtime()
        data = np.arange(64, dtype=np.float32).reshape(8, 8)
        source = runtime.create_matrix(self.make_descriptor(), data)
        try:
            with OverlappedStreamingExecutor(runtime) as executor:
                result = executor.transform(source, AffineOperation(scale=2.5, bias=-3.0))
            np.testing.assert_array_equal(result.handle.read(), data * 2.5 - 3.0)
            self.assertEqual(result.report.tiles_processed, 16)
            self.assertEqual(result.report.pipeline_depth, 2)
            self.assertFalse(result.report.overlap_enabled)  # CPU backend is not CUDA.
            self.assertEqual(result.report.d2h_bytes, data.nbytes)
            self.assertEqual(result.report.pinned_staging_capacity_bytes, 0)
            self.assertGreater(result.report.host_staging_capacity_bytes, 0)
            self.assertLessEqual(result.report.peak_pool_allocated_bytes, pool.capacity_bytes)
            self.assertEqual(
                pool.stats().allocated_bytes, runtime.device_residency.stats().resident_bytes
            )
        finally:
            runtime.close()
            pool.close()

    def test_two_slot_plan_rejects_single_slot_pool_budget(self):
        runtime, pool = self.make_runtime(pool_bytes=63, cache_bytes=32)
        data = np.ones((8, 8), dtype=np.float32)
        source = runtime.create_matrix(self.make_descriptor(), data)
        before = runtime.object_store.count()
        try:
            with self.assertRaises(StreamingPlanError):
                OverlappedStreamingExecutor(runtime).transform(source, AffineOperation())
            self.assertEqual(runtime.object_store.count(), before)
        finally:
            runtime.close()
            pool.close()

    def test_next_upload_is_queued_before_waiting_readback(self):
        runtime, pool = self.make_runtime()
        source = runtime.create_matrix(self.make_descriptor(), np.ones((8, 8), np.float32))
        events = []
        original_upload = source.lease_device_page_async
        try:
            with OverlappedStreamingExecutor(runtime) as executor:
                original_readback = executor._queue_readback

                def upload(coordinate, *args, **kwargs):
                    events.append(("upload", coordinate))
                    return original_upload(coordinate, *args, **kwargs)

                def readback(pending, staging):
                    events.append(("readback", pending.tile.coordinate))
                    return original_readback(pending, staging)

                with (
                    patch.object(source, "lease_device_page_async", side_effect=upload),
                    patch.object(executor, "_queue_readback", side_effect=readback),
                ):
                    executor.transform(source, AffineOperation())
                self.assertEqual(
                    events[:6],
                    [
                        ("upload", (0, 0)),
                        ("upload", (0, 1)),
                        ("readback", (0, 0)),
                        ("upload", (0, 2)),
                        ("readback", (0, 1)),
                        ("upload", (0, 3)),
                    ],
                )
                self.assertEqual(events[-1], ("readback", (3, 3)))
        finally:
            runtime.close()
            pool.close()

    def test_two_input_addition_uses_bounded_pipeline(self):
        runtime, pool = self.make_runtime(pool_bytes=128, cache_bytes=64)
        a = np.arange(64, dtype=np.float32).reshape(8, 8)
        b = np.full((8, 8), 7, dtype=np.float32)
        ha = runtime.create_matrix(self.make_descriptor(), a)
        hb = runtime.create_matrix(self.make_descriptor(), b)
        try:
            result = OverlappedStreamingExecutor(runtime).transform((ha, hb), AddOperation())
            np.testing.assert_array_equal(result.handle.read(), a + b)
            self.assertLessEqual(result.report.peak_pool_allocated_bytes, pool.capacity_bytes)
        finally:
            runtime.close()
            pool.close()

    def test_failure_rolls_back_without_leaking_device_leases_or_staging(self):
        runtime, pool = self.make_runtime(pool_bytes=64, cache_bytes=32)
        data = np.arange(64, dtype=np.float32).reshape(8, 8)
        source = runtime.create_matrix(self.make_descriptor(), data)
        destination = runtime.create_matrix(self.make_descriptor(), np.zeros_like(data))
        with destination.snapshot() as before_snapshot:
            before_manifest = before_snapshot.manifest_id
        executor = OverlappedStreamingExecutor(runtime)
        try:
            with self.assertRaises(Exception):
                executor.transform(source, FailOnTile(fail_at=3), destination=destination)
            with destination.snapshot() as snap:
                self.assertEqual(snap.manifest_id, before_manifest)
            runtime.device_residency.reap(wait=True)
            self.assertEqual(runtime.device_residency.stats().active_page_leases, 0)
            self.assertEqual(pool.stats().active_leases, 0)
            self.assertEqual(pool.stats().deferred_release_allocations, 0)
        finally:
            executor.close()
            runtime.close()
            pool.close()

    def test_same_source_destination_keeps_old_snapshot_stable(self):
        runtime, pool = self.make_runtime(pool_bytes=64, cache_bytes=32)
        data = np.arange(64, dtype=np.float32).reshape(8, 8)
        handle = runtime.create_matrix(self.make_descriptor(), data)
        old = handle.snapshot()
        try:
            result = OverlappedStreamingExecutor(runtime).transform(
                handle, AffineOperation(scale=-1.0, bias=5.0), destination=handle
            )
            np.testing.assert_array_equal(handle.read(), data * -1.0 + 5.0)
            np.testing.assert_array_equal(handle.read(snapshot=old), data)
            self.assertTrue(result.report.committed)
        finally:
            old.close()
            runtime.collect_garbage()
            runtime.close()
            pool.close()

    def test_page_residency_retains_h2d_staging_until_upload_event(self):
        backend = DeferredUploadBackend()
        pool = DevicePool(64, backend=backend, alignment=1)
        runtime = Runtime(
            working_set_bytes=64,
            device_pool=pool,
            device_cache_bytes=16,
            owns_device_pool=False,
        )
        staging = PinnedHostStagingPool(16, slots=2, pin_memory=False)
        data = np.arange(4, dtype=np.float32).reshape(2, 2)
        handle = runtime.create_matrix(self.make_descriptor(shape=(2, 2), page_shape=(2, 2)), data)
        try:
            lease = handle.lease_device_page_async((0, 0), staging_pool=staging, copy_stream=None)
            self.assertEqual(staging.stats()["active_slots"], 1)
            self.assertEqual(lease.pending_event_count, 1)
            self.assertIsNone(runtime.device_residency.get_replica(lease.page_version_id))
            lease.wait_ready_on(None)
            self.assertEqual(backend.upload_events[0].waited_on_streams, [None])

            backend.upload_events[0].set_complete()
            runtime.device_residency.reap()
            self.assertEqual(staging.stats()["active_slots"], 0)
            replica = runtime.device_residency.get_replica(lease.page_version_id)
            self.assertIsNotNone(replica)
            self.assertEqual(replica.state, "VALID")

            lease.close(wait=True)
            runtime.device_residency.reap(wait=True)
            self.assertEqual(runtime.device_residency.stats().active_page_leases, 0)
        finally:
            runtime.close(wait=True)
            pool.close(wait=True)
            staging.close()

    def test_upload_event_recording_and_device_wait_failure_retain_staging(self):
        backend = DeferredUploadBackend()
        pool = DevicePool(64, backend=backend, alignment=1)
        runtime = Runtime(64, device_pool=pool, device_cache_bytes=16, owns_device_pool=True)
        staging = PinnedHostStagingPool(16, slots=2, pin_memory=False)
        handle = runtime.create_matrix(
            self.make_descriptor(shape=(2, 2), page_shape=(2, 2)), np.ones((2, 2), np.float32)
        )
        try:
            with (
                patch.object(backend, "copy_from_host_async", side_effect=OSError("record failed")),
                patch.object(backend, "synchronize_device", side_effect=OSError("wait failed")),
            ):
                with self.assertRaisesRegex(OSError, "wait failed"):
                    handle.lease_device_page_async((0, 0), staging_pool=staging, copy_stream=None)
            self.assertEqual(staging.stats()["active_slots"], 1)
            lease_id, record = next(iter(pool._leases.items()))
            staging_lease = record.keepalive[0]
            # The fake backend is synchronous again. Reap and release the
            # deliberately quarantined slot so the test can close the pool.
            backend.synchronize_device()
            pool._request_lease_close(lease_id)
            pool.reap(wait=True)
            staging_lease.close()
        finally:
            runtime.close(wait=True)
            staging.close()

    def test_failed_readback_wait_quarantines_slot_until_retry(self):
        backend = ReadbackSyncFailureBackend()
        pool = DevicePool(64, backend=backend, alignment=1)
        runtime = Runtime(64, device_pool=pool, device_cache_bytes=32, owns_device_pool=True)
        data = np.arange(64, dtype=np.float32).reshape(8, 8)
        source = runtime.create_matrix(self.make_descriptor(), data)
        original_close = PinnedHostStagingPool.close
        closing_slots = []

        def record_close(staging):
            closing_slots.append(staging.stats()["active_slots"])
            original_close(staging)

        try:
            with OverlappedStreamingExecutor(runtime) as executor:
                with patch.object(PinnedHostStagingPool, "close", record_close):
                    with self.assertRaisesRegex(OSError, "transient D2H wait failure"):
                        executor.transform(source, AffineOperation(2, 0), destination=source)
            self.assertEqual(closing_slots, [0, 0])
            self.assertEqual(pool.stats().active_leases, 0)
            np.testing.assert_array_equal(source.read(), data)
        finally:
            runtime.close(wait=True)

    def test_device_lease_retains_pinned_staging_until_event_completion(self):
        pool = DevicePool(64, backend=BytearrayDeviceBackend(), alignment=1)
        buffer = pool.allocate(16)
        lease = buffer.lease(owner="keepalive-test")
        event = ManualDeviceEvent(complete=False)
        staging_owner = object()
        lease.track_event(event)
        lease.retain_until_complete(staging_owner)
        lease.close(wait=False)
        buffer.close()

        record = pool._leases[lease.lease_id]
        self.assertIs(record.keepalive[0], staging_owner)
        self.assertTrue(pool.has_allocation(buffer.allocation_id, buffer.generation))

        event.set_complete()
        pool.reap()
        self.assertFalse(pool.has_lease(lease.lease_id))
        self.assertFalse(pool.has_allocation(buffer.allocation_id, buffer.generation))
        pool.close()

    def test_device_lease_async_copy_roundtrip_on_cpu_backend(self):
        pool = DevicePool(64, backend=BytearrayDeviceBackend(), alignment=1)
        staging = PinnedHostStagingPool(32, slots=2, pin_memory=False)
        buffer = pool.allocate(16)
        lease = buffer.lease(owner="async-copy-test")
        source = np.arange(4, dtype=np.float32)
        h2d_slot = staging.acquire()
        d2h_slot = staging.acquire()
        try:
            nbytes = h2d_slot.write_array(source)
            h2d_event = lease.copy_from_host_async(h2d_slot.host_buffer, nbytes, stream=None)
            h2d_event.synchronize()
            h2d_slot.close()

            d2h_event = lease.copy_to_host_async(d2h_slot.host_buffer, nbytes, stream=None)
            d2h_event.synchronize()
            actual = d2h_slot.to_numpy("float32", (4,), nbytes)
            np.testing.assert_array_equal(actual, source)
            self.assertEqual(lease.pending_event_count, 2)
        finally:
            lease.close(wait=True)
            buffer.close()
            h2d_slot.close()
            d2h_slot.close()
            pool.close()
            staging.close()

    def test_staging_pool_is_fixed_capacity_and_reuses_slots(self):
        pool = PinnedHostStagingPool(64, slots=2, pin_memory=False)
        first = pool.acquire()
        second = pool.acquire()
        self.assertEqual(pool.stats()["active_bytes"], 128)
        with self.assertRaises(RuntimeError):
            pool.acquire()
        first.write_array(np.arange(8, dtype=np.float32))
        np.testing.assert_array_equal(
            first.to_numpy("float32", (8,), 32), np.arange(8, dtype=np.float32)
        )
        first.close()
        replacement = pool.acquire()
        self.assertEqual(replacement.slot_index, first.slot_index)
        second.close()
        replacement.close()
        self.assertEqual(pool.stats()["active_bytes"], 0)
        self.assertEqual(pool.stats()["peak_active_bytes"], 128)
        pool.close()


if __name__ == "__main__":
    unittest.main()
