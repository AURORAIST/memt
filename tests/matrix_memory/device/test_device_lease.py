import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

from memt_stack.matrix_memory import (
    BytearrayDeviceBackend,
    DevicePool,
    ManualDeviceEvent,
    TorchCudaBackend,
    TorchCudaEvent,
)
from memt_stack.matrix_memory.errors import (
    DeviceBufferLeased,
    DeviceBufferReleased,
    DeviceEventError,
    DeviceLeaseClosed,
    DevicePoolBusy,
)


class ControlledEventBackend(BytearrayDeviceBackend):
    """CPU backend that returns manually-completable events per stream use."""

    def __init__(self):
        self.events = []
        self.synchronize_calls = 0

    def record_event(self, stream=None):
        event = ManualDeviceEvent()
        event.stream = stream
        self.events.append(event)
        return event

    def synchronize_device(self):
        self.synchronize_calls += 1
        for event in self.events:
            event.set_complete()


class DeviceLeaseTests(unittest.TestCase):
    def make_pool(self, capacity=1024):
        backend = ControlledEventBackend()
        return DevicePool(capacity, backend=backend, alignment=1), backend

    def test_buffer_release_is_deferred_until_all_stream_events_complete(self):
        pool, backend = self.make_pool(128)
        buffer = pool.allocate(64)
        lease = buffer.lease(owner="kernel")
        with lease.use_on("stream-a"):
            view = lease.view("float32", (4,))
            view[:] = 3
        event_a = backend.events[-1]

        lease.wait_on("stream-b")
        with lease.use_on("stream-b"):
            lease.view("float32", (4,))[:] += 1
        event_b = backend.events[-1]
        self.assertEqual(event_a.waited_on_streams, ["stream-b"])

        buffer.close()
        self.assertTrue(buffer.closed)
        # An existing lease remains valid after the owner requests release.
        lease.view("float32", (4,))[:] += 2
        with self.assertRaises(DeviceBufferReleased):
            buffer.read(1)
        with self.assertRaises(DeviceBufferReleased):
            buffer.lease()

        lease.close()
        stats = pool.stats()
        self.assertEqual(stats.active_allocations, 1)
        self.assertEqual(stats.deferred_release_allocations, 1)
        self.assertEqual(stats.deferred_release_bytes, 64)
        self.assertEqual(stats.active_leases, 1)
        self.assertEqual(stats.tracked_events, 2)

        event_a.set_complete()
        report = pool.reap()
        self.assertEqual(report.pending_leases, 1)
        self.assertEqual(report.pending_events, 1)
        self.assertEqual(pool.stats().allocated_bytes, 64)

        event_b.set_complete()
        report = pool.reap()
        self.assertEqual(report.completed_leases, 1)
        self.assertEqual(report.released_allocations, 1)
        self.assertEqual(report.released_bytes, 64)
        self.assertEqual(pool.stats().allocated_bytes, 0)
        with self.assertRaises(DeviceLeaseClosed):
            lease.view("float32", (4,))
        pool.close()

    def test_multiple_leases_all_protect_the_same_allocation(self):
        pool, backend = self.make_pool(128)
        buffer = pool.allocate(32)
        first = buffer.lease(owner="reader-a")
        second = buffer.lease(owner="reader-b")
        first_event = first.track_event(ManualDeviceEvent())

        buffer.close()
        first.close()
        second.close()
        self.assertEqual(pool.stats().active_leases, 1)
        self.assertEqual(pool.stats().allocated_bytes, 32)

        first_event.set_complete()
        report = pool.reap()
        self.assertEqual(report.released_allocations, 1)
        self.assertEqual(pool.stats().allocated_bytes, 0)
        pool.close()

    def test_synchronous_buffer_access_is_rejected_while_leased(self):
        pool, _ = self.make_pool(64)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        with self.assertRaises(DeviceBufferLeased):
            buffer.write(b"abcd")
        with self.assertRaises(DeviceBufferLeased):
            buffer.read(4)
        with self.assertRaises(DeviceBufferLeased):
            buffer.view("uint8", (4,))
        lease.close()
        buffer.write(b"abcd")
        self.assertEqual(buffer.read(4), b"abcd")
        buffer.close()
        pool.close()

    def test_close_waits_for_event_completion(self):
        pool, backend = self.make_pool(64)
        buffer = pool.allocate(32)
        lease = buffer.lease()
        event = lease.track_event(ManualDeviceEvent())
        buffer.close()
        lease.close()

        started = Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            def close_pool():
                started.set()
                pool.close(wait=True)
                return True

            future = executor.submit(close_pool)
            self.assertTrue(started.wait(timeout=1))
            time.sleep(0.05)
            self.assertFalse(future.done())
            event.set_complete()
            self.assertTrue(future.result(timeout=2))
        self.assertTrue(pool.stats().closed)

    def test_pool_close_refuses_unclosed_buffer_or_lease(self):
        pool, _ = self.make_pool(64)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        with self.assertRaises(DevicePoolBusy):
            pool.close()
        lease.close()
        with self.assertRaises(DevicePoolBusy):
            pool.close()
        buffer.close()
        pool.close()

    def test_use_on_records_event_even_when_body_raises(self):
        pool, backend = self.make_pool(64)
        buffer = pool.allocate(16)
        with self.assertRaisesRegex(RuntimeError, "kernel launch failed"):
            with buffer.lease() as lease:
                with lease.use_on("stream-x"):
                    lease.view("uint8", (8,))
                    raise RuntimeError("kernel launch failed")
        self.assertEqual(len(backend.events), 1)
        event = backend.events[0]
        buffer.close()
        self.assertEqual(pool.stats().allocated_bytes, 16)
        event.set_complete()
        pool.reap()
        self.assertEqual(pool.stats().allocated_bytes, 0)
        pool.close()

    def test_event_record_failure_uses_conservative_device_sync_before_release(self):
        class BrokenRecordBackend(ControlledEventBackend):
            def record_event(self, stream=None):
                raise RuntimeError("event record failure")

        backend = BrokenRecordBackend()
        pool = DevicePool(64, backend=backend, alignment=1)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        with self.assertRaisesRegex(RuntimeError, "event record failure"):
            lease.record_stream("stream")
        buffer.close()
        lease.close()
        self.assertEqual(backend.synchronize_calls, 1)
        self.assertEqual(pool.stats().allocated_bytes, 0)
        pool.close()

    def test_event_query_failure_never_frees_the_allocation(self):
        class FaultEvent:
            def __init__(self):
                self.fail = True

            def query(self):
                if self.fail:
                    raise RuntimeError("query failure")
                return True

            def synchronize(self, timeout=None):
                self.fail = False

        pool, _ = self.make_pool(64)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        event = FaultEvent()
        lease.track_event(event)
        buffer.close()
        with self.assertRaises(DeviceEventError):
            lease.close()
        self.assertTrue(lease.closed)
        self.assertEqual(pool.stats().allocated_bytes, 16)
        # The event is repaired by the test double; a later reap is safe.
        event.fail = False
        report = pool.reap()
        self.assertEqual(report.released_allocations, 1)
        self.assertEqual(pool.stats().allocated_bytes, 0)
        pool.close()

    def test_completed_event_backend_releases_without_explicit_wait(self):
        pool = DevicePool(64, backend=BytearrayDeviceBackend(), alignment=1)
        buffer = pool.allocate(16)
        with buffer.lease() as lease:
            lease.record_stream("synchronous-test-stream")
        buffer.close()
        self.assertEqual(pool.stats().allocated_bytes, 0)
        pool.close()

    def test_close_is_idempotent_and_multiple_event_completions_are_counted(self):
        pool, backend = self.make_pool(64)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        lease.record_stream("a")
        lease.record_stream("b")
        events = list(backend.events)
        buffer.close()
        lease.close()
        lease.close()
        events[0].set_complete()
        report = pool.reap()
        self.assertEqual(report.pending_events, 1)
        events[1].set_complete()
        report = pool.reap()
        self.assertEqual(report.completed_leases, 1)
        self.assertEqual(pool.stats().total_frees, 1)
        pool.close()

    def test_concurrent_lease_close_and_reap_release_once(self):
        pool, backend = self.make_pool(64)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        event = ManualDeviceEvent()
        lease.track_event(event)
        buffer.close()
        lease.close()
        event.set_complete()
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(lambda _: pool.reap(), range(64)))
        stats = pool.stats()
        self.assertEqual(stats.allocated_bytes, 0)
        self.assertEqual(stats.total_frees, 1)
        self.assertEqual(stats.active_leases, 0)
        pool.close()


    def test_failed_fallback_synchronization_keeps_lease_and_allocation_alive(self):
        class UnrecoverableRecordBackend(ControlledEventBackend):
            def record_event(self, stream=None):
                raise RuntimeError("record failed")

            def synchronize_device(self):
                if self.synchronize_calls == 0:
                    self.synchronize_calls += 1
                    raise RuntimeError("device sync failed")
                self.synchronize_calls += 1
                return None

        backend = UnrecoverableRecordBackend()
        pool = DevicePool(64, backend=backend, alignment=1)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        with self.assertRaisesRegex(RuntimeError, "record failed"):
            lease.record_stream("stream")
        buffer.close()
        with self.assertRaisesRegex(RuntimeError, "device sync failed"):
            lease.close()
        self.assertFalse(lease.closed)
        self.assertEqual(pool.stats().allocated_bytes, 16)

        # A later successful device synchronization makes release safe.
        lease.close()
        self.assertTrue(lease.closed)
        self.assertEqual(pool.stats().allocated_bytes, 0)
        pool.close()


    def test_async_backend_without_sync_fallback_cannot_release_after_record_failure(self):
        class NoFallbackBackend(BytearrayDeviceBackend):
            synchronize_device = None

            def record_event(self, stream=None):
                raise RuntimeError("record failed")

        backend = NoFallbackBackend()
        pool = DevicePool(64, backend=backend, alignment=1)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        with self.assertRaisesRegex(RuntimeError, "record failed"):
            lease.record_stream("stream")
        buffer.close()
        with self.assertRaises(DeviceEventError):
            lease.close()
        self.assertFalse(lease.closed)
        self.assertEqual(pool.stats().allocated_bytes, 16)
        # Installing a valid recovery path lets the still-live lease close safely.
        backend.synchronize_device = lambda: None
        lease.close()
        self.assertEqual(pool.stats().allocated_bytes, 0)
        pool.close()

    def test_external_event_must_implement_completion_contract(self):
        pool, _ = self.make_pool(64)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        with self.assertRaises(TypeError):
            lease.track_event(object())
        lease.close()
        buffer.close()
        pool.close()


    def test_lease_cannot_close_while_a_stream_use_scope_is_active(self):
        pool, backend = self.make_pool(64)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        scope = lease.use_on("stream")
        scope.__enter__()
        with self.assertRaises(DevicePoolBusy):
            lease.close()
        self.assertFalse(lease.closed)
        scope.__exit__(None, None, None)
        event = backend.events[-1]
        buffer.close()
        lease.close()
        self.assertEqual(pool.stats().allocated_bytes, 16)
        event.set_complete()
        pool.reap()
        self.assertEqual(pool.stats().allocated_bytes, 0)
        pool.close()


    def test_torch_cuda_event_wrapper_preserves_query_sync_and_wait(self):
        class FakeEvent:
            def __init__(self):
                self.recorded_on = None
                self.waited_on = None
                self.synced = False

            def record(self, stream):
                self.recorded_on = stream

            def query(self):
                return True

            def synchronize(self):
                self.synced = True

            def wait(self, stream):
                self.waited_on = stream

        class FakeCuda:
            def __init__(self):
                self.event = FakeEvent()
                self.default_stream = type("Stream", (), {"device": "cuda:0"})()

            def current_stream(self, device=None):
                return self.default_stream

            def Event(self, **kwargs):
                self.event_kwargs = kwargs
                return self.event

        class FakeTorch:
            def __init__(self):
                self.cuda = FakeCuda()

            @staticmethod
            def device(value):
                return str(value)

        fake_torch = FakeTorch()
        backend = TorchCudaBackend.__new__(TorchCudaBackend)
        backend._torch = fake_torch
        backend._device = "cuda:0"
        backend.device = "cuda:0"

        stream = type("Stream", (), {"device": "cuda:0"})()
        wrapped = backend.record_event(stream)
        self.assertIsInstance(wrapped, TorchCudaEvent)
        self.assertIs(fake_torch.cuda.event.recorded_on, stream)
        self.assertEqual(fake_torch.cuda.event_kwargs,
                         {"enable_timing": False, "blocking": False})
        self.assertTrue(wrapped.query())
        wrapped.wait_on(stream)
        self.assertIs(fake_torch.cuda.event.waited_on, stream)
        wrapped.synchronize()
        self.assertTrue(fake_torch.cuda.event.synced)

    def test_torch_cuda_event_rejects_cross_device_stream(self):
        class FakeTorch:
            @staticmethod
            def device(value):
                return str(value)

        event = type("Event", (), {"wait": lambda self, stream: None})()
        wrapped = TorchCudaEvent(event, FakeTorch(), "cuda:0")
        wrong_stream = type("Stream", (), {"device": "cuda:1"})()
        with self.assertRaises(ValueError):
            wrapped.wait_on(wrong_stream)


    def test_next_allocation_opportunistically_reaps_completed_release(self):
        pool, _ = self.make_pool(64)
        old_buffer = pool.allocate(16)
        old_lease = old_buffer.lease()
        event = old_lease.track_event(ManualDeviceEvent())
        old_buffer.close()
        old_lease.close()
        old_offset = old_buffer.offset
        old_generation = old_buffer.generation
        event.set_complete()

        # allocate() polls completed deferred releases before consulting the free list.
        new_buffer = pool.allocate(16)
        self.assertEqual(new_buffer.offset, old_offset)
        self.assertGreater(new_buffer.generation, old_generation)
        new_buffer.close()
        pool.close()

    def test_stats_is_observational_and_does_not_reap(self):
        pool, _ = self.make_pool(64)
        buffer = pool.allocate(16)
        lease = buffer.lease()
        event = lease.track_event(ManualDeviceEvent())
        buffer.close()
        lease.close()
        event.set_complete()

        self.assertEqual(pool.stats().allocated_bytes, 16)
        self.assertEqual(pool.stats().deferred_release_allocations, 1)
        self.assertEqual(pool.reap().released_allocations, 1)
        self.assertEqual(pool.stats().allocated_bytes, 0)
        pool.close()

    def test_manual_event_synchronize_blocks_until_completion(self):
        event = ManualDeviceEvent()
        completed = Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(lambda: (event.synchronize(), completed.set()))
            time.sleep(0.05)
            self.assertFalse(completed.is_set())
            event.set_complete()
            future.result(timeout=2)
        self.assertTrue(completed.is_set())


if __name__ == "__main__":
    unittest.main()
