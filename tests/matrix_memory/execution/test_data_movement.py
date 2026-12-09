import unittest

import numpy as np

from memt_stack.matrix_memory import (
    BytearrayDeviceBackend, DevicePool, HaloRegion, LayoutDescriptor,
    MatrixDescriptor, ResourceBudget, ResourceBudgetExceeded, Runtime,
    StencilOperation, StreamingExecutionError, StreamingExecutor,
    StreamingPlanError,
)


def descriptor(shape, page_shape, dtype="float32", epoch=0):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), epoch),
    )


class CountingBackend(BytearrayDeviceBackend):
    def __init__(self):
        self.copies = []

    def copy_from_host_async(self, storage, offset, host_buffer, length, stream=None):
        self.copies.append(("H2D", offset, length))
        return super().copy_from_host_async(storage, offset, host_buffer, length, stream)

    def copy_to_host_async(self, storage, offset, host_buffer, length, stream=None):
        self.copies.append(("D2H", offset, length))
        return super().copy_to_host_async(storage, offset, host_buffer, length, stream)


class FailingBackend(CountingBackend):
    def copy_from_host_async(self, storage, offset, host_buffer, length, stream=None):
        raise RuntimeError("injected submission failure")

    def copy_to_host_async(self, storage, offset, host_buffer, length, stream=None):
        raise RuntimeError("injected submission failure")


class TransferBatchTests(unittest.TestCase):
    def setUp(self):
        self.backend = CountingBackend()
        self.pool = DevicePool(
            64 * 1024, backend=self.backend, device="cpu-test", alignment=1
        )
        self.buffer = self.pool.allocate(16 * 1024)
        self.lease = None

    def tearDown(self):
        if self.lease is not None and not self.lease.closed:
            self.lease.close()
        if not self.buffer.closed:
            self.buffer.close()
        self.pool.reap(wait=True)
        self.pool.close()

    def open_lease(self):
        self.lease = self.buffer.lease()
        return self.lease

    def test_batch_merges_adjacent_regions(self):
        lease = self.open_lease()
        host = bytes(range(256)) * 12
        batch = self.pool.begin_transfer_batch()
        for index in range(3):
            batch.copy_to_device(
                lease, host, device_offset=index * 1024,
                length=1024, host_offset=index * 1024,
            )
        self.assertEqual(len(batch.entries), 3)
        event = batch.submit()

        self.assertEqual(batch.state, "COMPLETED")
        self.assertTrue(event.query())
        self.assertEqual(batch.submitted_runs, 1)
        self.assertEqual(len(self.backend.copies), 1)
        self.assertTrue(all(entry.status == "DONE" for entry in batch.entries))
        lease.close()
        self.assertEqual(self.buffer.read(3072), host[:3072])

    def test_batch_rejects_non_adjacent_or_cross_buffer(self):
        lease = self.open_lease()
        host = bytes(4096)
        batch = self.pool.begin_transfer_batch()
        batch.copy_to_device(
            lease, host, device_offset=0, length=1024, host_offset=0
        )
        batch.copy_to_device(
            lease, host, device_offset=4096, length=1024, host_offset=1024
        )
        batch.submit()
        self.assertEqual(len(self.backend.copies), 2)

        self.backend.copies.clear()
        other = self.pool.allocate(4 * 1024)
        other_lease = other.lease()
        try:
            batch = self.pool.begin_transfer_batch()
            batch.copy_to_device(
                lease, host, device_offset=0, length=1024, host_offset=0
            )
            batch.copy_to_device(
                other_lease, host, device_offset=0, length=1024, host_offset=1024
            )
            batch.submit()
            self.assertEqual(len(self.backend.copies), 2)
        finally:
            other_lease.close()
            other.close()

    def test_batch_budget_is_enforced_before_submit(self):
        lease = self.open_lease()
        host = bytes(16 * 1024)
        batch = self.pool.begin_transfer_batch()
        for index in range(9):
            batch.copy_to_device(
                lease, host, device_offset=index * 1024,
                length=1024, host_offset=index * 1024,
            )
        with self.assertRaises(ResourceBudgetExceeded):
            batch.submit()
        self.assertEqual(batch.state, "FAILED")
        self.assertTrue(all(entry.status == "FAILED" for entry in batch.entries))
        self.assertEqual(self.backend.copies, [])

    def test_batch_submit_failure_marks_all_entries_failed(self):
        backend = FailingBackend()
        pool = DevicePool(64 * 1024, backend=backend, device="cpu-test", alignment=1)
        buffer = pool.allocate(8 * 1024)
        lease = buffer.lease()
        try:
            batch = pool.begin_transfer_batch()
            for index in range(2):
                batch.copy_to_device(
                    lease, bytes(4096), device_offset=index * 1024,
                    length=1024, host_offset=index * 1024,
                )
            with self.assertRaises(RuntimeError):
                batch.submit()
            self.assertEqual(batch.state, "FAILED")
            self.assertTrue(all(entry.status == "FAILED" for entry in batch.entries))
            self.assertEqual(pool.stats().allocated_bytes, 8 * 1024)
        finally:
            lease.close()
            buffer.close()
            pool.reap(wait=True)
            pool.close()

    def test_batch_event_completion_releases_staging(self):
        lease = self.open_lease()
        batch = self.pool.begin_transfer_batch()
        batch.copy_to_device(lease, bytes(1024), device_offset=0, length=1024)
        event = batch.submit()
        self.assertTrue(event.query())
        self.assertTrue(all(entry.status == "DONE" for entry in batch.entries))
        lease.close()
        self.assertTrue(lease.closed)
        self.buffer.close()
        self.pool.reap(wait=True)
        self.assertEqual(self.pool.stats().allocated_bytes, 0)

    def test_batch_copies_back_to_host(self):
        self.buffer.write(b"payload")
        lease = self.open_lease()
        host = bytearray(7)
        batch = self.pool.begin_transfer_batch()
        batch.copy_to_host(lease, host, device_offset=0, length=7)
        batch.submit()
        self.assertEqual(bytes(host), b"payload")


class RelayoutTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime.open(device="cpu")
        self.data = np.arange(36, dtype=np.float32).reshape(6, 6)
        self.handle = self.runtime.create_matrix(
            descriptor((6, 6), (3, 3)), self.data
        )

    def tearDown(self):
        try:
            self.runtime.close()
        except Exception:
            pass

    def relayout_descriptor(self, page_shape=(2, 3), epoch=1, dtype="float32",
                            shape=(6, 6)):
        return descriptor(shape, page_shape, dtype, epoch)

    def test_relayout_preserves_values(self):
        with self.handle.begin_transaction() as transaction:
            transaction.relayout(self.relayout_descriptor())
            transaction.commit()
        np.testing.assert_array_equal(self.handle.read(), self.data)
        self.assertEqual(self.handle.descriptor().page_shape, (2, 3))

    def test_relayout_increments_layout_epoch_only(self):
        with self.handle.begin_transaction() as transaction:
            transaction.relayout(self.relayout_descriptor())
            transaction.commit()
        result = self.handle.descriptor()
        self.assertEqual(result.layout.layout_epoch, 1)
        self.assertEqual(result.shape, (6, 6))
        self.assertEqual(result.dtype, "float32")

    def test_relayout_old_snapshot_remains_readable(self):
        snapshot = self.handle.snapshot()
        try:
            with self.handle.begin_transaction() as transaction:
                transaction.relayout(self.relayout_descriptor())
                transaction.commit()
            np.testing.assert_array_equal(
                self.handle.read(snapshot=snapshot), self.data
            )
        finally:
            snapshot.close()

    def test_relayout_rejects_shape_and_dtype_change(self):
        with self.assertRaises(ValueError):
            with self.handle.begin_transaction() as transaction:
                transaction.relayout(
                    self.relayout_descriptor(shape=(4, 6))
                )
        with self.assertRaises(ValueError):
            with self.handle.begin_transaction() as transaction:
                transaction.relayout(
                    self.relayout_descriptor(dtype="float64")
                )
        with self.assertRaises(ValueError):
            with self.handle.begin_transaction() as transaction:
                transaction.relayout(self.relayout_descriptor(epoch=2))

    def test_relayout_failure_keeps_old_root(self):
        transaction = self.handle.begin_transaction()

        def failing(*args, **kwargs):
            raise RuntimeError("injected read failure")

        self.handle.read = failing
        try:
            with self.assertRaises(RuntimeError):
                transaction.relayout(self.relayout_descriptor())
        finally:
            del self.handle.read
            transaction.rollback()
        np.testing.assert_array_equal(self.handle.read(), self.data)
        self.assertEqual(self.handle.descriptor().page_shape, (3, 3))

    def test_relayout_page_larger_than_pool(self):
        budget = ResourceBudget(
            device_bytes=1 << 16,
            host_payload_bytes=1 << 20,
            pinned_bytes=1 << 16,
            storage_bytes=16 << 20,
        )
        runtime = Runtime.open(device="cpu", budget=budget)
        try:
            handle = runtime.create_matrix(
                descriptor((256, 256), (16, 16)), np.zeros((256, 256), np.float32)
            )
            transaction = handle.begin_transaction()
            with self.assertRaises(StreamingPlanError):
                transaction.relayout(
                    descriptor((256, 256), (256, 256), epoch=1)
                )
            transaction.rollback()
            self.assertEqual(handle.descriptor().page_shape, (16, 16))
        finally:
            runtime.close()


class CompactionTests(unittest.TestCase):
    def test_compaction_reclaims_dead_extents(self):
        runtime = Runtime.open(device="cpu")
        try:
            handle = runtime.create_matrix(
                descriptor((16, 16), (16, 16)), np.zeros((16, 16), np.float32)
            )
            transaction = handle.begin_transaction()
            for index in range(20):
                transaction.overwrite(
                    np.full((16, 16), float(index), np.float32)
                )
            transaction.commit()
            before = runtime.disk_store.used_bytes

            compacted, reclaimed, _ = runtime.disk_store.compact(
                min_dead_ratio=0.5, min_dead_bytes=1024
            )
            self.assertEqual(compacted, 1)
            self.assertGreater(reclaimed, 0)
            self.assertLess(runtime.disk_store.used_bytes, before)
            np.testing.assert_array_equal(
                handle.read(), np.full((16, 16), 19.0, np.float32)
            )
        finally:
            runtime.close()

    def test_compaction_skips_without_double_space(self):
        budget = ResourceBudget(
            device_bytes=1 << 16,
            host_payload_bytes=8 << 20,
            pinned_bytes=1 << 16,
            storage_bytes=int(4.75 * (1 << 20)),
        )
        runtime = Runtime.open(device="cpu", budget=budget)
        try:
            handle = runtime.create_matrix(
                descriptor((512, 512), (512, 512)),
                np.zeros((512, 512), np.float32),
            )
            transaction = handle.begin_transaction()
            try:
                for index in range(3):
                    transaction.overwrite(
                        np.full((512, 512), float(index), np.float32)
                    )
                transaction.commit()
            except BaseException:
                transaction.rollback()
                raise

            compacted, _, skipped = runtime.disk_store.compact(
                min_dead_ratio=0.1, min_dead_bytes=1
            )
            self.assertEqual(compacted, 0)
            self.assertEqual(skipped, 1)
            np.testing.assert_array_equal(
                handle.read(), np.full((512, 512), 2.0, np.float32)
            )
        finally:
            runtime.close()

    def test_compaction_runs_from_gc(self):
        runtime = Runtime.open(device="cpu")
        try:
            handle = runtime.create_matrix(
                descriptor((512, 512), (512, 512)),
                np.zeros((512, 512), np.float32),
            )
            transaction = handle.begin_transaction()
            for index in range(6):
                transaction.overwrite(
                    np.full((512, 512), float(index), np.float32)
                )
            transaction.commit()

            report = runtime.collect_garbage()
            self.assertGreaterEqual(report.packs_compacted, 1)
            self.assertGreater(report.compaction_bytes_reclaimed, 0)
            np.testing.assert_array_equal(
                handle.read(), np.full((512, 512), 5.0, np.float32)
            )
        finally:
            runtime.close()


def stencil_reference(data):
    padded = np.pad(data.astype(np.float64), 1)
    height, width = data.shape
    accumulator = np.zeros(data.shape, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            accumulator += padded[dy:dy + height, dx:dx + width]
    return accumulator / 9.0


class WideHaloOperation:
    workspace_bytes = 0

    def dependencies(self, tile):
        return (HaloRegion((0, 0), (10000, 10000)),)

    def dependency_mode(self):
        return "snapshot-input"

    def process_tile_with_dependencies(self, *args, **kwargs):
        raise AssertionError("planning must fail before execution")


class RecursiveOperation(WideHaloOperation):
    def dependencies(self, tile):
        return (HaloRegion(tile.region.starts, tile.region.stops),)

    def dependency_mode(self):
        return "previous-output"


class FailingStencil(StencilOperation):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def process_tile_with_dependencies(self, *args, **kwargs):
        self.calls += 1
        if self.calls >= 2:
            raise RuntimeError("injected tile failure")
        return super().process_tile_with_dependencies(*args, **kwargs)


class DependencyOperatorTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime.open(device="cpu")
        self.data = np.arange(36, dtype=np.float32).reshape(6, 6)
        self.handle = self.runtime.create_matrix(
            descriptor((6, 6), (3, 3)), self.data
        )

    def tearDown(self):
        try:
            self.runtime.close()
        except Exception:
            pass

    def test_stencil_matches_numpy_reference(self):
        with StreamingExecutor(self.runtime) as executor:
            result = executor.transform(self.handle, StencilOperation())
        np.testing.assert_allclose(
            result.handle.read(), stencil_reference(self.data), rtol=1e-6
        )

    def test_stencil_halo_works_across_page_boundaries(self):
        data = np.arange(81, dtype=np.float32).reshape(9, 9)
        handle = self.runtime.create_matrix(descriptor((9, 9), (3, 3)), data)
        with StreamingExecutor(self.runtime) as executor:
            result = executor.transform(handle, StencilOperation())
        np.testing.assert_allclose(
            result.handle.read(), stencil_reference(data), rtol=1e-6
        )

    def test_dependency_closure_rejected_when_too_large(self):
        before = self.runtime.object_store.count()
        with StreamingExecutor(self.runtime) as executor:
            with self.assertRaises(StreamingPlanError):
                executor.transform(self.handle, WideHaloOperation())
        self.assertEqual(self.runtime.object_store.count(), before)

    def test_cycle_in_dependencies_is_rejected(self):
        before = self.runtime.object_store.count()
        with StreamingExecutor(self.runtime) as executor:
            with self.assertRaises(StreamingPlanError):
                executor.transform(self.handle, RecursiveOperation())
        self.assertEqual(self.runtime.object_store.count(), before)

    def test_dependent_tile_failure_rolls_back(self):
        before_objects = self.runtime.object_store.count()
        before_pages = self.runtime.stats().page_version_count
        with StreamingExecutor(self.runtime) as executor:
            with self.assertRaises(StreamingExecutionError):
                executor.transform(self.handle, FailingStencil())
        self.assertEqual(self.runtime.object_store.count(), before_objects)
        self.assertEqual(self.runtime.stats().page_version_count, before_pages)
        np.testing.assert_array_equal(self.handle.read(), self.data)


if __name__ == "__main__":
    unittest.main()
