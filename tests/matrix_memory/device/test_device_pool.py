import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from memt_stack.matrix_memory.device.device_pool import (
    BytearrayDeviceBackend,
    DevicePool,
)
from memt_stack.matrix_memory.errors import (
    DeviceBufferReleased,
    DeviceOutOfMemory,
    DevicePoolBusy,
    DevicePoolClosed,
)


class DevicePoolTests(unittest.TestCase):
    def make_pool(self, capacity=2048, alignment=1):
        return DevicePool(
            capacity,
            backend=BytearrayDeviceBackend(),
            alignment=alignment,
        )

    def test_fixed_capacity_and_basic_allocate_release(self):
        pool = self.make_pool(1024)
        try:
            a = pool.allocate(100, owner="tenant-a")
            b = pool.allocate(200, owner="tenant-b")
            self.assertEqual(a.offset, 0)
            self.assertEqual(b.offset, 100)
            stats = pool.stats()
            self.assertEqual(stats.capacity_bytes, 1024)
            self.assertEqual(stats.allocated_bytes, 300)
            self.assertEqual(stats.free_bytes, 724)
            self.assertEqual(stats.active_allocations, 2)
            self.assertEqual(stats.peak_allocated_bytes, 300)
            a.close()
            b.close()
            stats = pool.stats()
            self.assertEqual(stats.allocated_bytes, 0)
            self.assertEqual(stats.free_bytes, 1024)
            self.assertEqual(stats.free_block_count, 1)
            self.assertEqual(stats.largest_free_block, 1024)
        finally:
            pool.close()

    def test_pool_wide_alignment_is_applied_to_every_allocation(self):
        pool = self.make_pool(2048, alignment=512)
        try:
            a = pool.allocate(10)
            b = pool.allocate(10)
            c = pool.allocate(10)
            self.assertEqual(a.offset % 512, 0)
            self.assertEqual(b.offset % 512, 0)
            self.assertEqual(c.offset % 512, 0)
            self.assertEqual(a.offset, 0)
            self.assertEqual(b.offset, 512)
            self.assertEqual(c.offset, 1024)
            a.close()
            b.close()
            c.close()
        finally:
            pool.close()

    def test_free_ranges_split_and_coalesce(self):
        pool = self.make_pool(128)
        try:
            a = pool.allocate(32)
            b = pool.allocate(32)
            c = pool.allocate(32)
            self.assertEqual([a.offset, b.offset, c.offset], [0, 32, 64])
            b.close()
            stats = pool.stats()
            self.assertEqual(stats.free_block_count, 2)
            self.assertEqual(stats.largest_free_block, 32)
            a.close()
            c.close()
            stats = pool.stats()
            self.assertEqual(stats.free_block_count, 1)
            self.assertEqual(stats.largest_free_block, 128)
        finally:
            pool.close()

    def test_fragmentation_is_reported_and_contiguous_oom_is_explicit(self):
        pool = self.make_pool(128)
        try:
            blocks = [pool.allocate(32) for _ in range(4)]
            blocks[0].close()
            blocks[2].close()
            stats = pool.stats()
            self.assertEqual(stats.free_bytes, 64)
            self.assertEqual(stats.largest_free_block, 32)
            self.assertEqual(stats.fragmentation_bytes, 32)
            with self.assertRaises(DeviceOutOfMemory) as caught:
                pool.allocate(48)
            self.assertEqual(caught.exception.requested_bytes, 48)
            self.assertEqual(caught.exception.free_bytes, 64)
            self.assertEqual(caught.exception.largest_free_block, 32)
            blocks[1].close()
            blocks[3].close()
        finally:
            pool.close()

    def test_best_fit_keeps_the_large_hole_for_a_later_larger_request(self):
        # Layout: a|b|c|d|e with b, c and d freed, so the free list is the
        # 36-byte hole at 14 plus the 18-byte hole at 62. First-fit would spend
        # the 36-byte hole on the 18-byte request and then fail on the 34-byte
        # request; best-fit packs 18 into the 18-byte hole and succeeds.
        pool = self.make_pool(80)
        kept = []
        try:
            kept.append(pool.allocate(14))
            first_hole = pool.allocate(21)
            second_hole = pool.allocate(7)
            third_hole = pool.allocate(8)
            kept.append(pool.allocate(12))
            first_hole.close()
            second_hole.close()
            third_hole.close()
            stats = pool.stats()
            self.assertEqual(stats.free_bytes, 54)
            self.assertEqual(stats.largest_free_block, 36)

            small = pool.allocate(18)
            self.assertEqual(small.offset, 62)
            kept.append(small)
            large = pool.allocate(34)
            self.assertEqual(large.offset, 14)
            kept.append(large)

            stats = pool.stats()
            self.assertEqual(stats.allocated_bytes, 78)
            self.assertEqual(stats.free_bytes, 2)
            self.assertEqual(stats.largest_free_block, 2)
            self.assertEqual(stats.peak_allocated_bytes, 78)
        finally:
            for block in kept:
                block.close()
            pool.close()

    def test_capacity_exhaustion_does_not_corrupt_allocator(self):
        pool = self.make_pool(64)
        try:
            block = pool.allocate(64)
            with self.assertRaises(DeviceOutOfMemory):
                pool.allocate(1)
            self.assertEqual(pool.stats().allocated_bytes, 64)
            block.close()
            self.assertEqual(pool.stats().free_bytes, 64)
        finally:
            pool.close()

    def test_generation_changes_when_offset_is_reused(self):
        pool = self.make_pool(64)
        try:
            old = pool.allocate(16)
            old_generation = old.generation
            old_offset = old.offset
            old.close()
            new = pool.allocate(16)
            self.assertEqual(new.offset, old_offset)
            self.assertGreater(new.generation, old_generation)
            with self.assertRaises(DeviceBufferReleased):
                old.read()
            new.close()
        finally:
            pool.close()

    def test_write_read_and_subrange_bounds(self):
        pool = self.make_pool(64)
        try:
            buffer = pool.allocate(16)
            buffer.write(b"abcdefgh")
            buffer.write(b"XY", relative_offset=2)
            self.assertEqual(buffer.read(8), b"abXYefgh")
            self.assertEqual(buffer.read(2, relative_offset=2), b"XY")
            with self.assertRaises(ValueError):
                buffer.write(b"too long for allocation", relative_offset=0)
            with self.assertRaises(ValueError):
                buffer.read(100)
            buffer.close()
        finally:
            pool.close()

    def test_typed_numpy_view_is_bounded_to_allocation(self):
        pool = self.make_pool(64)
        try:
            buffer = pool.allocate(16)
            view = buffer.view("float32", (2, 2))
            view[:] = np.array([[1, 2], [3, 4]], dtype=np.float32)
            np.testing.assert_array_equal(
                np.frombuffer(buffer.read(), dtype=np.float32).reshape(2, 2),
                [[1, 2], [3, 4]],
            )
            with self.assertRaises(ValueError):
                buffer.view("float32", (3, 3))
            buffer.close()
        finally:
            pool.close()


    def test_bfloat16_storage_view_uses_two_bytes_per_element(self):
        pool = self.make_pool(64)
        try:
            block = pool.allocate(8)
            raw = np.array([0x3F80, 0x4000, 0x4040, 0x4080], dtype=np.uint16)
            block.write(raw)
            view = block.view("bfloat16", (2, 2))
            # The bytearray backend exposes the raw 16-bit representation.
            np.testing.assert_array_equal(
                view, np.array([[0x3F80, 0x4000], [0x4040, 0x4080]], dtype=np.uint16)
            )
            block.close()
        finally:
            pool.close()

    def test_typed_view_rejects_misaligned_offset(self):
        pool = self.make_pool(64)
        try:
            buffer = pool.allocate(16)
            with self.assertRaises(ValueError):
                buffer.view("float32", (1,), relative_offset=1)
            buffer.close()
        finally:
            pool.close()

    def test_close_is_idempotent_but_pool_refuses_live_allocations(self):
        pool = self.make_pool(64)
        block = pool.allocate(8)
        with self.assertRaises(DevicePoolBusy):
            pool.close()
        block.close()
        block.close()
        pool.close()
        pool.close()
        with self.assertRaises(DevicePoolClosed):
            pool.allocate(1)

    def test_foreign_pool_buffer_cannot_be_released(self):
        first = self.make_pool(64)
        second = self.make_pool(64)
        try:
            block = first.allocate(8)
            with self.assertRaises(DeviceBufferReleased):
                second.release(block)
            self.assertEqual(first.stats().allocated_bytes, 8)
            block.close()
        finally:
            first.close()
            second.close()


    def test_default_backend_requires_real_cuda_and_never_silently_falls_back(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        if torch.cuda.is_available():
            self.skipTest("CUDA is available; this test covers CPU-only environments")
        with self.assertRaisesRegex(RuntimeError, "available CUDA device"):
            DevicePool(64)

    def test_invalid_capacity_alignment_and_size(self):
        with self.assertRaises(ValueError):
            DevicePool(0, backend=BytearrayDeviceBackend())
        with self.assertRaises(ValueError):
            DevicePool(64, backend=BytearrayDeviceBackend(), alignment=3)
        pool = self.make_pool(64)
        try:
            for invalid in (0, -1, True, 1.5):
                with self.assertRaises(ValueError):
                    pool.allocate(invalid)
        finally:
            pool.close()

    def test_concurrent_allocate_and_release_preserves_capacity(self):
        pool = self.make_pool(4096)

        def worker(index):
            for _ in range(100):
                block = pool.allocate(8, owner=f"worker-{index}")
                block.write(bytes([index % 256]) * 8)
                self.assertEqual(block.read(), bytes([index % 256]) * 8)
                block.close()

        try:
            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(worker, range(8)))
            stats = pool.stats()
            self.assertEqual(stats.allocated_bytes, 0)
            self.assertEqual(stats.active_allocations, 0)
            self.assertEqual(stats.total_allocations, 800)
            self.assertEqual(stats.total_frees, 800)
            self.assertEqual(stats.free_block_count, 1)
            self.assertEqual(stats.free_bytes, 4096)
        finally:
            pool.close()


    def test_pool_release_marks_the_buffer_closed(self):
        pool = self.make_pool(64)
        try:
            block = pool.allocate(8)
            pool.release(block)
            self.assertTrue(block.closed)
            with self.assertRaises(DeviceBufferReleased):
                block.read()
            self.assertEqual(pool.stats().allocated_bytes, 0)
        finally:
            pool.close()

    def test_concurrent_double_close_is_idempotent(self):
        pool = self.make_pool(64)
        try:
            block = pool.allocate(8)
            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(lambda _: block.close(), range(32)))
            self.assertTrue(block.closed)
            self.assertEqual(pool.stats().allocated_bytes, 0)
            self.assertEqual(pool.stats().total_frees, 1)
        finally:
            pool.close()


    def test_pool_allocates_one_backing_region_and_suballocates_inside_it(self):
        class CountingBackend(BytearrayDeviceBackend):
            def __init__(self):
                self.backing_allocations = 0

            def allocate_pool(self, capacity_bytes, alignment):
                self.backing_allocations += 1
                return super().allocate_pool(capacity_bytes, alignment)

        backend = CountingBackend()
        pool = DevicePool(256, backend=backend, alignment=1)
        try:
            blocks = [pool.allocate(16) for _ in range(8)]
            self.assertEqual(backend.backing_allocations, 1)
            self.assertEqual(len({block.offset for block in blocks}), 8)
            self.assertEqual(pool.stats().active_allocations, 8)
            for block in blocks:
                block.close()
        finally:
            pool.close()


    def test_logical_pool_base_is_physically_aligned(self):
        import ctypes

        backend = BytearrayDeviceBackend()
        pool = DevicePool(512, backend=backend, alignment=256)
        try:
            address = ctypes.addressof(ctypes.c_char.from_buffer(pool._storage))
            self.assertEqual((address + pool._base_offset) % 256, 0)
            block = pool.allocate(8)
            self.assertEqual((address + pool._base_offset + block.offset) % 256, 0)
            block.close()
        finally:
            pool.close()

    def test_stats_report_alignment_and_closed_state(self):
        pool = self.make_pool(64, alignment=16)
        self.assertEqual(pool.stats().alignment, 16)
        self.assertFalse(pool.stats().closed)
        pool.close()
        self.assertTrue(pool.stats().closed)

    def test_buffer_context_manager_releases_allocation(self):
        pool = self.make_pool(64)
        try:
            with pool.allocate(8) as block:
                block.write(b"12345678")
                self.assertEqual(block.read(), b"12345678")
            self.assertEqual(pool.stats().allocated_bytes, 0)
            with self.assertRaises(DeviceBufferReleased):
                block.read()
        finally:
            pool.close()


if __name__ == "__main__":
    unittest.main()
