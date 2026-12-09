"""Focused R2a correctness/lifetime tests; CUDA is optional."""

import unittest
from unittest.mock import patch

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.errors import DeviceOutOfMemory

try:
    import torch
except ImportError:
    torch = None


def descriptor():
    return MatrixDescriptor("float32", (5, 4), (2, 2), LayoutDescriptor("c", (0, 1), 0))


class DeviceCandidateTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64))
        self.addCleanup(self.runtime.close, wait=True)
        self.original = np.arange(20, dtype=np.float32).reshape(5, 4)
        self.handle = self.runtime.create_matrix(descriptor(), self.original)

    def test_full_page_and_edge_page_publish_with_snapshot_isolation(self):
        with self.handle.snapshot() as old:
            with self.handle.begin_transaction() as tx:
                with tx.device_candidate((0, 0)) as out:
                    self.assertEqual(out.shape, (2, 2))
                    self.assertEqual(self.runtime.device_pool.stats().allocated_bytes, 16)
                    out[...] = 123
                    with self.assertRaisesRegex(RuntimeError, "active device candidate"):
                        tx.commit()
                    with self.assertRaisesRegex(RuntimeError, "active device candidate"):
                        tx.overwrite(self.original)
                self.assertEqual(self.runtime.device_pool.stats().allocated_bytes, 0)
                with tx.device_candidate((2, 1)) as out:
                    self.assertEqual(out.shape, (1, 2))
                    out[...] = 99
                np.testing.assert_array_equal(self.handle.read(), self.original)
                expected = self.original.copy()
                expected[:2, :2] = 123
                expected[4:, 2:] = 99
                np.testing.assert_array_equal(tx.read(), expected)
                result = tx.commit()
                self.assertEqual(result.changed_pages, 2)
                self.assertEqual(result.reused_pages, 4)
                np.testing.assert_array_equal(self.handle.read(), expected)
                np.testing.assert_array_equal(self.handle.read(snapshot=old), self.original)

    def test_exception_poisons_whole_transaction(self):
        with self.handle.begin_transaction() as tx:
            with tx.device_candidate((0, 0)) as out:
                out[...] = 9
            with self.assertRaisesRegex(ValueError, "kernel failed"):
                with tx.device_candidate((0, 1)) as out:
                    out[...] = 8
                    raise ValueError("kernel failed")
            with self.assertRaisesRegex(RuntimeError, "must roll back"):
                tx.commit()
        np.testing.assert_array_equal(self.handle.read(), self.original)
        self.assertEqual(self.runtime.device_pool.stats().allocated_bytes, 0)

    def test_pool_oom_does_not_publish(self):
        with self.runtime.device_pool.allocate(64) as occupied:
            self.assertEqual(occupied.byte_length, 64)
            with self.handle.begin_transaction() as tx:
                with self.assertRaises(DeviceOutOfMemory):
                    with tx.device_candidate((0, 0)):
                        self.fail("Allocation unexpectedly succeeded")
                with self.assertRaisesRegex(RuntimeError, "must roll back"):
                    tx.commit()
        np.testing.assert_array_equal(self.handle.read(), self.original)
        self.assertEqual(self.runtime.device_pool.stats().allocated_bytes, 0)

    def test_storage_failure_after_readback_rolls_back(self):
        with self.handle.begin_transaction() as tx:
            with patch.object(tx._staged_pages, "put", side_effect=OSError("disk failure")):
                with self.assertRaisesRegex(OSError, "disk failure"):
                    with tx.device_candidate((0, 0)) as out:
                        out[...] = 42
            with self.assertRaisesRegex(RuntimeError, "must roll back"):
                tx.commit()
        np.testing.assert_array_equal(self.handle.read(), self.original)
        self.assertEqual(self.runtime.device_pool.stats().allocated_bytes, 0)

    def test_active_scope_cannot_be_rolled_back(self):
        with self.handle.begin_transaction() as tx:
            with tx.device_candidate((0, 0)) as out:
                out[...] = 0
                with self.assertRaisesRegex(RuntimeError, "active candidate scope"):
                    tx.rollback()
            tx.rollback()
        np.testing.assert_array_equal(self.handle.read(), self.original)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_cuda_kernel_on_explicit_stream(self):
        with Runtime.open(device="cuda:0") as runtime:
            handle = runtime.create_matrix(descriptor(), self.original)
            stream = torch.cuda.Stream(device="cuda:0")
            with handle.begin_transaction() as tx:
                with tx.device_candidate((0, 0), stream=stream) as out:
                    out.fill_(77)
                tx.commit()
            expected = self.original.copy()
            expected[:2, :2] = 77
            np.testing.assert_array_equal(handle.read(), expected)
            self.assertEqual(runtime.device_pool.stats().allocated_bytes, 0)


if __name__ == "__main__":
    unittest.main()
