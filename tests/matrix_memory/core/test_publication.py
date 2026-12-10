import unittest
from pathlib import Path

import numpy as np

import memt_stack.matrix_memory
from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Runtime
from memt_stack.matrix_memory.errors import RuntimeClosed, RuntimeCloseError


def descriptor(shape, page_shape, dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


class RuntimeCloseTests(unittest.TestCase):
    def test_close_reports_all_blockers_and_remains_usable(self):
        runtime = Runtime.open(device="cpu")
        handle = runtime.create_matrix(
            descriptor((4, 4), (2, 2)), np.zeros((4, 4), dtype=np.float32)
        )
        snapshot = handle.snapshot()
        lease = handle.lease_page((0, 0))
        try:
            with self.assertRaises(RuntimeCloseError) as caught:
                runtime.close()
            message = str(caught.exception)
            self.assertIn("Snapshot", message)
            self.assertIn("PageLease", message)
            np.testing.assert_array_equal(
                handle.read(snapshot=snapshot), np.zeros((4, 4), dtype=np.float32)
            )
        finally:
            lease.close()
            snapshot.close()
        runtime.close()
        with self.assertRaises(RuntimeClosed):
            handle.read()

    def test_context_exit_preserves_original_exception(self):
        runtime = Runtime.open(device="cpu")
        handle = runtime.create_matrix(
            descriptor((2, 2), (2, 2)), np.zeros((2, 2), dtype=np.float32)
        )
        snapshot = handle.snapshot()
        with self.assertRaisesRegex(ValueError, "boom"):
            with runtime:
                raise ValueError("boom")
        snapshot.close()
        runtime.close()

    def test_transaction_constructor_failure_does_not_leak_snapshot(self):
        runtime = Runtime.open(device="cpu")
        handle = runtime.create_matrix(
            descriptor((2, 2), (2, 2)), np.zeros((2, 2), dtype=np.float32)
        )
        original = runtime.manifest_store.get_segment

        def boom(_segment_version_id):
            raise RuntimeError("segment lookup failed")

        runtime.manifest_store.get_segment = boom
        try:
            with self.assertRaisesRegex(RuntimeError, "segment lookup failed"):
                handle.begin_transaction()
        finally:
            runtime.manifest_store.get_segment = original
        self.assertEqual(runtime.snapshot_manager.active_count, 0)
        runtime.close()


class PackagingTests(unittest.TestCase):
    def test_version_is_single_sourced(self):
        root = Path(__file__).resolve().parents[3]
        self.assertFalse((root / "VERSION").exists())
        text = (root / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('dynamic = ["version"]', text)
        self.assertIsNone(
            __import__("re").search(r'(?m)^version\s*=\s*"', text),
            "pyproject must not hard-code the project version",
        )
        self.assertRegex(memt_stack.matrix_memory.__version__, r"^\d+\.\d+\.\d+$")

    def test_all_exports_are_importable(self):
        self.assertEqual(
            len(memt_stack.matrix_memory.__all__), len(set(memt_stack.matrix_memory.__all__))
        )
        for name in memt_stack.matrix_memory.__all__:
            self.assertTrue(hasattr(memt_stack.matrix_memory, name), f"missing export: {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
