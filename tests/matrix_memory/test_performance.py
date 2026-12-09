import json
import logging
import unittest

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Runtime


def descriptor(shape, page_shape, dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


class ChecksumCacheTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime.open(device="cpu")
        self.handle = self.runtime.create_matrix(
            descriptor((4, 4), (2, 2)),
            np.arange(16, dtype=np.float32).reshape(4, 4),
        )

    def tearDown(self):
        self.runtime.close()

    def test_checksum_verified_once_per_page_version(self):
        self.handle.read()
        first = self.runtime.stats()
        self.handle.read()
        second = self.runtime.stats()

        self.assertGreaterEqual(first.checksum_verified_count, 4)
        self.assertEqual(second.checksum_verified_count, first.checksum_verified_count)
        self.assertGreaterEqual(
            second.checksum_skipped_count - first.checksum_skipped_count, 4
        )
        self.assertGreater(second.verified_cache_entries, 0)

    def test_checksum_recomputed_after_invalidate(self):
        self.handle.read()
        before = self.runtime.stats()
        target = self.runtime.page_version_store.ids()[0]
        self.runtime.page_store.verification.invalidate(target)

        self.handle.read()
        after = self.runtime.stats()
        self.assertEqual(after.checksum_verified_count, before.checksum_verified_count + 1)


class MetricsTests(unittest.TestCase):
    def test_metrics_is_json_serialisable_with_stable_keys(self):
        runtime = Runtime.open(device="cpu")
        try:
            handle = runtime.create_matrix(
                descriptor((2, 2), (2, 2)), np.zeros((2, 2), dtype=np.float32)
            )
            values = runtime.metrics()
            json.dumps(values)
            self.assertIn("runtime.objects", values)
            self.assertIn("runtime.page_versions", values)
            self.assertIn("device.allocated_bytes", values)
            self.assertEqual(values["runtime.objects"], 1)
            self.assertIsInstance(values["runtime.page_versions"], int)
            self.assertIsNotNone(handle)
        finally:
            runtime.close()

    def test_metrics_omit_device_keys_without_pool(self):
        runtime = Runtime()
        try:
            values = runtime.metrics()
            json.dumps(values)
            self.assertEqual([key for key in values if key.startswith("device.")], [])
        finally:
            runtime.close()


class LoggingTests(unittest.TestCase):
    def test_package_logger_does_not_touch_root_logger(self):
        logger = logging.getLogger("memt_stack.matrix_memory")
        self.assertTrue(any(isinstance(handler, logging.NullHandler) for handler in logger.handlers))
        root = logging.getLogger()
        for handler in logger.handlers:
            self.assertNotIn(handler, root.handlers)


if __name__ == "__main__":
    unittest.main(verbosity=2)
