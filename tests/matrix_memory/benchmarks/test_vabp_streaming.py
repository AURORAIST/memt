"""Streaming workload controls; no complete matrix read is allowed."""

import unittest
from unittest.mock import patch

from benchmarks.vabp.runner import MODES, run_sample
from benchmarks.vabp.workloads import Workload, page_region, source_chunks

from memt_stack.matrix_memory.core.runtime import MemoryHandle


class StreamingWorkloadTests(unittest.TestCase):
    def test_scale_descriptor_and_exact_budget(self):
        w = Workload("scale", 256 << 10, 16384, 8, 1 << 30)
        d = w.descriptor(w.tiles)
        self.assertEqual(d.shape, (32768, 32768))
        self.assertEqual(d.page_shape, (256, 256))
        self.assertEqual(d.logical_nbytes, 4 << 30)
        self.assertEqual(w.pool_bytes, 1 << 30)
        self.assertEqual(page_region(w, 16383).starts, (32512, 32512))
        generator = source_chunks(w)
        region, payload = next(generator)
        self.assertEqual(region.shape, (256, 256))
        self.assertEqual(payload.nbytes, 256 << 10)
        generator.close()

    def test_small_four_modes_without_full_read(self):
        w = Workload("unique", 4096, 16, 8)
        with patch.object(MemoryHandle, "read", side_effect=AssertionError("full read forbidden")):
            for mode in MODES:
                with self.subTest(mode=mode):
                    sample = run_sample(w, mode, commit="streaming-control")
                    self.assertEqual(sample["verified_pages"], w.tiles)
                    self.assertEqual(sample["logical_output_bytes"], w.tiles * w.page_bytes)
                    self.assertTrue(sample["output_verified"])
