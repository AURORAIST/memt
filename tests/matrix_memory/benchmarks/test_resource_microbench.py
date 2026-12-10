"""Small real-runtime control for the resource microbenchmark."""

import unittest

from benchmarks.vabp.resource_microbench import measure


class ResourceMicrobenchTests(unittest.TestCase):
    def test_contiguous_and_fragmented(self):
        for fragmented in (False, True):
            result = measure(8, 4, 3, fragmented=fragmented)
            self.assertEqual(len(result["observation_ns"]), 3)
            self.assertEqual(len(result["feasibility_window_ns"]), 3)
            self.assertEqual(result["resident_pages"], 8)
            if fragmented:
                self.assertGreater(result["reclaimable_ranges"], 1)
