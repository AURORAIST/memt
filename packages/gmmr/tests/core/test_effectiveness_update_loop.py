"""Regression tests for the update-loop effectiveness workload."""

import unittest

from benchmarks.effectiveness import _run_gmmr, _run_memmap, _run_numpy


class EffectivenessUpdateLoopTests(unittest.TestCase):
    def test_gmmr_update_loop_reports_steps_and_keeps_values(self):
        run = _run_gmmr(8, "cpu", 32, 32, 256, "update-loop", 2)

        self.assertEqual(run["status"], "ok")
        self.assertTrue(run["detail"]["sample_matches_expected"])
        self.assertEqual(run["detail"]["steps"], 2)
        self.assertEqual(len(run["detail"]["step_seconds"]), 2)
        self.assertEqual(run["detail"]["per_step_ms"]["count"], 2)
        self.assertGreater(run["detail"]["update_seconds"], 0.0)

    def test_memmap_update_loop_releases_mapping_before_cleanup(self):
        run = _run_memmap(8, 256, "update-loop", 2)

        self.assertEqual(run["status"], "ok")
        self.assertEqual(len(run["detail"]["step_seconds"]), 2)
        self.assertEqual(run["detail"]["per_step_ms"]["count"], 2)

    def test_numpy_update_loop_matches_closed_form(self):
        run = _run_numpy(8, 256, "update-loop", 2)

        self.assertEqual(run["status"], "ok")
        self.assertAlmostEqual(run["detail"]["sum"], float(2 ** 3 - 1))


if __name__ == "__main__":
    unittest.main()
