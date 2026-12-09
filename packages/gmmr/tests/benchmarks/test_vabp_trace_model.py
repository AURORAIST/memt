import unittest

from benchmarks.preanalysis.vabp_trace_model import (
    max_input_pages_at_full_depth,
    run_model,
)


class VABPTraceModelTests(unittest.TestCase):
    def test_pipeline_output_slots_reduce_effective_input_capacity(self):
        self.assertEqual(
            max_input_pages_at_full_depth(
                pool_pages=4, residency_pages=3, pipeline_depth=1
            ),
            3,
        )
        self.assertEqual(
            max_input_pages_at_full_depth(
                pool_pages=4, residency_pages=3, pipeline_depth=2
            ),
            2,
        )

    def test_documented_ready_window_eight_results_are_reproducible(self):
        report = run_model()
        rows = {
            (row["pipeline_depth"], row["ready_window"], row["pattern"]): row
            for row in report["rows"]
        }
        self.assertEqual(rows[(1, 8, "cyclic")]["fifo_uploads"], 64)
        self.assertEqual(rows[(1, 8, "cyclic")]["vabp_uploads"], 6)
        self.assertEqual(rows[(2, 8, "cyclic")]["fifo_uploads"], 64)
        self.assertEqual(rows[(2, 8, "cyclic")]["vabp_uploads"], 10)
        self.assertEqual(rows[(2, 2, "cyclic")]["vabp_uploads"], 64)

    def test_negative_controls_do_not_claim_upload_reduction(self):
        report = run_model()
        for row in report["rows"]:
            if row["pattern"] in ("grouped", "unique"):
                self.assertEqual(row["fifo_uploads"], row["vabp_uploads"])

    def test_capacity_fit_control_has_no_upload_reduction(self):
        report = run_model()
        for row in report["capacity_fit_control"]["rows"]:
            self.assertEqual(row["fifo_uploads"], 4)
            self.assertEqual(row["vabp_uploads"], 4)


if __name__ == "__main__":
    unittest.main()
