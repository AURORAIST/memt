import json
import tempfile
import unittest
from pathlib import Path

from tools.experiments.baseline_runner import (
    ARM_NAMES,
    build_access_trace,
    estimate_memt_paged_pool_bytes,
    run_baseline_suite,
)


class BaselineRunnerTests(unittest.TestCase):
    def test_access_trace_is_deterministic_and_bounded(self):
        first = build_access_trace(4, 5, 2, seed=17)
        second = build_access_trace(4, 5, 2, seed=17)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4 * 8 * 2)
        self.assertTrue(all(0 <= tenant < 4 for tenant, _ in first))
        self.assertTrue(all(0 <= page < 5 for _, page in first))

    def test_memt_preallocation_estimate_matches_page_pool_layout(self):
        self.assertEqual(
            estimate_memt_paged_pool_bytes(4, 4, 8),
            6 * 4 * (256 + 8),
        )

    def test_same_budget_suite_runs_all_arms_and_matches_gmmr_to_lru_model(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = run_baseline_suite(
                output,
                tenants=4,
                pages_per_object=4,
                page_side=8,
                pool_bytes=2048,
                rounds=1,
                seed=7,
                device="cpu",
                arms=ARM_NAMES,
            )

            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["trace"]["access_count"], 28)
            self.assertEqual(
                set(result["arm_statuses"]),
                set(ARM_NAMES),
            )
            self.assertEqual(result["arms"]["independent"]["status"], "passed")
            self.assertEqual(result["arms"]["fifo"]["status"], "passed")
            self.assertEqual(result["arms"]["lru"]["status"], "passed")
            self.assertEqual(
                result["arms"]["memt-existing"]["status"],
                "budget_exceeded",
            )

            fifo = result["arms"]["fifo"]
            lru = result["arms"]["lru"]
            self.assertLess(lru["misses"], fifo["misses"])
            self.assertEqual(
                result["arms"]["gmmr-managed"]["status"],
                "passed",
                result["arms"]["gmmr-managed"].get("error"),
            )
            gmmr_upload_bytes = result["arms"]["gmmr-managed"][
                "device_residency_before_close"
            ]["upload_bytes"]
            self.assertEqual(gmmr_upload_bytes, lru["h2d_bytes"])
            self.assertTrue(result["arms"]["gmmr-managed"]["accounting_ok"])

            for arm in ARM_NAMES:
                arm_dir = output / arm
                self.assertTrue((arm_dir / "resource_events.jsonl").is_file())
                self.assertTrue((arm_dir / "cost_report.json").is_file())

            saved = json.loads(
                (output / "baseline_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved["workload_id"], result["workload_id"])
            self.assertEqual(saved["trace"]["sha256"], result["trace"]["sha256"])
            self.assertIn("reference cache models", " ".join(saved["comparison_notes"]))

    def test_shared_reference_cache_rejects_a_page_larger_than_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_baseline_suite(
                directory,
                tenants=2,
                pages_per_object=2,
                page_side=8,
                pool_bytes=128,
                rounds=1,
                arms=("fifo", "lru"),
            )
        self.assertEqual(result["arms"]["fifo"]["status"], "budget_exceeded")
        self.assertEqual(result["arms"]["lru"]["status"], "budget_exceeded")


if __name__ == "__main__":
    unittest.main()
