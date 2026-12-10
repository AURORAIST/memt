import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from memt_stack.matrix_memory.observability.cost_model import (
    build_resource_cost_report,
)
from memt_stack.matrix_memory.observability.resource_ledger import ResourceCostLedger


class ResourceCostReportTests(unittest.TestCase):
    def make_ledger(self):
        ledger = ResourceCostLedger(
            run_id="cost-report",
            context={"tenant_id": "tenant-a", "policy": "managed", "scheduler": "vabp"},
        )
        ledger.record(
            "allocate",
            resource_id="hbm-1",
            resource_tier="hbm",
            bytes=100,
            start_ns=10,
        )
        ledger.record(
            "sample",
            resource_tier="host",
            bytes=50,
            start_ns=10,
        )
        ledger.record(
            "sample",
            resource_tier="ssd",
            bytes=200,
            start_ns=10,
        )
        ledger.record(
            "h2d",
            source_tier="host",
            destination_tier="hbm",
            bytes=40,
            start_ns=11,
            end_ns=15,
            metadata={"timing_scope": "host_wall_including_copy"},
        )
        ledger.record(
            "kernel",
            transaction_id="tx-1",
            bytes=0,
            start_ns=15,
            end_ns=25,
            status="submitted",
            metadata={"timing_scope": "host_enqueue"},
        )
        ledger.record(
            "commit",
            transaction_id="tx-1",
            object_id="matrix-1",
            bytes=100,
            start_ns=25,
            end_ns=35,
            status="committed",
        )
        ledger.record(
            "abort",
            transaction_id="tx-2",
            object_id="matrix-1",
            start_ns=36,
            end_ns=40,
            status="aborted",
        )
        ledger.record(
            "sample",
            resource_tier="host",
            bytes=50,
            start_ns=50,
        )
        ledger.record(
            "sample",
            resource_tier="ssd",
            bytes=200,
            start_ns=50,
        )
        ledger.record(
            "release",
            resource_id="hbm-1",
            resource_tier="hbm",
            bytes=100,
            start_ns=60,
        )
        return ledger

    def test_report_keeps_exact_and_sampled_costs_separate(self):
        ledger = self.make_ledger()
        report = build_resource_cost_report(ledger, end_ns=70)
        self.assertEqual(report["successful_commits"], 1)
        self.assertEqual(report["aborts"], 1)
        self.assertEqual(report["transfer_bytes"]["h2d"], 40)
        self.assertEqual(report["peak_allocated_bytes_by_tier"]["hbm"], 100)
        self.assertEqual(report["sampled_peak_bytes_by_tier"]["ssd"], 200)
        self.assertEqual(report["occupancy_byte_seconds"]["hbm"], 0.000005)
        self.assertEqual(
            report["sampled_occupancy_byte_seconds"]["host"],
            0.000003,
        )
        self.assertEqual(
            report["cost_per_successful_commit"]["h2d_bytes"],
            40.0,
        )
        self.assertEqual(report["kernel_host_enqueue_ns"], 10)
        self.assertNotIn("d2h", report["duration_percentiles_ns_by_event_type"])
        self.assertTrue(any("host submission" in note for note in report["interpretation_notes"]))

    def test_zero_successful_commits_has_no_division_or_fake_zero_cost(self):
        ledger = ResourceCostLedger(run_id="no-commits")
        ledger.record(
            "abort",
            transaction_id="tx-1",
            start_ns=1,
            end_ns=2,
            status="aborted",
        )
        report = build_resource_cost_report(ledger)
        self.assertEqual(report["successful_commits"], 0)
        self.assertIsNone(report["cost_per_successful_commit"])

    def test_report_consumes_native_group_scheduling_metadata(self):
        ledger = ResourceCostLedger(run_id="group")
        ledger.record(
            "metadata",
            start_ns=1,
            status="completed",
            metadata={
                "phase": "native_group_report",
                "scheduler_seconds": 0.25,
                "estimated_transfer_bytes": [10, 20],
                "actual_transfer_bytes": [8, 16],
                "lanes": 2,
                "pages": 4,
                "resident_hits": 1,
                "fallback_reason": "budget",
            },
        )
        report = build_resource_cost_report(ledger)
        group = report["native_group_scheduling"]
        self.assertEqual(group["reports"], 1)
        self.assertEqual(group["scheduler_seconds"], 0.25)
        self.assertEqual(group["estimated_transfer_bytes"], 30)
        self.assertEqual(group["actual_transfer_bytes"], 24)
        self.assertEqual(group["resident_hit_rate"], 0.25)
        self.assertEqual(group["fallbacks"], 1)

    def test_cost_report_cli_reads_jsonl_and_writes_json(self):
        ledger = self.make_ledger()
        repository_root = Path(__file__).resolve().parents[3]
        inference_dir = repository_root / "memt" / "inference"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.jsonl"
            output = root / "report.json"
            ledger.write_jsonl(events)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.experiments.resource_cost_report",
                    "--events",
                    str(events),
                    "--output",
                    str(output),
                ],
                cwd=inference_dir,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
