import json
import tempfile
import unittest
from pathlib import Path

from memt_stack.matrix_memory.observability.resource_ledger import (
    ResourceCostLedger,
    ResourceEvent,
    ResourceLedgerError,
)


class ResourceCostLedgerTests(unittest.TestCase):
    def test_records_context_and_monotonic_timestamps(self):
        ledger = ResourceCostLedger(
            run_id="run-test",
            workload_id="steady-01",
            context={
                "tenant_id": "tenant-a",
                "session_id": "session-a",
                "policy": "managed",
                "scheduler": "vabp",
            },
        )
        event = ledger.record(
            "kernel",
            object_id="matrix-1",
            transaction_id="tx-1",
            start_ns=100,
            end_ns=145,
            metadata={"timing_scope": "host_execution"},
        )
        self.assertEqual(event.run_id, "run-test")
        self.assertEqual(event.workload_id, "steady-01")
        self.assertEqual(event.tenant_id, "tenant-a")
        self.assertEqual(event.policy, "managed")
        self.assertEqual(event.scheduler, "vabp")
        self.assertEqual(event.duration_ns, 45)
        self.assertEqual(ledger.events(), (event,))

    def test_integrates_hbm_occupancy_across_allocate_and_release(self):
        ledger = ResourceCostLedger(run_id="occupancy")
        ledger.record(
            "allocate",
            resource_id="alloc-1",
            resource_tier="hbm",
            bytes=100,
            start_ns=10,
        )
        ledger.record(
            "allocate",
            resource_id="alloc-2",
            resource_tier="hbm",
            bytes=50,
            start_ns=20,
        )
        ledger.record(
            "release",
            resource_id="alloc-1",
            resource_tier="hbm",
            bytes=100,
            start_ns=40,
        )
        ledger.record(
            "release",
            resource_id="alloc-2",
            resource_tier="hbm",
            bytes=50,
            start_ns=50,
        )
        summary = ledger.summary(end_ns=60)
        self.assertEqual(summary["occupancy_byte_ns"]["hbm"], 100 * 10 + 150 * 20 + 50 * 10)
        self.assertEqual(summary["current_bytes_by_tier"]["hbm"], 0)
        self.assertEqual(summary["live_allocation_count"], 0)

    def test_keeps_live_allocations_and_integrates_to_explicit_end(self):
        ledger = ResourceCostLedger(run_id="live")
        ledger.record(
            "allocate",
            resource_id="alloc-1",
            resource_tier="host",
            bytes=32,
            start_ns=100,
        )
        summary = ledger.summary(end_ns=200)
        self.assertEqual(summary["occupancy_byte_ns"]["host"], 3200)
        self.assertEqual(summary["current_bytes_by_tier"]["host"], 32)
        self.assertEqual(summary["live_allocation_count"], 1)

    def test_rejects_release_without_allocation_and_size_mismatch(self):
        missing = ResourceCostLedger()
        missing.record(
            "release",
            resource_id="missing",
            resource_tier="ssd",
            bytes=10,
            start_ns=10,
        )
        with self.assertRaises(ResourceLedgerError):
            missing.summary()

        mismatch = ResourceCostLedger()
        mismatch.record(
            "allocate",
            resource_id="alloc",
            resource_tier="ssd",
            bytes=10,
            start_ns=10,
        )
        mismatch.record(
            "release",
            resource_id="alloc",
            resource_tier="ssd",
            bytes=9,
            start_ns=20,
        )
        with self.assertRaises(ResourceLedgerError):
            mismatch.summary()

    def test_rejects_duplicate_event_ids_and_invalid_event_schema(self):
        ledger = ResourceCostLedger()
        event = ResourceEvent(
            schema_version=1,
            event_id="same",
            run_id="run",
            event_type="kernel",
            start_ns=1,
            end_ns=2,
        )
        ledger.append(event)
        with self.assertRaises(ResourceLedgerError):
            ledger.append(event)
        with self.assertRaises(ResourceLedgerError):
            ledger.record("h2d", bytes=4, start_ns=1, end_ns=2)

    def test_jsonl_round_trip_preserves_events(self):
        ledger = ResourceCostLedger(
            run_id="jsonl",
            context={"tenant_id": "租户甲"},
        )
        ledger.record(
            "h2d",
            bytes=64,
            source_tier="host",
            destination_tier="hbm",
            page_id="page-1",
            start_ns=10,
            end_ns=30,
            metadata={"path": "sync"},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            self.assertEqual(ledger.write_jsonl(path), 1)
            loaded = ResourceCostLedger.read_jsonl(path)
            self.assertEqual(loaded.events(), ledger.events())
            self.assertEqual(loaded.run_id, "jsonl")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["tenant_id"], "租户甲")

    def test_sampled_occupancy_uses_last_observation_hold(self):
        ledger = ResourceCostLedger(run_id="sampled")
        ledger.record("sample", resource_tier="host", bytes=100, start_ns=10)
        ledger.record("sample", resource_tier="host", bytes=40, start_ns=30)
        summary = ledger.summary(end_ns=50)
        self.assertEqual(summary["sample_count_by_tier"]["host"], 2)
        self.assertEqual(summary["sampled_occupancy_byte_ns"]["host"], 100 * 20 + 40 * 20)
        self.assertEqual(summary["sampled_occupancy_byte_seconds"]["host"], 0.0000028)

    def test_failed_events_are_counted_but_not_charged_as_completed_bytes(self):
        ledger = ResourceCostLedger()
        ledger.record(
            "d2h",
            bytes=128,
            source_tier="hbm",
            destination_tier="host",
            status="failed",
            start_ns=1,
            end_ns=5,
        )
        summary = ledger.summary()
        self.assertEqual(summary["bytes_by_event_type"]["d2h"], 128)
        self.assertNotIn("d2h", summary["completed_bytes_by_event_type"])
        self.assertEqual(summary["duration_ns_by_event_type"]["d2h"], 4)

    def test_native_group_metadata_is_aggregated_for_metrics_and_reports(self):
        ledger = ResourceCostLedger(run_id="native-group")
        for start, estimated, actual, pages, hits in (
            (10, (100, 200), (90, 180), 4, 3),
            (20, (50,), (40,), 2, 0),
        ):
            ledger.record(
                "metadata",
                start_ns=start,
                status="completed",
                metadata={
                    "phase": "native_group_report",
                    "scheduler_seconds": 0.5,
                    "estimated_transfer_bytes": list(estimated),
                    "actual_transfer_bytes": list(actual),
                    "lanes": len(estimated),
                    "pages": pages,
                    "resident_hits": hits,
                    "fallback_reason": None,
                },
            )
        group = ledger.summary()["native_group"]
        self.assertEqual(group["reports"], 2)
        self.assertAlmostEqual(group["scheduler_seconds"], 1.0)
        self.assertEqual(group["estimated_transfer_bytes"], 350)
        self.assertEqual(group["actual_transfer_bytes"], 310)
        self.assertEqual(group["lanes"], 3)
        self.assertEqual(group["pages"], 6)
        self.assertEqual(group["resident_hits"], 3)
        self.assertEqual(group["resident_hit_rate"], 0.5)
        self.assertEqual(group["fallbacks"], 0)


if __name__ == "__main__":
    unittest.main()
