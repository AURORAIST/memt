import unittest

from memt_stack.matrix_memory.telemetry import (
    SCHEMA_VERSION,
    ResourceEvent,
    ResourceRecorder,
)


class FakeClock:
    def __init__(self):
        self.ns = 0

    def __call__(self):
        return self.ns

    def advance(self, nanoseconds):
        self.ns += nanoseconds


class ResourceEventSchemaTests(unittest.TestCase):
    def test_event_roundtrip_preserves_fields(self):
        event = ResourceEvent(
            seq=3,
            kind="transfer",
            timestamp_ns=1_000,
            resource="page",
            identity="page-version-1",
            tenant="tenant-a",
            session="session-a",
            transaction="transaction-a",
            nbytes=4096,
            source_tier="host",
            target_tier="hbm",
            direction="h2d",
            duration_ns=12,
            detail=(("stage", "prefetch"),),
        )
        payload = event.to_dict()
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertEqual(payload["detail"], [["stage", "prefetch"]])
        restored = ResourceEvent.from_dict(payload)
        self.assertEqual(restored, event)

    def test_invalid_events_are_rejected(self):
        with self.assertRaises(ValueError):
            ResourceEvent(seq=1, kind="unknown", timestamp_ns=0)
        with self.assertRaises(ValueError):
            ResourceEvent(seq=1, kind="alloc", timestamp_ns=0, tier="hbm",
                          resource="page", identity="p", nbytes=-1)
        with self.assertRaises(ValueError):
            ResourceEvent(seq=1, kind="alloc", timestamp_ns=0, tier="hbm", nbytes=4)
        with self.assertRaises(ValueError):
            ResourceEvent(seq=1, kind="transfer", timestamp_ns=0, source_tier="hbm",
                          target_tier="hbm", nbytes=4)
        with self.assertRaises(ValueError):
            ResourceEvent(seq=1, kind="commit", timestamp_ns=0, status="committed")
        with self.assertRaises(ValueError):
            ResourceEvent.from_dict({"schema_version": 999, "seq": 1,
                                     "kind": "alloc", "timestamp_ns": 0})


class ResourceRecorderTests(unittest.TestCase):
    def make_recorder(self, **kwargs):
        clock = FakeClock()
        return clock, ResourceRecorder(clock=clock, **kwargs)

    def test_allocation_release_conservation_and_occupancy(self):
        clock, recorder = self.make_recorder()
        recorder.allocation("hbm", "window", "claim-1", 1000, tenant="tenant-a",
                            transaction="tx-1")
        clock.advance(10)
        recorder.allocation("hbm", "window", "claim-2", 500, tenant="tenant-a",
                            transaction="tx-1")
        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["tiers"]["hbm"]["current_bytes"], 1500)
        self.assertEqual(snapshot["tiers"]["hbm"]["peak_bytes"], 1500)
        self.assertEqual(snapshot["tiers"]["hbm"]["allocated_bytes"], 1500)
        clock.advance(5)
        recorder.release("hbm", "claim-1")
        clock.advance(5)
        recorder.release("hbm", "claim-2")
        snapshot = recorder.snapshot()
        tier = snapshot["tiers"]["hbm"]
        self.assertEqual(tier["current_bytes"], 0)
        self.assertEqual(tier["freed_bytes"], 1500)
        # claim-1: 1000 B * 15 ns, claim-2: 500 B * 10 ns
        self.assertEqual(tier["closed_byte_ns"], 1000 * 15 + 500 * 10)
        self.assertEqual(tier["occupied_byte_ns"], tier["closed_byte_ns"])
        self.assertEqual(snapshot["anomalies"], 0)
        self.assertEqual(snapshot["open_allocations"], [])

    def test_logical_tile_allocation_does_not_inflate_physical_tiers(self):
        clock, recorder = self.make_recorder()
        recorder.tile_alloc("tx-1:(0, 0)", 800, tenant="tenant-a", transaction="tx-1")
        clock.advance(7)
        recorder.tile_free("tx-1:(0, 0)", status="completed")
        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["tiers"]["hbm"]["current_bytes"], 0)
        self.assertEqual(snapshot["tiers"]["hbm"]["allocated_bytes"], 0)
        transaction = snapshot["transactions"]["tx-1"]
        self.assertEqual(transaction["allocated_bytes"], 800)
        self.assertEqual(transaction["freed_bytes"], 800)
        self.assertEqual(transaction["byte_ns"], 800 * 7)
        self.assertEqual(transaction["tiles"], 1)

    def test_transfer_directions_and_tier_counters(self):
        _, recorder = self.make_recorder()
        recorder.transfer("host", "hbm", 4096, resource="page", identity="p1")
        recorder.transfer("hbm", "host", 2048, resource="page", identity="p2")
        recorder.transfer("host", "ssd", 512, resource="page", identity="p3")
        snapshot = recorder.snapshot()
        hbm, host, ssd = (snapshot["tiers"][tier] for tier in ("hbm", "host", "ssd"))
        self.assertEqual(hbm["transferred_in_bytes"], 4096)
        self.assertEqual(hbm["transferred_out_bytes"], 2048)
        self.assertEqual(host["transferred_out_bytes"], 4096 + 512)
        self.assertEqual(host["transferred_in_bytes"], 2048)
        self.assertEqual(ssd["transferred_in_bytes"], 512)
        directions = [event["direction"] for event in recorder.recent_events()]
        self.assertEqual(directions, ["h2d", "d2h", "spill"])

    def test_kernel_and_transaction_costs_are_aggregated(self):
        _, recorder = self.make_recorder()
        recorder.begin_transaction("tx-1", tenant="tenant-a", session="session-a")
        recorder.kernel("tile", "tx-1:(0, 0)", duration_ns=250, nbytes=128,
                        tenant="tenant-a", session="session-a", transaction="tx-1")
        recorder.end_transaction("tx-1", "committed", nbytes=128)
        snapshot = recorder.snapshot()
        transaction = snapshot["transactions"]["tx-1"]
        self.assertEqual(transaction["status"], "committed")
        self.assertEqual(transaction["kernel_ns"], 250)
        self.assertEqual(transaction["tiles"], 0)
        self.assertEqual(snapshot["tenants"]["tenant-a"]["kernel_ns"], 250)
        self.assertEqual(snapshot["sessions"]["session-a"]["kernel_ns"], 250)
        self.assertEqual(snapshot["totals"]["commit_events"], 1)

    def test_abort_is_recorded_as_abort_event(self):
        _, recorder = self.make_recorder()
        recorder.begin_transaction("tx-2", tenant="tenant-a")
        recorder.end_transaction("tx-2", "failed")
        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["transactions"]["tx-2"]["status"], "failed")
        self.assertEqual(snapshot["totals"]["abort_events"], 1)
        self.assertEqual(snapshot["totals"]["commit_events"], 0)

    def test_lifecycle_mismatches_are_anomalies_not_exceptions(self):
        _, recorder = self.make_recorder()
        recorder.allocation("hbm", "window", "claim-1", 64)
        recorder.allocation("hbm", "window", "claim-1", 64)
        recorder.release("hbm", "missing")
        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["anomalies"], 2)
        reasons = [row["reason"] for row in snapshot["recent_anomalies"]]
        self.assertIn("duplicate-allocation", reasons)
        self.assertIn("unmatched-release", reasons)
        # 重复分配不重复计入物理占用。
        self.assertEqual(snapshot["tiers"]["hbm"]["current_bytes"], 64)
        self.assertEqual(snapshot["tiers"]["hbm"]["allocated_bytes"], 64)

    def test_partial_release_keeps_remaining_allocation_open(self):
        clock, recorder = self.make_recorder()
        recorder.allocation("ssd", "backing", "ticket-1", 1000, tenant="tenant-a")
        clock.advance(10)
        recorder.shrink("ssd", "ticket-1", 400)
        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["tiers"]["ssd"]["current_bytes"], 600)
        self.assertEqual(snapshot["tiers"]["ssd"]["freed_bytes"], 400)
        self.assertEqual(snapshot["tiers"]["ssd"]["closed_byte_ns"], 4000)
        self.assertEqual(len(snapshot["open_allocations"]), 1)
        clock.advance(10)
        recorder.release("ssd", "ticket-1")
        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["tiers"]["ssd"]["current_bytes"], 0)
        # 剩余 600 B 仍从原始分配时刻计费：400*10 + 600*20。
        self.assertEqual(snapshot["tiers"]["ssd"]["closed_byte_ns"], 4000 + 12000)

    def test_event_log_and_identity_costs_are_bounded(self):
        _, recorder = self.make_recorder(max_events=4, max_identities=2)
        for index in range(6):
            recorder.allocation("hbm", "page", f"page-{index}", 16)
        snapshot = recorder.snapshot()
        self.assertEqual(snapshot["event_count"], 4)
        self.assertEqual(len(snapshot["resources"]), 2)
        self.assertEqual(snapshot["dropped_identities"], 4)
        self.assertEqual(snapshot["sequence"], 6)

    def test_snapshot_can_include_events_and_recent_events_limit(self):
        _, recorder = self.make_recorder()
        recorder.allocation("host", "window", "window-1", 32)
        recorder.release("host", "window-1")
        snapshot = recorder.snapshot(include_events=True)
        self.assertEqual([event["kind"] for event in snapshot["events"]], ["alloc", "free"])
        self.assertEqual(recorder.recent_events(1)[0]["kind"], "free")
        self.assertEqual(recorder.recent_events(0), [])


if __name__ == "__main__":
    unittest.main()
