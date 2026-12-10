"""DevicePool/TransferBatch 接入 ResourceCostLedger 的本地集成测试。"""

import unittest

from memt_stack.matrix_memory import BytearrayDeviceBackend, DevicePool
from memt_stack.matrix_memory.observability import (
    ResourceCostLedger,
    build_resource_cost_report,
)


class ResourceLedgerPoolTests(unittest.TestCase):
    def setUp(self):
        self.pool = DevicePool(
            64 * 1024, backend=BytearrayDeviceBackend(), device="cpu-test", alignment=1,
        )
        self.ledger = ResourceCostLedger()
        self.pool.set_resource_ledger(self.ledger)
        self.buffer = self.pool.allocate(4096, owner="page:p1")
        self.lease = self.buffer.lease()

    def tearDown(self):
        if not self.lease.closed:
            self.lease.close()
        if not self.buffer.closed:
            self.buffer.close()
        self.pool.reap(wait=True)
        self.pool.close()

    def test_allocate_transfer_release_are_recorded(self):
        host = bytes(range(256)) * 16
        batch = self.pool.begin_transfer_batch()
        batch.copy_to_device(self.lease, host, length=4096)
        batch.submit()

        out = bytearray(4096)
        batch = self.pool.begin_transfer_batch()
        batch.copy_to_host(self.lease, out, length=4096)
        batch.submit()

        self.lease.close()
        self.buffer.close()
        self.pool.reap(wait=True)

        events = self.ledger.events()
        kinds = [event.event_type for event in events]
        self.assertIn("allocate", kinds)
        self.assertIn("h2d", kinds)
        self.assertIn("d2h", kinds)
        self.assertIn("release", kinds)
        allocate = next(event for event in events if event.event_type == "allocate")
        self.assertEqual(allocate.page_id, "p1")
        self.assertEqual(allocate.bytes, 4096)
        self.assertEqual(self.pool.resource_ledger_errors, 0)

    def test_cost_report_covers_recorded_events(self):
        batch = self.pool.begin_transfer_batch()
        batch.copy_to_device(self.lease, bytes(4096), length=4096)
        batch.submit()
        report = build_resource_cost_report(self.ledger)
        self.assertGreater(report["bytes_by_event_type"]["h2d"], 0)
        self.assertEqual(report["transfer_bytes"]["h2d"], 4096)

    def test_ledger_errors_do_not_break_allocator(self):
        class BrokenLedger:
            def record(self, event_type, **fields):
                raise RuntimeError("ledger down")

        pool = DevicePool(4096, backend=BytearrayDeviceBackend(), device="cpu-test",
                          alignment=1)
        pool.set_resource_ledger(BrokenLedger())
        buffer = pool.allocate(1024)
        self.assertIsNotNone(buffer)
        self.assertGreaterEqual(pool.resource_ledger_errors, 1)
        buffer.close()
        pool.close()


if __name__ == "__main__":
    unittest.main()
