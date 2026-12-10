import unittest
from time import monotonic_ns, sleep

import numpy as np

from memt_stack.matrix_memory import (
    BytearrayDeviceBackend,
    DevicePool,
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
    TransferBatch,
)
from memt_stack.matrix_memory.observability.resource_ledger import ResourceCostLedger
from memt_stack.matrix_memory.execution.page_output_executor import execute_page_output_plan
from memt_stack.matrix_memory.execution.page_output_plan import (
    BoundSource,
    PageOutputPlan,
    ReadRegion,
)


class _IdentityPolicy:
    def validate_output(self, descriptor):
        return None

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class ResourceLedgerIntegrationTests(unittest.TestCase):
    def descriptor(self):
        return MatrixDescriptor(
            "float32",
            (4, 4),
            (2, 2),
            LayoutDescriptor("c", (0, 1), 0),
        )

    def test_runtime_records_hbm_residency_transfer_commit_and_abort(self):
        ledger = ResourceCostLedger(run_id="runtime-integration")
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        with Runtime.open(
            device="cpu",
            budget=ResourceBudget(device_bytes=512),
            resource_ledger=ledger,
        ) as runtime:
            handle = runtime.create_matrix(self.descriptor(), source)
            handle.prefetch_device_page((0, 0))
            np.testing.assert_array_equal(
                handle.read_device_page((0, 0)),
                source[:2, :2],
            )

            with handle.begin_transaction() as transaction:
                transaction.overwrite(source + 1)
                result = transaction.commit()
                self.assertTrue(result.committed)

            with handle.begin_transaction() as transaction:
                transaction.overwrite(source + 2)
                transaction.rollback()

        events = ledger.events()
        event_types = {event.event_type for event in events}
        self.assertIn("allocate", event_types)
        self.assertIn("release", event_types)
        self.assertIn("h2d", event_types)
        self.assertIn("d2h", event_types)
        self.assertIn("commit", event_types)
        self.assertIn("abort", event_types)
        self.assertEqual(runtime.resource_ledger_errors, 0)
        self.assertEqual(runtime.device_pool.resource_ledger_errors, 0)
        summary = ledger.summary()
        self.assertEqual(summary["current_bytes_by_tier"]["hbm"], 0)
        self.assertEqual(summary["live_allocation_count"], 0)
        self.assertGreater(summary["occupancy_byte_ns"]["hbm"], 0)

    def test_transfer_batch_records_coalesced_h2d_bytes(self):
        ledger = ResourceCostLedger(run_id="transfer-batch")
        pool = DevicePool(
            128,
            backend=BytearrayDeviceBackend(),
            alignment=1,
        )
        pool.set_resource_ledger(ledger)
        buffer = pool.allocate(16, owner="transfer-batch-test")
        lease = buffer.lease(owner="transfer-batch-test")
        try:
            payload = bytearray(b"0123456789abcdef")
            batch = TransferBatch(pool)
            batch.copy_to_device(lease, payload, length=len(payload))
            batch.submit()
        finally:
            lease.close()
            buffer.close()
            pool.close()

        events = [
            event for event in ledger.events()
            if event.event_type == "h2d"
            and event.metadata.get("path") == "transfer_batch"
        ]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].bytes, 16)
        self.assertEqual(events[0].status, "completed")
        self.assertEqual(events[0].source_tier, "host")
        self.assertEqual(events[0].destination_tier, "hbm")

    def test_page_kernel_execution_records_host_execution_scope(self):
        ledger = ResourceCostLedger(run_id="kernel-integration")
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        with Runtime.open(
            device="cpu",
            budget=ResourceBudget(device_bytes=40),
            resource_ledger=ledger,
        ) as runtime:
            handle = runtime.create_matrix(self.descriptor(), source)
            with handle.begin_transaction() as transaction:
                plan = PageOutputPlan(
                    runtime,
                    (BoundSource(handle, transaction.base_snapshot),),
                    self.descriptor(),
                    _IdentityPolicy(),
                )

                def kernel(inputs, output, workspace, tile, stream):
                    np.copyto(output, inputs.pages[0] + 3)

                execute_page_output_plan(transaction, plan, kernel)
                transaction.commit()

        kernel_events = [
            event for event in ledger.events() if event.event_type == "kernel"
        ]
        self.assertEqual(len(kernel_events), 4)
        self.assertTrue(all(event.status == "completed" for event in kernel_events))
        self.assertTrue(
            all(event.metadata["timing_scope"] == "host_execution" for event in kernel_events)
        )
        self.assertEqual(len({event.transaction_id for event in kernel_events}), 1)

    def test_runtime_records_host_ssd_io_and_tier_samples(self):
        ledger = ResourceCostLedger(run_id="host-ssd-integration")
        source = np.arange(16, dtype=np.float32).reshape(4, 4)
        with Runtime.open(
            device="cpu",
            budget=ResourceBudget(device_bytes=256),
            resource_ledger=ledger,
        ) as runtime:
            handle = runtime.create_matrix(self.descriptor(), source)
            snapshot = handle.snapshot()
            try:
                with runtime._metadata_lock:
                    page_version = handle._resolve_page_version((0, 0), snapshot)
                runtime.page_store.read_page(page_version)
            finally:
                snapshot.close()
            first = runtime.sample_resource_usage()
            sleep(0.001)
            np.testing.assert_array_equal(handle.read(), source)
            second = runtime.sample_resource_usage()
            self.assertGreaterEqual(first["host_bytes"], 0)
            self.assertGreater(first["ssd_bytes"], 0)
            self.assertGreater(second["host_bytes"], 0)
            self.assertGreater(second["ssd_bytes"], 0)

        events = ledger.events()
        self.assertTrue(any(event.event_type == "ssd_write" for event in events))
        self.assertTrue(any(event.event_type == "ssd_read" for event in events))
        self.assertTrue(any(event.event_type == "allocate" and event.resource_tier == "host" for event in events))
        self.assertTrue(any(event.event_type == "release" and event.resource_tier == "host" for event in events))
        summary = ledger.summary()
        self.assertGreater(summary["sampled_occupancy_byte_ns"]["host"], 0)
        self.assertGreater(summary["sampled_occupancy_byte_ns"]["ssd"], 0)
        self.assertEqual(summary["current_bytes_by_tier"]["host"], 0)

    def test_ledger_failure_is_observational_and_does_not_break_runtime(self):
        class BrokenLedger:
            def record(self, event_type, **fields):
                raise RuntimeError("synthetic ledger failure")

        with Runtime.open(
            device="cpu",
            budget=ResourceBudget(device_bytes=128),
            resource_ledger=BrokenLedger(),
        ) as runtime:
            source = np.ones((4, 4), dtype=np.float32)
            handle = runtime.create_matrix(self.descriptor(), source)
            handle.prefetch_device_page((0, 0))
            np.testing.assert_array_equal(handle.read(), source)
            self.assertGreater(runtime.resource_ledger_errors, 0)
            self.assertGreater(runtime.device_pool.resource_ledger_errors, 0)


if __name__ == "__main__":
    unittest.main()
