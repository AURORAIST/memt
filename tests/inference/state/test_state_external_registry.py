"""External state lifecycle; no GPU residency or model execution."""

import unittest

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.residency.manager import MemoryResidencyManager
from memt_stack.inference.runtime.state.registry import StateRegistry
from memt_stack.inference.runtime.state.types import OperationKind, ResidencyStatus
from memt_stack.inference.runtime.state.versions import residency_status
from tests.inference.state.test_state_external_storage import FakeExternalBackend, make_pool


class ExternalRegistryTests(unittest.TestCase):
    def setUp(self):
        self.pool = make_pool()
        self.backend = FakeExternalBackend()
        self.pool.install_external_backend(self.backend)
        self.registry = StateRegistry(self.pool)

    def test_clone_reset_and_release(self):
        registry = self.registry
        source = registry.create_empty()
        record = registry.resolve(source)
        self.assertIsNone(record.gpu_slot)
        self.assertIsNone(record.host_slot)
        self.assertEqual(residency_status(record), ResidencyStatus.EXTERNAL)
        with self.assertRaises(SessionError):
            _ = record.physical
        operation = registry.begin_write(source)
        self.assertEqual(operation.kind, OperationKind.EXTERNAL_WRITE)
        self.pool.write_layer(record.external_slot.slot_id, 0, torch.ones(1, 2, 3, 4))
        registry.mark_commit_applied(source, operation=operation)
        clone = registry.clone(source)
        copied = registry.resolve(clone)
        self.assertEqual(copied.external_version, 1)
        torch.testing.assert_close(
            self.backend.objects[copied.external_slot.slot_id][0],
            torch.ones(1, 2, 3, 4),
        )
        registry.reset(clone)
        self.assertEqual(copied.external_version, 2)
        self.assertFalse(copied.has_memory)
        self.assertEqual(
            torch.count_nonzero(self.backend.objects[copied.external_slot.slot_id][0]).item(), 0
        )
        self.assertEqual(
            torch.count_nonzero(self.backend.objects[record.external_slot.slot_id][0]).item(), 24
        )
        registry.release(clone)
        registry.release(source)
        self.assertEqual(self.pool.free_slots, self.pool.capacity)

    def test_candidate_confirmation_and_stale_token(self):
        registry = self.registry
        handle = registry.create_destination(4)
        registry.materialize_destination(handle)
        record = registry.inspect(handle)
        self.assertIsNone(record.external_version)
        self.assertEqual(residency_status(record), ResidencyStatus.DESTINATION)
        op = registry.begin_write(handle)
        self.assertEqual(
            residency_status(registry.inspect(handle)), ResidencyStatus.EXTERNAL_WRITE_PENDING
        )
        registry.cancel_write(handle, op)
        with self.assertRaises(SessionError):
            registry.mark_commit_applied(handle, operation=op)
        op = registry.begin_write(handle)
        registry.mark_commit_applied(handle, operation=op)
        self.assertEqual(record.external_version, 5)
        self.assertFalse(record.destination)
        registry.release(handle)

    def test_failed_confirmation_is_poisoned_and_reclaimable(self):
        registry = self.registry
        handle = registry.create_empty()
        op = registry.begin_write(handle)
        self.backend.set_version.side_effect = RuntimeError("confirmation failed")
        with self.assertRaisesRegex(RuntimeError, "confirmation failed"):
            registry.mark_commit_applied(handle, operation=op)
        record = registry.inspect(handle)
        self.assertTrue(record.poisoned)
        self.assertIsNone(record.pending)
        with self.assertRaises(SessionError):
            registry.resolve(handle)
        registry.release(handle)
        self.assertEqual(self.pool.free_slots, self.pool.capacity)

    def test_retirement_waits_for_logical_pin(self):
        registry = self.registry
        handle = registry.create_empty()
        lease = registry.resolve(handle).external_slot
        owner = object()
        self.pool.pin_slot(lease, owner)
        registry.reclaimer.retire(handle)
        self.assertIn(handle, registry.records)
        self.pool.unpin_slot(lease, owner)
        registry.reclaimer.poll(raise_errors=True)
        self.assertNotIn(handle, registry.records)

    def test_native_residency_rejects_external_pool(self):
        with self.assertRaisesRegex(ValueError, "backend admission"):
            MemoryResidencyManager(self.registry)


if __name__ == "__main__":
    unittest.main()
