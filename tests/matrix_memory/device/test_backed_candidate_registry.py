"""R7.1/2 resource ownership, without enabling transaction adoption."""

import unittest
from unittest.mock import patch

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.device.residency import _BackedCandidateKey
from memt_stack.matrix_memory.errors import DeviceBufferReleased, DeviceOutOfMemory, DevicePoolBusy
from memt_stack.matrix_memory.execution.page_output_plan import (
    BoundSource,
    PageOutputPlan,
    ReadRegion,
)
from memt_stack.matrix_memory.planning.live.resource_availability import observe_resources


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class BackedCandidateRegistryTests(unittest.TestCase):
    def setUp(self):
        self.rt = Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64))
        self.addCleanup(self.rt.close, wait=True)
        self.manager = self.rt.device_residency
        self.pool = self.rt.device_pool

    def retain(self, coordinate, size=16, tx="tx", revision=1):
        key = _BackedCandidateKey(tx, (coordinate,), revision)
        buffer = self.manager.allocate_workspace_buffer(size)
        buffer.write(bytes([coordinate + 1]) * size)
        self.assertTrue(self.manager._try_retain_backed(key, buffer))
        return key, buffer

    def test_transfer_preserves_allocation_and_invalidates_producer_handle(self):
        key, old = self.retain(0)
        record = self.manager._backed_candidates[key]
        self.assertEqual(
            (record.buffer.allocation_id, record.buffer.generation),
            (old.allocation_id, old.generation),
        )
        self.assertEqual(record.buffer.read(), bytes([1]) * 16)
        self.assertEqual(self.pool.stats().total_allocations, 1)
        self.assertEqual(self.manager.stats().resident_bytes, 0)
        self.assertEqual(self.manager.stats().retained_candidate_bytes, 16)
        self.assertEqual(self.rt._metadata_entry_count(), 1)
        with self.assertRaises(DeviceBufferReleased):
            old.read()
        with self.assertRaises(DeviceBufferReleased):
            self.pool.release(old)
        old.close()
        self.assertEqual(self.pool.stats().allocated_bytes, 16)
        self.assertTrue(self.manager._discard_backed_candidate(key))
        self.assertFalse(self.manager._discard_backed_candidate(key))
        self.assertEqual(self.pool.stats().allocated_bytes, 0)
        self.assertEqual(self.rt._metadata_entry_count(), 0)

    def test_rejects_active_lease_foreign_buffer_duplicate_coordinate(self):
        key = _BackedCandidateKey("tx", (0,), 1)
        with self.pool.allocate(8) as buffer:
            with buffer.lease():
                self.assertFalse(self.manager._try_retain_backed(key, buffer))
            self.assertFalse(buffer.closed)
        self.assertFalse(self.manager._try_retain_backed(key, buffer))
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=16)) as other:
            with other.device_pool.allocate(8) as foreign:
                self.assertFalse(self.manager._try_retain_backed(key, foreign))
                self.assertFalse(foreign.closed)
        self.retain(0)
        with self.pool.allocate(8) as duplicate:
            self.assertFalse(
                self.manager._try_retain_backed(_BackedCandidateKey("tx", (0,), 2), duplicate)
            )
            self.assertFalse(duplicate.closed)

    def test_reclaim_oldest_before_published_replica(self):
        descriptor = MatrixDescriptor("float32", (8,), (4,), LayoutDescriptor("c", (0,), 0))
        handle = self.rt.create_matrix(descriptor, np.arange(8, dtype=np.float32))
        with handle.lease_device_page((0,)) as lease:
            version = lease.page_version_id
        first, _ = self.retain(0, 32)
        second, _ = self.retain(1)
        with self.manager.allocate_workspace_buffer(32):
            self.assertNotIn(first, self.manager._backed_candidates)
            self.assertIn(second, self.manager._backed_candidates)
            self.assertIsNotNone(self.manager.get_replica(version))
            self.assertEqual(self.manager.stats().reclaimed_candidate_count, 1)
            self.assertEqual(self.manager.stats().reclaimed_candidate_bytes, 32)
            self.assertEqual(self.pool.stats().allocated_bytes, 64)
        self.manager._discard_transaction_candidates("tx")
        self.assertEqual(self.pool.stats().allocated_bytes, 16)

    def test_observation_and_actual_upload_workspace_agree(self):
        descriptor = MatrixDescriptor("float32", (8,), (4,), LayoutDescriptor("c", (0,), 0))
        handle = self.rt.create_matrix(descriptor, np.arange(8, dtype=np.float32))
        self.retain(0, 48)
        with handle.snapshot() as snap:
            plan = PageOutputPlan(self.rt, (BoundSource(handle, snap),), descriptor, Identity())
            observation = observe_resources(self.manager)
            self.assertEqual(observation.available_bytes, 64)
            self.assertEqual(observation.available_versions, frozenset())
            self.assertEqual(self.manager.stats().retained_candidate_bytes, 48)
            self.assertIsNone(observation.obstruction(plan.tile((0,)), descriptor.dtype))
            with handle.lease_device_page((0,), snapshot=snap) as lease:
                with self.manager.allocate_workspace_buffer(16):
                    np.testing.assert_array_equal(lease.view(), np.arange(4, dtype=np.float32))
                    self.assertEqual(self.manager.stats().retained_candidate_bytes, 0)
        self.assertEqual(self.manager.stats().upload_bytes, 16)

    def test_cleanup_failure_remains_owned_and_is_not_observed_as_free(self):
        key, _ = self.retain(0, 64)
        buffer = self.manager._backed_candidates[key].buffer
        with patch.object(buffer, "close", side_effect=OSError("injected close failure")):
            with self.assertRaisesRegex(OSError, "injected"):
                self.manager._discard_backed_candidate(key)
            self.assertEqual(observe_resources(self.manager).available_bytes, 0)
            self.assertEqual(self.manager.stats().retained_candidate_bytes, 0)
            self.assertEqual(self.manager.stats().candidate_cleanup_pending_bytes, 64)
            with self.assertRaises(DeviceOutOfMemory):
                self.manager.allocate_workspace_buffer(16)
        self.assertTrue(self.manager._discard_backed_candidate(key, wait=True))
        self.assertEqual(self.pool.stats().allocated_bytes, 0)

    def test_cleanup_with_outstanding_lease_is_retryable(self):
        key, _ = self.retain(0, 64)
        # Deliberately violate private registry contract to exercise fail-closed behavior.
        buffer = self.manager._backed_candidates[key].buffer
        lease = buffer.lease()
        try:
            self.assertEqual(observe_resources(self.manager).available_bytes, 0)
            with self.assertRaises(DevicePoolBusy):
                self.manager._discard_backed_candidate(key)
            self.assertIn(key, self.manager._backed_candidates)
        finally:
            lease.close(wait=True)
        self.assertEqual(self.manager.stats().candidate_cleanup_pending_count, 1)
        self.assertEqual(self.manager.stats().candidate_cleanup_pending_bytes, 0)
        self.assertEqual(self.pool.stats().allocated_bytes, 0)
        self.assertTrue(self.manager._discard_backed_candidate(key, wait=True))
        self.assertEqual(self.pool.stats().allocated_bytes, 0)

    def test_transaction_discard_is_scoped(self):
        self.retain(0, tx="a")
        self.retain(0, tx="b")
        self.manager._discard_transaction_candidates("a")
        self.assertEqual(self.manager.stats().retained_candidate_count, 1)
        self.assertEqual(self.pool.stats().allocated_bytes, 16)
        self.manager._discard_transaction_candidates("b")
        self.assertEqual(self.pool.stats().allocated_bytes, 0)

    def test_manager_close_releases_retained_outputs(self):
        self.retain(0)
        self.manager.close(wait=True)
        self.assertEqual(self.pool.stats().allocated_bytes, 0)
        self.assertEqual(self.manager.stats().retained_candidate_count, 0)
