"""Whole-working-set admission, LRU writeback and generation-safe GPU reuse."""

from unittest.mock import patch

import torch

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.residency.types import ResidencyNotReady, ResidencyRequest
from memt_stack.inference.runtime.state import transfer as transfer_module
from memt_stack.inference.runtime.state.staging import copy_through_staging
from memt_stack.inference.runtime.state.transfer_ticket import TransferError
from memt_stack.inference.runtime.state.types import ResidencyStatus
from memt_stack.inference.runtime.state.versions import residency_status
from tests.inference.fixtures.residency_cuda_fixtures import ResidencyCudaTestCase
from tests.inference.fixtures.residency_fixtures import ControlledCompletion


class ResidencyAdmissionTests(ResidencyCudaTestCase):
    def test_clean_lru_uses_no_writeback_and_keeps_logical_memory(self):
        first, second, third = [self.host_state(value) for value in (1, 2, 3)]
        for handle in (first, second, first):
            lease = self.manager.acquire([ResidencyRequest(handle)])
            self.release(lease)
        old = self.registry.inspect(second).gpu_slot
        with patch.object(
            self.manager.migration.engine,
            "submit_d2h",
            wraps=self.manager.migration.engine.submit_d2h,
        ) as writeback:
            lease = self.manager.acquire([ResidencyRequest(third)])
            writeback.assert_not_called()
        self.release(lease)
        self.assertEqual(
            residency_status(self.registry.inspect(second)), ResidencyStatus.HOST_ONLY
        )
        new = self.registry.inspect(third).gpu_slot
        self.assertEqual(new.slot_id, old.slot_id)
        self.assertGreater(new.generation, old.generation)
        with self.assertRaises(SessionError):
            self.gpu.validate_slot(old)
        self.assertEqual(len(self.registry.records), 3)
        for tensor in self.gpu.storage.values():
            self.assertTrue(torch.all(tensor[new.slot_id] == 3))

    def test_oversized_batch_is_rejected_before_loading_or_eviction(self):
        handles = [self.host_state(value) for value in (1, 2, 3)]
        with self.assertRaises(CapacityError):
            self.manager.acquire([ResidencyRequest(handle) for handle in handles])
        self.assertEqual(self.gpu.free_slots, self.gpu.capacity)
        self.assertFalse(self.manager.migration.pending)
        self.assertFalse(self.manager.pins._active)
        for handle in handles:
            self.assertIsNone(self.registry.inspect(handle).gpu_slot)

    def test_admission_waits_for_every_required_h2d_before_returning_bindings(self):
        first, second = self.host_state(4), self.host_state(8)
        self.assertIsNone(
            self.manager.try_acquire(
                [ResidencyRequest(second), ResidencyRequest(first)]
            )
        )
        self.assertFalse(self.manager.pins._active)
        lease = self.manager.acquire(
            [ResidencyRequest(second), ResidencyRequest(first)]
        )
        self.assertEqual([state.handle for state in lease.states], [second, first])
        for state, expected in zip(lease.states, (8, 4), strict=True):
            for tensor in self.gpu.storage.values():
                self.assertTrue(torch.all(tensor[state.physical.slot_id] == expected))
        self.release(lease)

    def test_partial_load_submission_keeps_dma_target_and_reclaims_unsubmitted_slot(
        self,
    ):
        first, second = self.host_state(4), self.host_state(8)
        engine = self.manager.migration.engine
        original = engine.submit_h2d

        def submit(record, *args, **kwargs):
            if record.handle == second:
                raise RuntimeError("second H2D rejected before submission")
            return original(record, *args, **kwargs)

        with patch.object(engine, "submit_h2d", side_effect=submit):
            with self.assertRaisesRegex(RuntimeError, "second H2D"):
                self.manager.acquire(
                    [ResidencyRequest(first), ResidencyRequest(second)]
                )
        self.assertEqual(self.gpu.free_slots, 1)
        self.assertIn(first, self.manager.migration.pending)
        self.assertNotIn(second, self.manager.migration.pending)
        self.assertFalse(self.manager.pins._active)
        self.assertIsNone(self.registry.inspect(second).gpu_slot)
        lease = self.manager.acquire(
            [ResidencyRequest(first), ResidencyRequest(second)]
        )
        for state, expected in zip(lease.states, (4, 8), strict=True):
            for tensor in self.gpu.storage.values():
                self.assertTrue(torch.all(tensor[state.physical.slot_id] == expected))
        self.release(lease)


class SingleSlotResidencyTests(ResidencyCudaTestCase):
    capacity = 1

    def test_dirty_victim_is_written_back_before_slot_reuse(self):
        first, second = self.gpu_state(5), self.host_state(7)
        lease = self.manager.acquire([ResidencyRequest(first, write=True)])
        operation = self.registry.begin_write(first, owner=lease.owner)
        for tensor in self.gpu.storage.values():
            tensor[lease.states[0].physical.slot_id].fill_(9)
        self.registry.mark_commit_applied(first, operation=operation)
        self.release(lease)
        lease = self.manager.acquire([ResidencyRequest(second)])
        self.release(lease)
        first_record = self.registry.inspect(first)
        self.assertEqual(residency_status(first_record), ResidencyStatus.HOST_ONLY)
        self.assertEqual(
            (first_record.content_version, first_record.host_version), (2, 2)
        )
        for tensor in self.host.storage.values():
            self.assertTrue(torch.all(tensor[first_record.host_slot.slot_id] == 9))
        restored = self.manager.acquire([ResidencyRequest(first)])
        for tensor in self.gpu.storage.values():
            self.assertTrue(torch.all(tensor[restored.states[0].physical.slot_id] == 9))
        self.release(restored)

    def test_active_and_unconfirmed_forward_pins_are_not_lru_victims(self):
        first, second = self.host_state(3), self.host_state(6)
        lease = self.manager.acquire([ResidencyRequest(first)])
        self.assertIsNone(self.manager.try_acquire([ResidencyRequest(second)]))
        with self.assertRaises(ResidencyNotReady):
            self.manager.acquire([ResidencyRequest(second)])
        completion = ControlledCompletion()
        self.manager.release(lease, completion)
        self.assertIsNone(self.manager.try_acquire([ResidencyRequest(second)]))
        self.assertIsNotNone(self.registry.inspect(first).gpu_slot)
        completion.ready = True
        admitted = self.manager.acquire([ResidencyRequest(second)])
        self.release(admitted)

    def test_graph_pin_prevents_eviction_until_explicit_release(self):
        first, second = self.host_state(3), self.host_state(6)
        lease = self.manager.acquire([ResidencyRequest(first)], graph=True)
        self.assertIsNone(self.manager.try_acquire([ResidencyRequest(second)]))
        self.manager.cancel(lease)  # No graph or GPU use was launched by this test.
        admitted = self.manager.acquire([ResidencyRequest(second)])
        self.release(admitted)

    def test_pending_writer_is_not_an_eviction_candidate(self):
        first, second = self.gpu_state(2), self.host_state(4)
        operation = self.registry.begin_write(first)
        self.assertIsNone(self.manager.try_acquire([ResidencyRequest(second)]))
        self.assertFalse(self.manager.migration.pending)
        self.registry.cancel_write(first, operation)
        lease = self.manager.acquire([ResidencyRequest(second)])
        self.release(lease)

    def test_failed_writeback_preserves_latest_gpu_and_can_be_retried(self):
        first, second = self.gpu_state(13), self.host_state(4)
        staged = []

        def fail_second(destination, source, staging, *, to_host):
            staged.append(to_host)
            if len(staged) == 2:
                raise RuntimeError("injected residency writeback failure")
            return copy_through_staging(destination, source, staging, to_host=to_host)

        with patch.object(transfer_module, "copy_through_staging", new=fail_second):
            with self.assertRaises(TransferError):
                self.manager.acquire([ResidencyRequest(second)])
        self.assertGreaterEqual(len(staged), 2)
        record = self.registry.inspect(first)
        self.assertEqual(record.gpu_version, record.content_version)
        self.assertIsNone(record.host_version)
        self.assertIsNotNone(record.gpu_slot)
        self.assertIsNone(self.registry.inspect(second).gpu_slot)
        admitted = self.manager.acquire([ResidencyRequest(second)])
        self.release(admitted)

    def test_failed_gpu_reclamation_retains_allocation_and_latest_host(self):
        first, second = self.host_state(1), self.host_state(2)
        lease = self.manager.acquire([ResidencyRequest(first)])
        self.release(lease)
        self.manager.pins.drain()
        old = self.registry.inspect(first).gpu_slot
        with patch.object(
            self.gpu, "zero_slot", side_effect=RuntimeError("GPU reclamation failed")
        ):
            with self.assertRaises(RuntimeError):
                self.manager.acquire([ResidencyRequest(second)])
        record = self.registry.inspect(first)
        self.assertEqual(record.gpu_slot, old)
        self.assertIsNone(record.gpu_version)
        self.assertEqual(record.host_version, record.content_version)
        self.gpu.validate_slot(old)
        admitted = self.manager.acquire([ResidencyRequest(second)])
        self.release(admitted)
