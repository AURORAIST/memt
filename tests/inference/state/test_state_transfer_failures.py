"""Partial submissions, failed fences and stale completion cannot release DMA owners."""

from unittest.mock import patch

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.transfer_ticket import (
    QUARANTINED_TICKETS,
    TransferError,
    TransferStatus,
)
from memt_stack.inference.runtime.state.types import PhysicalSlotLease, ResidencyStatus
from memt_stack.inference.runtime.state.versions import residency_status
from tests.inference.fixtures.state_host_fixtures import SHAPES
from tests.inference.fixtures.state_transfer_fixtures import TransferTestCase


class BrokenQuery:
    def __init__(self, event):
        self.event = event

    def query(self):
        raise RuntimeError("injected event query failure")


class TransferFailureTests(TransferTestCase):
    def test_ticket_allocation_failure_cancels_before_any_payload_copy(self):
        record = self.host_record()
        with patch(
            "memt_stack.inference.runtime.state.transfer.TransferTicket",
            side_effect=MemoryError("injected ticket allocation failure"),
        ):
            with self.assertRaises(MemoryError):
                self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        self.assertIsNone(record.pending)
        self.assertIsNone(record.gpu_slot)
        self.assertEqual(self.engine.active_transfers, 0)
        self.host.validate_access(self.host_lease)
        self.gpu.validate_access(self.gpu_lease)
        retry = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        self.engine.wait(retry)
        self.assertEqual(residency_status(record), ResidencyStatus.GPU_CLEAN)

    def test_interrupted_partial_submission_is_not_published_as_success(self):
        record = self.host_record()
        original = torch.Tensor.copy_

        def interrupt_second(tensor, source, **kwargs):
            if tensor.shape == SHAPES[7]:
                raise KeyboardInterrupt("injected submit interruption")
            return original(tensor, source, **kwargs)

        with patch.object(torch.Tensor, "copy_", new=interrupt_second):
            with self.assertRaises(KeyboardInterrupt):
                self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        ticket = next(iter(self.engine._pending.values()))
        self.assertIsInstance(ticket.error, KeyboardInterrupt)
        with self.assertRaises(TransferError):
            self.engine.wait(ticket)
        self.assertEqual(ticket.status, TransferStatus.FAILED)
        self.assertIsNone(record.gpu_version)
        self.assertEqual(record.host_version, 0)
        self.gpu.validate_access(self.gpu_lease)

    def fail_copy(self):
        original = torch.Tensor.copy_

        def copy(tensor, source, **kwargs):
            self.assertTrue(kwargs["non_blocking"])
            if tensor.shape == SHAPES[7]:
                raise RuntimeError("injected second layer submission failure")
            return original(tensor, source, **kwargs)

        return patch.object(torch.Tensor, "copy_", new=copy)

    def test_partial_h2d_failure_is_fenced_then_invalidated_and_retryable(self):
        record = self.host_record()
        with self.fail_copy():
            ticket = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        self.assertEqual(residency_status(record), ResidencyStatus.H2D_PENDING)
        self.assertEqual(ticket.status, TransferStatus.SUBMITTED)
        with self.assertRaises(SessionError):
            self.gpu.return_slot(self.gpu_lease)
        with self.assertRaises(TransferError):
            self.engine.wait(ticket)
        self.assertEqual(ticket.status, TransferStatus.FAILED)
        self.assertEqual(residency_status(record), ResidencyStatus.HOST_ONLY)
        self.assertEqual(record.host_version, 0)
        self.assertIsNone(record.gpu_version)
        self.gpu.validate_access(self.gpu_lease)
        self.host.validate_access(self.host_lease)
        with self.assertRaises(TransferError):
            self.engine.wait(ticket)
        retry = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        self.engine.wait(retry)
        self.assertEqual(residency_status(record), ResidencyStatus.GPU_CLEAN)

    def test_partial_d2h_failure_preserves_latest_gpu_copy(self):
        record = self.gpu_record()
        for tensor in self.gpu.storage.values():
            tensor[0].fill_(13)
        with self.fail_copy():
            ticket = self.engine.submit_d2h(
                record, self.gpu, self.host, self.host_lease
            )
        with self.assertRaises(TransferError):
            self.engine.wait(ticket)
        self.assertEqual(residency_status(record), ResidencyStatus.GPU_DIRTY)
        self.assertEqual(record.gpu_version, 0)
        self.assertIsNone(record.host_version)
        for tensor in self.gpu.storage.values():
            self.assertTrue(torch.all(tensor[0] == 13))
        retry = self.engine.submit_d2h(record, self.gpu, self.host, self.host_lease)
        self.engine.wait(retry)
        for tensor in self.host.storage.values():
            self.assertTrue(torch.all(tensor[0] == 13))

    def test_failed_fence_uses_a_stream_drain_without_publishing_success(self):
        record = self.host_record()
        with patch(
            "memt_stack.inference.runtime.state.transfer_completion._record_event",
            side_effect=RuntimeError("injected fence failure"),
        ):
            ticket = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        self.assertTrue(ticket.drained)
        self.assertIsNone(ticket.event)
        with self.assertRaises(TransferError):
            self.engine.wait(ticket)
        self.assertEqual(residency_status(record), ResidencyStatus.HOST_ONLY)
        self.gpu.validate_access(self.gpu_lease)

    def test_unproven_completion_retains_buffers_and_guards_until_drained(self):
        record = self.host_record()
        ticket = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        ticket.event = BrokenQuery(ticket.event)
        with self.assertRaises(TransferError):
            self.engine.poll(ticket)
        self.assertEqual(ticket.status, TransferStatus.QUARANTINED)
        self.assertIn(id(ticket), QUARANTINED_TICKETS)
        with patch.object(
            ticket.stream,
            "synchronize",
            side_effect=RuntimeError("injected drain failure"),
        ):
            with self.assertRaises(TransferError):
                self.engine.wait(ticket)
        self.assertIsNotNone(record.pending)
        for action in (
            lambda: self.host.return_slot(self.host_lease),
            lambda: self.gpu.return_slot(self.gpu_lease),
        ):
            with self.assertRaises(SessionError):
                action()
        with self.assertRaises(TransferError):
            self.engine.wait(ticket)
        self.assertEqual(ticket.status, TransferStatus.FAILED)
        self.assertNotIn(id(ticket), QUARANTINED_TICKETS)
        self.host.validate_access(self.host_lease)
        self.gpu.validate_access(self.gpu_lease)

    def test_stale_generation_cannot_publish_or_reuse_a_protected_slot(self):
        record = self.host_record()
        ticket = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        self.gpu._slots._allocated[self.gpu_lease.slot_id] += 1
        try:
            with self.assertRaises(TransferError):
                self.engine.wait(ticket)
            self.assertEqual(ticket.status, TransferStatus.QUARANTINED)
            self.assertIsNone(record.gpu_version)
            self.assertIsNotNone(record.pending)
            forged = PhysicalSlotLease(
                self.gpu_lease.slot_id, self.gpu_lease.generation + 1
            )
            with self.assertRaises(SessionError):
                self.gpu.return_slot(forged)
        finally:
            self.gpu._slots._allocated[self.gpu_lease.slot_id] = (
                self.gpu_lease.generation
            )
        with self.assertRaises(TransferError):
            self.engine.wait(ticket)
        self.assertNotIn(id(ticket), QUARANTINED_TICKETS)

    def test_close_drains_other_tickets_when_one_submission_fails(self):
        record = self.host_record()
        with self.fail_copy():
            failed = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        other_host = self.host.take_slot()
        other_gpu = self.gpu.take_slot()
        other = self.host_record(1)
        other.host_slot = other_host
        good = self.engine.submit_h2d(other, self.host, self.gpu, other_gpu)
        with self.assertRaises(TransferError):
            self.engine.close()
        self.assertEqual(failed.status, TransferStatus.FAILED)
        self.assertEqual(good.status, TransferStatus.COMPLETED)
        self.assertEqual(self.engine.active_transfers, 0)


class PagedTransferFailureTests(TransferTestCase):
    def setUp(self):
        super().setUp()
        from memt_stack.inference.runtime.state.paged import PagedStatePool

        self.gpu = PagedStatePool(
            SHAPES,
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cuda",
            page_slab_bytes=256,
        )
        self.gpu_lease = self.gpu.take_slot()

    def test_partial_page_h2d_retains_source_and_invalidates_target(self):
        record = self.host_record()
        original = torch.Tensor.copy_
        calls = 0

        def fail_second(tensor, source, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected page DMA failure")
            return original(tensor, source, **kwargs)

        with patch.object(torch.Tensor, "copy_", fail_second):
            ticket = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        with self.assertRaises(TransferError):
            self.engine.wait(ticket)
        self.assertEqual(record.host_version, record.content_version)
        self.assertIsNone(record.gpu_version)
        self.gpu.validate_access(self.gpu_lease)
        for pages in self.gpu.bundles[self.gpu_lease.slot_id].values():
            for page in pages:
                self.assertIsNone(
                    self.gpu.page_pools[page.geometry].versions[page.physical.slot_id]
                )
        retry = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        self.engine.wait(retry)
        self.gpu.validate_content_version(self.gpu_lease, record.content_version)
        for layer in self.gpu.storage:
            torch.testing.assert_close(
                self.gpu.read_layer(self.gpu_lease.slot_id, layer).cpu(),
                self.host.read_layer(self.host_lease.slot_id, layer),
                rtol=0,
                atol=0,
            )

    def test_unconfirmed_event_keeps_every_page_guarded(self):
        record = self.host_record()
        ticket = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        ticket.event = BrokenQuery(ticket.event)
        with self.assertRaises(TransferError):
            self.engine.poll(ticket)
        for pages in self.gpu.bundles[self.gpu_lease.slot_id].values():
            for page in pages:
                with self.assertRaises(SessionError):
                    self.gpu.page_pools[page.geometry].release(page)
        with self.assertRaises(TransferError):
            self.engine.wait(ticket)
        self.gpu.validate_access(self.gpu_lease)
