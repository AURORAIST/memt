"""Async H2D/D2H publication, stream ordering and buffer ownership."""

import gc
import weakref

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.copy import copy_host_to_host
from memt_stack.inference.runtime.state.registry import StateRegistry
from memt_stack.inference.runtime.state.transfer import StateTransferEngine
from memt_stack.inference.runtime.state.transfer_ticket import TransferStatus
from memt_stack.inference.runtime.state.transitions import (
    begin_write,
    complete_write,
    drop_gpu_copy,
)
from memt_stack.inference.runtime.state.types import ResidencyStatus, StateHandle, StateRecord
from memt_stack.inference.runtime.state.versions import residency_status
from tests.inference.fixtures.state_transfer_fixtures import TransferTestCase


class AsyncTransferTests(TransferTestCase):
    def test_h2d_versions_publish_only_when_polled_or_waited(self):
        record = self.host_record()
        ticket = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        self.assertEqual(residency_status(record), ResidencyStatus.H2D_PENDING)
        self.assertIsNone(record.gpu_version)
        self.assertEqual(self.engine.active_transfers, 1)
        for action in (
            lambda: self.gpu.return_slot(self.gpu_lease),
            lambda: self.host.return_slot(self.host_lease),
            lambda: self.gpu.zero_slot(self.gpu_lease),
            lambda: self.host.zero_slot(self.host_lease),
            lambda: self.gpu.copy_slot(self.gpu_lease, self.gpu_lease),
            lambda: copy_host_to_host(
                self.host, self.host_lease, self.host, self.host_lease
            ),
        ):
            with self.assertRaises(SessionError):
                action()
        self.assertTrue(self.engine.wait(ticket))
        self.assertEqual(residency_status(record), ResidencyStatus.GPU_CLEAN)
        self.assertEqual(self.engine.active_transfers, 0)
        for layer, tensor in self.gpu.storage.items():
            torch.testing.assert_close(
                tensor[0].cpu(), self.host.storage[layer][0], rtol=0, atol=0
            )
        self.assertTrue(self.engine.poll(ticket))
        self.assertTrue(self.engine.wait(ticket))
        self.assertEqual(record.operation_sequence, 1)
        self.gpu.validate_access(self.gpu_lease)
        self.host.validate_access(self.host_lease)

    def test_d2h_waits_for_a_writer_on_another_stream(self):
        record = self.gpu_record()
        producer = torch.cuda.Stream()
        producer.wait_stream(torch.cuda.current_stream())
        operation = begin_write(record)
        ready = torch.cuda.Event()
        with torch.cuda.stream(producer):
            torch.cuda._sleep(1_000_000)
            for layer, tensor in self.gpu.storage.items():
                tensor[0].fill_(layer + 13)
            ready.record()
        complete_write(record, operation)
        ticket = self.engine.submit_d2h(
            record, self.gpu, self.host, self.host_lease, wait_events=(ready,)
        )
        self.assertIsNone(record.host_version)
        self.engine.wait(ticket)
        self.assertEqual(
            (record.content_version, record.host_version, record.gpu_version), (1, 1, 1)
        )
        for layer, tensor in self.host.storage.items():
            self.assertTrue(torch.all(tensor[0] == layer + 13))

    def test_h2d_establishes_consumer_stream_dependency(self):
        consumer = torch.cuda.Stream()
        record = self.host_record()
        ticket = self.engine.submit_h2d(
            record, self.host, self.gpu, self.gpu_lease, consumer_stream=consumer
        )
        with torch.cuda.stream(consumer):
            observed = {
                layer: tensor[0].clone() for layer, tensor in self.gpu.storage.items()
            }
        consumer.synchronize()
        for layer in observed:
            torch.testing.assert_close(
                observed[layer].cpu(), self.host.storage[layer][0], rtol=0, atol=0
            )
        self.assertIsNone(record.gpu_version)
        self.assertTrue(self.engine.poll(ticket))

    def test_old_completed_ticket_cannot_publish_a_reused_gpu_slot(self):
        record = self.gpu_record()
        first = self.engine.submit_d2h(record, self.gpu, self.host, self.host_lease)
        self.engine.wait(first)
        old = drop_gpu_copy(record)
        self.gpu.return_slot(old)
        fresh = self.gpu.take_slot()
        self.assertGreater(fresh.generation, old.generation)
        second = self.engine.submit_h2d(record, self.host, self.gpu, fresh)
        operation = record.pending
        self.assertTrue(self.engine.poll(first))
        self.assertEqual(record.pending, operation)
        self.engine.wait(second)
        self.assertEqual(record.physical, fresh)

    def test_close_drains_multiple_disjoint_transfers(self):
        first_record = self.host_record()
        other_host = self.host.take_slot()
        other_gpu = self.gpu.take_slot()
        second_record = StateRecord(
            StateHandle(1), host_slot=other_host, host_version=0
        )
        first = self.engine.submit_h2d(
            first_record, self.host, self.gpu, self.gpu_lease
        )
        second = self.engine.submit_h2d(second_record, self.host, self.gpu, other_gpu)
        self.assertEqual(self.engine.active_transfers, 2)
        self.engine.close()
        self.assertEqual(first.status, TransferStatus.COMPLETED)
        self.assertEqual(second.status, TransferStatus.COMPLETED)
        self.assertEqual(self.engine.active_transfers, 0)
        self.engine.close()
        with self.assertRaises(SessionError):
            self.engine.submit_h2d(first_record, self.host, self.gpu, self.gpu_lease)

    def test_ticket_must_be_finalized_by_its_own_engine(self):
        record = self.host_record()
        ticket = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        with StateTransferEngine() as other:
            with self.assertRaises(SessionError):
                other.poll(ticket)
        self.engine.wait(ticket)

    def test_engine_retains_pools_even_if_caller_drops_ticket_and_pool(self):
        record = self.host_record()
        reference = weakref.ref(self.host)
        ticket = self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        del ticket
        del self.host
        gc.collect()
        self.assertIsNotNone(reference())
        self.engine.close()
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(residency_status(record), ResidencyStatus.GPU_CLEAN)

    def test_engine_finalizer_drains_instead_of_abandoning_dma(self):
        record = self.host_record()
        engine = StateTransferEngine()
        reference = weakref.ref(engine)
        ticket = engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        del engine
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(ticket.status, TransferStatus.COMPLETED)
        self.gpu.validate_access(self.gpu_lease)
        self.host.validate_access(self.host_lease)

    def test_rejected_submit_does_not_leak_guards_or_pending_metadata(self):
        record = self.host_record()
        record.content_version = 1
        with self.assertRaises(SessionError):
            self.engine.submit_h2d(record, self.host, self.gpu, self.gpu_lease)
        self.assertIsNone(record.pending)
        self.assertEqual(record.operation_sequence, 0)
        self.gpu.validate_access(self.gpu_lease)
        self.host.validate_access(self.host_lease)
        with self.assertRaises(ValueError):
            self.engine.submit_h2d(
                self.host_record(),
                self.host,
                self.gpu,
                self.gpu_lease,
                wait_events=(torch.cuda.Event(),),
            )

    def test_registry_cannot_bypass_a_physical_transfer_guard(self):
        registry = StateRegistry(self.gpu)
        handle = registry.create_empty()
        lease = registry.resolve(handle).physical
        # A low-level transfer descriptor must protect its physical allocation
        # even from an unrelated code path holding the same GPU lease.
        descriptor = StateRecord(StateHandle(99), gpu_slot=lease, gpu_version=0)
        ticket = self.engine.submit_d2h(
            descriptor, self.gpu, self.host, self.host_lease
        )
        with self.assertRaises(SessionError):
            registry.resolve(handle)
        with self.assertRaises(SessionError):
            registry.begin_write(handle)
        registry.inspect(handle)
        self.engine.wait(ticket)
        registry.release(handle)
