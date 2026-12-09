"""Write/transfer ownership, retry, stale completion and safe cache removal."""

import unittest
from dataclasses import replace

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.transitions import (
    begin_transfer,
    begin_write,
    cancel_operation,
    complete_transfer,
    complete_write,
    drop_gpu_copy,
    fail_transfer,
    fail_write,
)
from memt_stack.inference.runtime.state.types import (
    OperationKind,
    PhysicalHostSlotLease,
    PhysicalSlotLease,
    ResidencyStatus,
    StateHandle,
)
from memt_stack.inference.runtime.state.versions import residency_status
from tests.inference.fixtures.state_version_fixtures import gpu_record, host_record


class WriteTransitionTests(unittest.TestCase):
    def test_success_advances_once_and_leaves_host_stale(self):
        record = gpu_record(host_slot=PhysicalHostSlotLease(4, 2), host_version=7)
        operation = begin_write(record)
        self.assertEqual(
            (record.content_version, record.gpu_version, record.host_version), (7, 7, 7)
        )
        with self.assertRaises(SessionError):
            begin_write(record)
        complete_write(record, operation)
        self.assertEqual(
            (record.content_version, record.gpu_version, record.host_version), (8, 8, 7)
        )
        self.assertEqual(residency_status(record), ResidencyStatus.GPU_DIRTY)
        with self.assertRaises(SessionError):
            complete_write(record, operation)
        self.assertEqual(record.content_version, 8)

    def test_failure_invalidates_gpu_and_blocks_all_normal_operations(self):
        record = gpu_record(host_slot=PhysicalHostSlotLease(4, 2), host_version=7)
        operation = begin_write(record)
        fail_write(record, operation)
        self.assertEqual(
            (record.content_version, record.gpu_version, record.host_version),
            (7, None, 7),
        )
        self.assertEqual(residency_status(record), ResidencyStatus.POISONED)
        for action in (
            lambda: begin_write(record),
            lambda: begin_transfer(record, OperationKind.H2D, record.gpu_slot),
            lambda: drop_gpu_copy(record),
        ):
            with self.assertRaises(SessionError):
                action()

    def test_cancel_before_launch_keeps_contents_but_never_reuses_operation_id(self):
        record = gpu_record()
        first = begin_write(record)
        cancel_operation(record, first)
        second = begin_write(record)
        self.assertGreater(second.sequence, first.sequence)
        with self.assertRaises(SessionError):
            complete_write(record, first)
        self.assertEqual(record.pending, second)
        complete_write(record, second, has_memory=False)
        self.assertEqual(record.gpu_version, 8)
        self.assertFalse(record.has_memory)

    def test_wrong_handle_generation_version_or_kind_does_not_mutate(self):
        record = gpu_record()
        operation = begin_write(record)
        for wrong in (
            replace(operation, handle=StateHandle(2)),
            replace(operation, gpu_slot=PhysicalSlotLease(2, 4)),
            replace(operation, content_version=6),
            replace(operation, kind=OperationKind.D2H),
        ):
            with self.subTest(wrong=wrong), self.assertRaises(SessionError):
                complete_write(record, wrong)
            self.assertEqual(record.pending, operation)
            self.assertEqual(record.content_version, 7)
        with self.assertRaises(ValueError):
            complete_write(record, operation, has_memory=1)
        complete_write(record, operation)


class TransferTransitionTests(unittest.TestCase):
    def test_both_directions_publish_only_after_confirmation(self):
        for record, kind, target in (
            (gpu_record(), OperationKind.D2H, PhysicalHostSlotLease(4, 2)),
            (host_record(), OperationKind.H2D, PhysicalSlotLease(2, 3)),
        ):
            operation = begin_transfer(record, kind, target)
            self.assertEqual(record.content_version, 7)
            self.assertIsNone(
                record.host_version if kind == OperationKind.D2H else record.gpu_version
            )
            with self.assertRaises(SessionError):
                drop_gpu_copy(record)
            complete_transfer(record, operation)
            self.assertEqual(
                (record.content_version, record.host_version, record.gpu_version),
                (7, 7, 7),
            )
            self.assertEqual(residency_status(record), ResidencyStatus.GPU_CLEAN)
            with self.assertRaises(SessionError):
                complete_transfer(record, operation)

    def test_failures_preserve_source_and_invalidate_existing_target(self):
        for kind in (OperationKind.H2D, OperationKind.D2H):
            record = gpu_record(host_slot=PhysicalHostSlotLease(4, 2), host_version=7)
            target = record.gpu_slot if kind == OperationKind.H2D else record.host_slot
            operation = begin_transfer(record, kind, target)
            fail_transfer(record, operation)
            self.assertEqual(record.content_version, 7)
            self.assertFalse(record.poisoned)
            self.assertIsNone(
                record.gpu_version if kind == OperationKind.H2D else record.host_version
            )
            self.assertEqual(
                record.host_version
                if kind == OperationKind.H2D
                else record.gpu_version,
                7,
            )
            self.assertEqual(
                record.gpu_slot if kind == OperationKind.H2D else record.host_slot,
                target,
            )
            retry = begin_transfer(record, kind, target)
            with self.assertRaises(SessionError):
                complete_transfer(record, operation)
            complete_transfer(record, retry)
            self.assertEqual(residency_status(record), ResidencyStatus.GPU_CLEAN)

    def test_failed_new_destination_is_retained_for_safe_cleanup(self):
        record = host_record()
        target = PhysicalSlotLease(1, 9)
        operation = begin_transfer(record, OperationKind.H2D, target)
        fail_transfer(record, operation)
        self.assertEqual(residency_status(record), ResidencyStatus.HOST_ONLY)
        self.assertEqual(drop_gpu_copy(record), target)
        self.assertIsNone(record.gpu_slot)

    def test_stale_source_wrong_target_kind_and_orphaning_are_rejected(self):
        record = gpu_record(host_slot=PhysicalHostSlotLease(4, 2), host_version=6)
        for kind, target in (
            (OperationKind.H2D, record.gpu_slot),
            (OperationKind.D2H, PhysicalSlotLease(0, 1)),
            (OperationKind.D2H, PhysicalHostSlotLease(0, 1)),
            (OperationKind.WRITE, record.gpu_slot),
            ("d2h", record.host_slot),
        ):
            with (
                self.subTest(kind=kind, target=target),
                self.assertRaises(SessionError),
            ):
                begin_transfer(record, kind, target)
            self.assertIsNone(record.pending)
            self.assertEqual(record.operation_sequence, 0)

    def test_drop_gpu_requires_latest_host_and_does_not_change_version(self):
        with self.assertRaises(SessionError):
            drop_gpu_copy(gpu_record())
        record = gpu_record(host_slot=PhysicalHostSlotLease(4, 2), host_version=6)
        with self.assertRaises(SessionError):
            drop_gpu_copy(record)
        record.host_version = 7
        lease = record.gpu_slot
        self.assertEqual(drop_gpu_copy(record), lease)
        self.assertEqual(record.content_version, 7)
        self.assertEqual(residency_status(record), ResidencyStatus.HOST_ONLY)

    def test_write_tokens_cannot_complete_or_fail_a_transfer(self):
        record = gpu_record()
        operation = begin_write(record)
        for action in (complete_transfer, fail_transfer):
            with self.assertRaises(SessionError):
                action(record, operation)
        cancel_operation(record, operation)
