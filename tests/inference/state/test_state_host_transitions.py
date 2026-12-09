"""Host writes advance only their own confirmed copy and reject cross-kind tokens."""

import unittest
from dataclasses import replace

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.host_transitions import (
    begin_host_write,
    complete_host_write,
    fail_host_write,
)
from memt_stack.inference.runtime.state.transitions import complete_write
from memt_stack.inference.runtime.state.types import (
    PhysicalHostSlotLease,
    PhysicalSlotLease,
    StateHandle,
    StateRecord,
)


class HostWriteTransitionTests(unittest.TestCase):
    def record(self):
        return StateRecord(
            StateHandle(1),
            gpu_slot=PhysicalSlotLease(0, 1),
            gpu_version=5,
            host_slot=PhysicalHostSlotLease(2, 1),
            host_version=4,
            content_version=5,
            has_memory=True,
        )

    def test_host_write_advances_once_and_leaves_gpu_stale(self):
        record = self.record()
        operation = begin_host_write(record)
        with self.assertRaises(SessionError):
            complete_write(record, operation)
        with self.assertRaises(SessionError):
            complete_host_write(
                record, replace(operation, sequence=99), has_memory=True
            )
        self.assertEqual(record.content_version, 5)
        complete_host_write(record, operation, has_memory=False)
        self.assertEqual(
            (record.content_version, record.host_version, record.gpu_version), (6, 6, 5)
        )
        self.assertFalse(record.has_memory)
        with self.assertRaises(SessionError):
            complete_host_write(record, operation, has_memory=False)

    def test_failed_host_write_never_certifies_a_partially_written_payload(self):
        record = self.record()
        operation = begin_host_write(record)
        fail_host_write(record, operation)
        self.assertIsNone(record.host_version)
        self.assertEqual((record.content_version, record.gpu_version), (5, 5))
        self.assertTrue(record.poisoned)
        self.assertIsNone(record.pending)
