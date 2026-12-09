"""Derived residency and copy-version invariants, without GPU requirements."""

import subprocess
import sys
import unittest
from dataclasses import replace

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.transitions import (
    begin_transfer,
    begin_write,
    fail_write,
)
from memt_stack.inference.runtime.state.types import (
    OperationKind,
    PhysicalHostSlotLease,
    PhysicalSlotLease,
    ResidencyStatus,
    StateHandle,
    StateRecord,
)
from memt_stack.inference.runtime.state.versions import (
    require_gpu,
    residency_status,
    validate_record,
)
from tests.inference.fixtures.state_version_fixtures import gpu_record, host_record


class StateVersionTests(unittest.TestCase):
    def test_stable_states_are_derived_without_a_second_status_field(self):
        for record, expected in (
            (StateRecord(StateHandle(0)), ResidencyStatus.EMPTY),
            (gpu_record(), ResidencyStatus.GPU_ONLY),
            (host_record(), ResidencyStatus.HOST_ONLY),
            (
                gpu_record(host_slot=PhysicalHostSlotLease(4, 2), host_version=7),
                ResidencyStatus.GPU_CLEAN,
            ),
            (
                gpu_record(host_slot=PhysicalHostSlotLease(4, 2), host_version=6),
                ResidencyStatus.GPU_DIRTY,
            ),
            (
                gpu_record(host_slot=PhysicalHostSlotLease(4, 2)),
                ResidencyStatus.GPU_DIRTY,
            ),
            (
                host_record(gpu_slot=PhysicalSlotLease(2, 3), gpu_version=6),
                ResidencyStatus.HOST_ONLY,
            ),
            (host_record(gpu_slot=PhysicalSlotLease(2, 3)), ResidencyStatus.HOST_ONLY),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(residency_status(record), expected)

    def test_invalid_versions_and_leases_are_rejected(self):
        for fields in (
            dict(content_version=-1),
            dict(content_version=True),
            dict(gpu_version=8),
            dict(gpu_version=-1),
            dict(gpu_version=True),
            dict(gpu_slot=None),
            dict(gpu_version=6),
            dict(host_version=7),
            dict(has_memory=1),
            dict(operation_sequence=-1),
            dict(poisoned=1),
            dict(gpu_slot=PhysicalHostSlotLease(2, 3)),
            dict(gpu_slot=PhysicalSlotLease(-1, 3)),
            dict(gpu_slot=PhysicalSlotLease(2, 0)),
        ):
            with self.subTest(fields=fields), self.assertRaises(SessionError):
                validate_record(gpu_record(**fields))
        with self.assertRaises(SessionError):
            validate_record(StateRecord(StateHandle(0), has_memory=True))

    def test_physical_compatibility_access_requires_latest_idle_gpu(self):
        record = gpu_record()
        self.assertEqual(record.physical, record.gpu_slot)
        for unavailable in (
            host_record(),
            host_record(gpu_slot=record.gpu_slot, gpu_version=6),
            gpu_record(poisoned=True),
        ):
            with self.assertRaises(SessionError):
                _ = unavailable.physical
            with self.assertRaises(SessionError):
                require_gpu(unavailable)
        begin_write(record)
        with self.assertRaises(SessionError):
            _ = record.physical

    def test_pending_and_poisoned_statuses(self):
        record = gpu_record()
        operation = begin_write(record)
        self.assertEqual(residency_status(record), ResidencyStatus.GPU_WRITE_PENDING)
        fail_write(record, operation)
        self.assertEqual(residency_status(record), ResidencyStatus.POISONED)
        for record, kind, target, expected in (
            (
                gpu_record(),
                OperationKind.D2H,
                PhysicalHostSlotLease(1, 1),
                ResidencyStatus.D2H_PENDING,
            ),
            (
                host_record(),
                OperationKind.H2D,
                PhysicalSlotLease(1, 1),
                ResidencyStatus.H2D_PENDING,
            ),
        ):
            begin_transfer(record, kind, target)
            self.assertEqual(residency_status(record), expected)

    def test_tampered_pending_metadata_is_rejected(self):
        for fields in (
            dict(kind="unknown"),
            dict(sequence=True),
            dict(content_version=8),
            dict(gpu_slot=PhysicalSlotLease(2, 4)),
            dict(target=PhysicalHostSlotLease(1, 1)),
        ):
            record = gpu_record()
            operation = begin_write(record)
            record.pending = replace(operation, **fields)
            with self.subTest(fields=fields), self.assertRaises(SessionError):
                residency_status(record)

    def test_pure_modules_do_not_import_torch_or_sglang(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import memt_stack.inference.runtime.state.versions
import memt_stack.inference.runtime.state.transitions
import sys
assert 'torch' not in sys.modules
assert 'sglang' not in sys.modules
""",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
