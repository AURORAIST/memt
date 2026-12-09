"""The state package facade must resolve to the canonical responsibility modules."""

import subprocess
import sys
import unittest

from memt_stack.inference.runtime import state
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.geometry import state_bytes_per_session
from memt_stack.inference.runtime.state.registry import StateRegistry
from memt_stack.inference.runtime.state.types import PhysicalSlotLease, StateHandle, StateRecord


class StateCompatibilityTests(unittest.TestCase):
    def test_legacy_exports_are_identical(self):
        for name, expected in (
            ("StatePool", StatePool),
            ("StateRegistry", StateRegistry),
            ("PhysicalSlotLease", PhysicalSlotLease),
            ("StateHandle", StateHandle),
            ("StateRecord", StateRecord),
            ("state_bytes_per_session", state_bytes_per_session),
        ):
            self.assertIs(getattr(state, name), expected)

    def test_imports_do_not_initialize_cuda_or_import_sglang(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import importlib, sys, torch
for name in ('state.types', 'state.geometry', 'state.slots', 'state.device',
             'state.registry', 'state.host_budget', 'state.host', 'state.copy',
             'state.slot_guards', 'state.transfer_ticket', 'state.transfer_completion',
             'state.transfer', 'state', 'residency.config', 'state.storage',
             'state.reclamation', 'state.host_transitions', 'state.snapshot',
             'server.shutdown', 'server.factory'):
    importlib.import_module('memt_stack.inference.runtime.' + name)
assert not torch.cuda.is_initialized()
assert 'sglang' not in sys.modules
""",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
