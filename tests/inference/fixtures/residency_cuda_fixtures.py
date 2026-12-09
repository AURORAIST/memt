"""Pre-existing host records stand in for the subsequent session-lifecycle integration."""

import torch

from memt_stack.inference.runtime.residency.manager import MemoryResidencyManager
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.registry import StateRegistry
from memt_stack.inference.runtime.state.types import StateHandle, StateRecord
from tests.inference.fixtures.state_host_fixtures import SHAPES, PinnedHardwareTestCase, host_pool


class ResidencyCudaTestCase(PinnedHardwareTestCase):
    capacity = 2

    def setUp(self):
        self.gpu = StatePool(
            SHAPES,
            max_sessions_per_rank=5,
            max_inflight_commits_per_rank=2,
            gpu_slots=self.capacity,
            device="cuda",
        )
        self.host = host_pool(7)
        self.registry = StateRegistry(self.gpu)
        self.manager = MemoryResidencyManager(self.registry, host_pool=self.host)
        self.addCleanup(self.cleanup_states)

    def host_state(self, value):
        physical = self.host.take_slot()
        for tensor in self.host.storage.values():
            tensor[physical.slot_id].fill_(value)
        handle = StateHandle(self.registry._next_state_id)
        self.registry._next_state_id += 1
        self.registry.records[handle] = StateRecord(
            handle, host_slot=physical, host_version=0, has_memory=True
        )
        return handle

    def gpu_state(self, value):
        handle = self.registry.create_empty()
        physical = self.registry.resolve(handle).physical
        for tensor in self.gpu.storage.values():
            tensor[physical.slot_id].fill_(value)
        self.registry.mark_imported(handle, has_memory=True)
        return handle

    def release(self, lease):
        event = torch.cuda.Event()
        event.record()
        self.manager.release(lease, event)

    def cleanup_states(self):
        self.manager.close()
        torch.cuda.current_stream().synchronize()
        for record in self.registry.records.values():
            if record.gpu_slot is not None:
                self.gpu.return_slot(record.gpu_slot)
            if record.host_slot is not None:
                self.host.return_slot(record.host_slot)
        self.registry.records.clear()
