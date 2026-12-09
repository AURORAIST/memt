"""Equivalent resident and Host-backed logical states for kernel comparison.

Host records are seeded explicitly: service allocation and session lifecycle
remain a separate integration stage.
"""

import torch

from memt_stack.inference.runtime.residency.manager import MemoryResidencyManager
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.geometry import state_bytes_per_session
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig
from memt_stack.inference.runtime.state.paged import PagedStatePool
from memt_stack.inference.runtime.state.registry import StateRegistry
from memt_stack.inference.runtime.state.types import StateHandle, StateRecord


class ResidencyFixture:
    def __init__(self, shapes, *, dynamic, state_layout="contiguous"):
        pool_class = PagedStatePool if state_layout == "paged" else StatePool
        self.gpu = pool_class(
            shapes,
            max_sessions_per_rank=3,
            max_inflight_commits_per_rank=1,
            gpu_slots=2 if dynamic else 3,
            device="cuda",
        )
        self.host = (
            HostStatePool(
                shapes, config=HostPoolConfig(3, 3 * state_bytes_per_session(shapes))
            )
            if dynamic
            else None
        )
        self.registry = StateRegistry(self.gpu)
        self.manager = MemoryResidencyManager(self.registry, host_pool=self.host)
        self.handles = []
        rng = torch.Generator().manual_seed(73)
        for index in range(3):
            if dynamic:
                physical = self.host.take_slot()
                handle = StateHandle(index)
                self.registry.records[handle] = StateRecord(
                    handle, host_slot=physical, host_version=0, has_memory=True
                )
                self.registry._next_state_id = index + 1
                pool = self.host
            else:
                handle = self.registry.create_empty()
                record = self.registry.inspect(handle)
                record.has_memory = True
                physical = record.gpu_slot
                pool = self.gpu
            for layer, shape in shapes.items():
                pool.write_layer(
                    physical.slot_id, layer, torch.randn(shape, generator=rng) * 0.01
                )
            self.handles.append(handle)

    def close(self):
        self.manager.close()
        torch.cuda.current_stream().synchronize()
        for record in self.registry.records.values():
            if record.gpu_slot is not None:
                self.gpu.return_slot(record.gpu_slot)
            if record.host_slot is not None:
                self.host.return_slot(record.host_slot)
        self.registry.records.clear()
