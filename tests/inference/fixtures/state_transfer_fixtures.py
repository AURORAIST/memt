"""Real CUDA/pinned pools shared by asynchronous transfer tests."""

import torch

from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.transfer import StateTransferEngine
from memt_stack.inference.runtime.state.types import StateHandle, StateRecord
from tests.inference.fixtures.state_host_fixtures import SHAPES, PinnedHardwareTestCase, host_pool


class TransferTestCase(PinnedHardwareTestCase):
    def setUp(self):
        self.host = host_pool(2)
        self.gpu = StatePool(
            SHAPES,
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cuda",
        )
        self.host_lease = self.host.take_slot()
        self.gpu_lease = self.gpu.take_slot()
        self.engine = StateTransferEngine()
        self.addCleanup(self.engine.close)
        for layer, tensor in self.host.storage.items():
            tensor[self.host_lease.slot_id].copy_(
                torch.arange(tensor[0].numel()).reshape(tensor[0].shape) / (layer + 1)
            )

    def host_record(self, handle=0):
        return StateRecord(
            StateHandle(handle),
            host_slot=self.host_lease,
            host_version=0,
            has_memory=True,
        )

    def gpu_record(self, handle=0):
        return StateRecord(
            StateHandle(handle), gpu_slot=self.gpu_lease, gpu_version=0, has_memory=True
        )
