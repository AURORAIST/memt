"""Production Host-backed runtime and complete forwards on real pinned/CUDA pools."""

import torch

from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state.paged import PagedStatePool
from tests.inference.fixtures.state_fixtures import Compute, batch
from tests.inference.fixtures.state_host_fixtures import PinnedHardwareTestCase, host_pool

SHAPES = {2: (1, 1, 2, 2), 5: (1, 1, 2, 2)}


class HostLifecycleTestCase(PinnedHardwareTestCase):
    def setUp(self):
        self.host = host_pool(6, SHAPES)
        self.gpu = PagedStatePool(
            SHAPES,
            max_sessions_per_rank=4,
            max_inflight_commits_per_rank=2,
            gpu_slots=2,
            device="cuda",
        )
        self.runtime = MemoryRuntime(self.gpu, host_pool=self.host)
        self.sessions = self.runtime.worker_sessions
        self.registry = self.sessions.states
        self.counter = 0
        self.addCleanup(lambda: self.runtime.close())

    def create(self, name, value=0):
        self.sessions.create(name)
        handle = self.sessions.sessions[name]
        if value:
            self.registry.materialize(handle)
            record = self.registry.resolve(handle)
            operation = self.registry.begin_import(handle)
            for tensor in self.host.storage.values():
                tensor[record.host_slot.slot_id].fill_(value)
            self.registry.mark_imported(handle, has_memory=True, operation=operation)
        return handle

    def forward(self, names, *, commit=False):
        self.counter += 1
        rids = [
            f"memt|{name}|{'commit:1' if commit else 'query'}|{self.counter}"
            for name in names
        ]
        for name, rid in zip(names, rids, strict=True):
            transaction = self.sessions.transactions[name].id if commit else None
            self.sessions.prepare(rid, transaction)
        self.runtime.begin(batch(rids))
        outputs = {}
        try:
            for layer in SHAPES:
                output = torch.empty(len(names), 2, device="cuda")
                self.runtime.run_layer(
                    layer, torch.ones_like(output), output, Compute()
                )
                outputs[layer] = output.cpu()
            self.runtime.finish(True)
        except BaseException:
            if self.runtime.plan is not None:
                self.runtime.finish(False)
            raise
        self.runtime.residency.drain()
        for name in names:
            self.sessions.fence(name)
        return outputs
