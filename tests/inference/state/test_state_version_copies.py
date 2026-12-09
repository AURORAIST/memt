"""Real pinned copies confirm version transitions; failed targets stay invalid."""

from unittest.mock import patch

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state import copy as copy_module
from memt_stack.inference.runtime.state.copy import copy_device_to_host, copy_host_to_device
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.staging import copy_through_staging as staged_copy
from memt_stack.inference.runtime.state.transitions import (
    begin_transfer,
    begin_write,
    complete_transfer,
    complete_write,
    drop_gpu_copy,
    fail_transfer,
)
from memt_stack.inference.runtime.state.types import (
    OperationKind,
    ResidencyStatus,
    StateHandle,
    StateRecord,
)
from memt_stack.inference.runtime.state.versions import residency_status
from tests.inference.fixtures.state_fixtures import Compute, batch
from tests.inference.fixtures.state_host_fixtures import SHAPES, PinnedHardwareTestCase, host_pool


class VersionedCopyTests(PinnedHardwareTestCase):
    def test_copy_confirmations_and_failed_dirty_writeback(self):
        gpu = StatePool(
            SHAPES,
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cuda",
        )
        gpu_lease = gpu.take_slot()
        host = host_pool(1)
        host_lease = host.take_slot()
        record = StateRecord(StateHandle(0), gpu_slot=gpu_lease, gpu_version=0)
        operation = begin_transfer(record, OperationKind.D2H, host_lease)
        copy_device_to_host(gpu, gpu_lease, host, host_lease)
        self.assertIsNone(record.host_version)
        complete_transfer(record, operation)
        self.assertEqual(residency_status(record), ResidencyStatus.GPU_CLEAN)
        operation = begin_write(record)
        for tensor in gpu.storage.values():
            tensor[gpu_lease.slot_id].fill_(3)
        complete_write(record, operation)
        self.assertEqual(
            (record.content_version, record.gpu_version, record.host_version), (1, 1, 0)
        )
        operation = begin_transfer(record, OperationKind.D2H, host_lease)
        staged = []

        def fail_second(destination, source, staging, *, to_host):
            staged.append(to_host)
            if len(staged) == 2:
                raise RuntimeError("writeback failed")
            return staged_copy(destination, source, staging, to_host=to_host)

        with patch.object(copy_module, "copy_through_staging", new=fail_second):
            with self.assertRaises(RuntimeError):
                copy_device_to_host(gpu, gpu_lease, host, host_lease)
        self.assertEqual(len(staged), 2)
        fail_transfer(record, operation)
        self.assertEqual(residency_status(record), ResidencyStatus.GPU_DIRTY)
        self.assertIsNone(record.host_version)
        with self.assertRaises(SessionError):
            drop_gpu_copy(record)
        gpu.validate_slot(gpu_lease)
        host.validate_slot(host_lease)
        retry = begin_transfer(record, OperationKind.D2H, host_lease)
        copy_device_to_host(gpu, gpu_lease, host, host_lease)
        complete_transfer(record, retry)
        detached = drop_gpu_copy(record)
        gpu.return_slot(detached)
        fresh = gpu.take_slot()
        self.assertGreater(fresh.generation, detached.generation)
        operation = begin_transfer(record, OperationKind.H2D, fresh)
        copy_host_to_device(host, host_lease, gpu, fresh)
        complete_transfer(record, operation)
        for layer in SHAPES:
            self.assertTrue(torch.all(gpu.storage[layer][fresh.slot_id] == 3))
        self.assertEqual(
            (record.content_version, record.gpu_version, record.host_version), (1, 1, 1)
        )
        gpu.return_slot(fresh)
        host.return_slot(host_lease)

    def test_actual_gpu_partial_forward_can_be_aborted_without_changing_published(self):
        from memt_stack.inference.runtime.state.paged import PagedStatePool

        gpu = PagedStatePool(
            {2: (1, 1, 2, 2), 5: (1, 1, 2, 2)},
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cuda",
        )
        runtime = MemoryRuntime(gpu)
        sessions = runtime.worker_sessions
        sessions.create("a")
        sessions.states.materialize(sessions.sessions["a"])
        published = sessions.states.resolve(sessions.sessions["a"]).physical
        sessions.begin("a", "t")
        candidate = sessions.transactions["a"].candidate
        rid = "memt|a|commit:1|c"
        sessions.prepare(rid, "t")
        runtime.begin(batch([rid]))
        runtime.run_layer(
            2,
            torch.ones(1, 2, device="cuda"),
            torch.empty(1, 2, device="cuda"),
            Compute(),
        )
        runtime.finish(False)
        # The existing control fence remains the production reclamation boundary.
        torch.cuda.synchronize()
        runtime.residency.poll()
        record = sessions.states.inspect(candidate)
        self.assertTrue(record.poisoned)
        self.assertTrue(torch.all(gpu.read_layer(record.gpu_slot.slot_id, 2) == 0))
        for layer in gpu.storage:
            self.assertEqual(torch.count_nonzero(gpu.read_layer(published.slot_id, layer)), 0)
        sessions.abort("a", "t")
        sessions.reset("a", close=True)
        self.assertEqual(gpu.free_slots, gpu.capacity)
