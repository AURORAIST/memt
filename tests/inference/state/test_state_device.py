"""Physical GPU-pool lifecycle, exercised with CPU tensors."""

import unittest

import torch

from memt_stack.inference.protocol import (
    CapacityError,
    SessionError,
)
from memt_stack.inference.runtime.session.worker_sessions import WorkerSessions
from memt_stack.inference.runtime.state.types import PhysicalSlotLease
from tests.inference.fixtures.state_fixtures import pool


class DevicePoolTests(unittest.TestCase):
    def setUp(self):
        self.pool = pool()
        self.sessions = WorkerSessions(self.pool)
        self.states = self.sessions.states

    def test_pool_geometry_capacity_and_generation(self):
        self.assertEqual(self.pool.nbytes, 5 * 2 * 4 * 4)
        leases = [self.pool.take_slot() for _ in range(5)]
        self.assertEqual([v.slot_id for v in leases], list(range(5)))
        with self.assertRaises(CapacityError):
            self.pool.take_slot()
        for storage in self.pool.storage.values():
            storage[leases[2].slot_id].fill_(9)
        self.pool.return_slot(leases[2])
        with self.assertRaises(SessionError):
            self.pool.return_slot(leases[2])
        replacement = self.pool.take_slot()
        self.assertEqual(replacement.slot_id, leases[2].slot_id)
        self.assertEqual(replacement.generation, leases[2].generation + 1)
        for storage in self.pool.storage.values():
            self.assertEqual(torch.count_nonzero(storage[replacement.slot_id]), 0)
        for bad in (leases[2], PhysicalSlotLease(-1, 1), 2, PhysicalSlotLease(True, 1)):
            with self.subTest(lease=bad), self.assertRaises(SessionError):
                self.pool.validate_slot(bad)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA page allocator required")
class PagedDeviceTests(unittest.TestCase):
    def test_startup_warmup_uses_masked_pages_without_live_bundles(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from memt_stack.inference.models.common.hooks import MemoryHooks

        block = torch.nn.Linear(4, 4, device="cuda", dtype=torch.bfloat16)
        block.hidden_size, block.num_heads = 4, 2
        block.packed_query_pages = Mock()
        hooks = object.__new__(MemoryHooks)
        hooks.dp_attention = False
        hooks.blocks = {0: block}
        hooks.model = SimpleNamespace(
            memt_runtime=SimpleNamespace(pool=SimpleNamespace(state_layout="paged"))
        )
        with (
            patch("memt_stack.inference.runtime.features.enabled", return_value=True),
            patch(
                "memt_stack.inference.models.common.hooks._warmup_decode_batches",
                return_value=[2],
            ),
            patch(
                "memt_stack.inference.models.common.hooks._warmup_prefill_lengths",
                return_value=[3],
            ),
        ):
            hooks.warmup_memory(SimpleNamespace(server_args=SimpleNamespace(dp_size=1)))
        self.assertEqual(block.packed_query_pages.call_count, 2)
        for call in block.packed_query_pages.call_args_list:
            hidden, pages = call.args
            self.assertEqual(pages.shape, (len(call.kwargs["lengths"]), 2))
            self.assertEqual(hidden.device, pages.device)
            self.assertEqual(pages.dtype, torch.int64)
            self.assertEqual(torch.count_nonzero(pages), 0)

    def test_factory_selects_pages_and_checks_every_replica_version(self):
        from memt_stack.inference.runtime.config import RuntimeConfig
        from memt_stack.inference.runtime.server.factory import create_state_runtime

        runtime = create_state_runtime(
            {0: (1, 2, 8, 8)}, RuntimeConfig(state_layout="paged"), "cuda"
        )
        self.addCleanup(runtime.close)
        self.assertEqual(runtime.pool.state_layout, "paged")
        registry = runtime.worker_sessions.states
        handle = registry.create_empty()
        record = registry.resolve(handle)
        page = runtime.pool.bundles[record.gpu_slot.slot_id][0][1]
        bucket = runtime.pool.page_pools[page.geometry]
        bucket.versions[page.physical.slot_id] = 7
        with self.assertRaisesRegex(SessionError, "Page version"):
            registry.resolve(handle)
        bucket.versions[page.physical.slot_id] = record.gpu_version
        gauges = runtime.metrics_snapshot()["gauges"]
        self.assertEqual(gauges["memt_gpu_pages_total"], 6)
        self.assertEqual(gauges["memt_gpu_pages_free"], 4)
        self.assertEqual(gauges["memt_gpu_state_allocated_bytes"], runtime.pool.nbytes)
        registry.release(handle)

    def test_slabs_generation_pins_and_capacity_are_independent(self):
        from memt_stack.inference.runtime.state.capacity import plan_capacity
        from memt_stack.inference.runtime.state.paged import PagedStatePool

        shapes = {2: (1, 2, 3, 5), 7: (1, 1, 3, 5)}
        pool = PagedStatePool(
            shapes,
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1,
            device="cuda",
            page_slab_bytes=256,
        )
        leases = [pool.take_slot() for _ in range(3)]
        with self.assertRaises(CapacityError):
            pool.take_slot()
        pages = pool.bundles[leases[0].slot_id][2]
        bucket = pool.page_pools[pages[0].geometry]
        self.assertEqual(len(bucket.slabs), 12)
        self.assertIsNot(
            bucket.views[pages[0].physical.slot_id].untyped_storage(),
            bucket.views[pages[1].physical.slot_id].untyped_storage(),
        )
        owner = object()
        pool.pin_slot(leases[0], owner)
        with self.assertRaises(SessionError):
            bucket.release(pages[0])
        with self.assertRaises(SessionError):
            pool.return_slot(leases[0])
        pool.unpin_slot(leases[0], owner)
        pool.write_layer(leases[0].slot_id, 2, torch.ones(1, 2, 3, 5, device="cuda"))
        pool.return_slot(leases[0])
        fresh = pool.take_slot()
        self.assertGreater(fresh.generation, leases[0].generation)
        with self.assertRaises(SessionError):
            bucket.validate(pages[0])
        self.assertEqual(torch.count_nonzero(pool.read_layer(fresh.slot_id, 2)), 0)
        report = plan_capacity(
            shapes, sessions=2, inflight_commits=1, state_layout="paged"
        )
        self.assertEqual(report.gpu_bytes, pool.nbytes)
        self.assertEqual(report.gpu_pages, 12)
        for lease in (fresh, *leases[1:]):
            pool.return_slot(lease)
        self.assertEqual(bucket.slots.free_slots, bucket.capacity)

    def test_delegate_version_write_rejects_stale_slot_lease(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from memt_stack.inference.runtime.state.paged import PagedStatePool

        delegate = SimpleNamespace(
            bundle=lambda slot: {},
            create=lambda slot: None,
            drop=lambda slot: None,
            write=lambda slot, layer, value, owner=None: None,
            collect=lambda: None,
            set_version=Mock(),
        )
        pool = PagedStatePool(
            {0: (1, 1, 2, 2)},
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            gpu_slots=2,
            device="cuda",
            page_slab_bytes=256,
        )
        pool.install_matrix_delegate(delegate)
        old = pool.take_slot()
        pool.return_slot(old)
        current = pool.take_slot()
        self.assertEqual(current.slot_id, old.slot_id)
        self.assertGreater(current.generation, old.generation)
        pool.set_content_version(current, 0)
        delegate.set_version.reset_mock()
        with self.assertRaises(SessionError):
            pool.set_content_version(old, 7)
        delegate.set_version.assert_not_called()
        pool.set_content_version(current, 0)
        delegate.set_version.assert_called_once_with(current.slot_id, 0)
        pool.return_slot(current)

    def test_failed_page_reservation_rolls_back_every_allocated_page(self):
        from unittest.mock import patch

        from memt_stack.inference.runtime.state.paged import PagedStatePool

        pool = PagedStatePool(
            {0: (1, 2, 4, 4)},
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cuda",
        )
        bucket = next(iter(pool.page_pools.values()))
        original = bucket.take
        count = 0

        def take():
            nonlocal count
            count += 1
            if count == 2:
                raise CapacityError("injected page exhaustion")
            return original()

        with patch.object(bucket, "take", take), self.assertRaises(CapacityError):
            pool.take_slot()
        self.assertEqual(pool.free_slots, 2)
        self.assertEqual(bucket.slots.free_slots, bucket.capacity)
        self.assertFalse(pool.bundles)
