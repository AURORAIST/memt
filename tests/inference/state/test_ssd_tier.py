"""SSD-backed host tier: mapped state files hold the payload outside DRAM."""

import tempfile
import unittest
from pathlib import Path

import torch

from memt_stack.inference.protocol import CapacityError
from memt_stack.inference.runtime.config import RuntimeConfig
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig

SHAPES = {2: (1, 2, 3, 5), 7: (1, 1, 2, 7)}


def pool_config(directory, capacity=2):
    return HostPoolConfig(
        capacity,
        capacity * 2 * (2 * 3 * 5 + 2 * 7) * 4,
        reserve_bytes=0,
        staging_bytes=0,
        backing_path=directory,
    )


class SsdBackedHostPoolTests(unittest.TestCase):
    def test_state_files_hold_the_declared_capacity(self):
        with tempfile.TemporaryDirectory() as directory:
            pool = HostStatePool(SHAPES, config=pool_config(directory))
            for layer, shape in SHAPES.items():
                path = Path(directory) / f"layer-{layer}.state"
                self.assertTrue(path.exists())
                self.assertEqual(
                    path.stat().st_size, 2 * torch.tensor(shape).prod().item() * 4
                )
                self.assertFalse(pool.storage[layer].is_pinned())
            self.assertFalse(pool.storage[2].is_contiguous() is False)

    def test_payload_lives_in_the_file_not_only_in_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            pool = HostStatePool(SHAPES, config=pool_config(directory))
            lease = pool.take_slot()
            payload = torch.arange(30, dtype=torch.float32).reshape(1, 2, 3, 5)
            pool.storage[2][lease.slot_id] = payload
            pool.storage[7][lease.slot_id] = -1.0
            # Reopen the mapping read-only: the bytes were written through the file.
            for layer, shape in SHAPES.items():
                path = Path(directory) / f"layer-{layer}.state"
                numel = 2 * torch.tensor(shape).prod().item()
                view = torch.from_file(str(path), shared=False, size=numel).view(
                    2, *shape
                )
                torch.testing.assert_close(
                    view[lease.slot_id],
                    pool.storage[layer][lease.slot_id],
                )
            pool.return_slot(lease)
            self.assertEqual(pool.free_slots, 2)

    def test_returning_a_slot_zeroes_the_file_region(self):
        with tempfile.TemporaryDirectory() as directory:
            pool = HostStatePool(SHAPES, config=pool_config(directory))
            lease = pool.take_slot()
            pool.storage[2][lease.slot_id] = 3.0
            pool.return_slot(lease)
            path = Path(directory) / "layer-2.state"
            view = torch.from_file(str(path), shared=False, size=2 * 30).view(
                2, 1, 2, 3, 5
            )
            self.assertTrue(torch.all(view[lease.slot_id] == 0))

    def test_a_fresh_run_does_not_inherit_a_stale_file(self):
        with tempfile.TemporaryDirectory() as directory:
            first = HostStatePool(SHAPES, config=pool_config(directory))
            lease = first.take_slot()
            first.storage[2][lease.slot_id] = 5.0
            del first
            second = HostStatePool(SHAPES, config=pool_config(directory))
            self.assertTrue(torch.all(second.storage[2] == 0))

    def test_second_pool_cannot_truncate_an_active_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            first = HostStatePool(SHAPES, config=pool_config(directory))
            lease = first.take_slot()
            first.storage[2][lease.slot_id].fill_(7)
            with self.assertRaisesRegex(CapacityError, "already in use"):
                HostStatePool(SHAPES, config=pool_config(directory))
            self.assertTrue(torch.all(first.storage[2][lease.slot_id] == 7))

    def test_backing_preflight_uses_disk_space(self):
        with tempfile.TemporaryDirectory() as directory:
            config = HostPoolConfig(
                2,
                1 << 30,
                reserve_bytes=1 << 62,
                staging_bytes=0,
                backing_path=directory,
            )
            with self.assertRaises(CapacityError):
                HostStatePool(SHAPES, config=config)


class SsdBackingConfigTests(unittest.TestCase):
    def test_backing_requires_a_host_pool(self):
        with self.assertRaises(ValueError):
            RuntimeConfig(host_state_backing="/var/tmp/memt")

    def test_backing_round_trips_through_the_runtime_config(self):
        config = RuntimeConfig.from_hf_config(
            {
                "memt_runtime": {
                    "max_sessions_per_rank": 1,
                    "max_inflight_commits_per_rank": 1,
                    "min_kv_tokens": 1,
                    "gpu_state_slots": 2,
                    "host_state_capacity": 4,
                    "host_state_max_bytes": 1 << 20,
                    "host_state_backing": "/var/tmp/memt",
                }
            }
        )
        self.assertEqual(config.host_state_backing, "/var/tmp/memt")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_runtime_gauges_report_the_backing(self):
        with tempfile.TemporaryDirectory() as directory:
            from memt_stack.inference.runtime.execution.executor import MemoryRuntime

            host = HostStatePool(SHAPES, config=pool_config(directory))
            from memt_stack.inference.runtime.state.paged import PagedStatePool

            pool = PagedStatePool(
                SHAPES,
                max_sessions_per_rank=1,
                max_inflight_commits_per_rank=1,
                device="cuda",
            )
            runtime = MemoryRuntime(pool, host_pool=host)
            snapshot = runtime.metrics_snapshot()
            self.assertEqual(snapshot["gauges"]["memt_host_ssd_backed"], 1)
            self.assertEqual(snapshot["gauges"]["memt_host_bytes_total"], host.nbytes)


if __name__ == "__main__":
    unittest.main()
