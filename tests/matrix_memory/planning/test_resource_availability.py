"""Resource observation against the actual CPU-backed allocator and residency."""

import unittest

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.device.pool import BytearrayDeviceBackend, DevicePool
from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
from memt_stack.matrix_memory.execution.compute_scope import ScratchLifetime, ScratchSpec
from memt_stack.matrix_memory.execution.page_output_plan import (
    BoundSource,
    PageOutputPlan,
    ReadRegion,
)
from memt_stack.matrix_memory.planning.batch.tile_scratch import TileScratch
from memt_stack.matrix_memory.planning.live.live_pages import execute_live_page_plan
from memt_stack.matrix_memory.planning.live.resource_availability import (
    ResourceObservation,
    observe_resources,
)


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


def matrix(rt, n=6, page=4):
    d = MatrixDescriptor("float32", (n,), (page,), LayoutDescriptor("c", (0,), 0))
    data = np.arange(n, dtype=np.float32)
    return rt.create_matrix(d, data), d, data


def plan(rt, h, snap, d):
    return PageOutputPlan(rt, (BoundSource(h, snap),), d, Identity())


def increment(inputs, out, workspace, tile, stream):
    np.add(inputs.pages[0], 1, out=out)


class ResourceAvailabilityTests(unittest.TestCase):
    def test_evictable_version_index_is_built_once_and_read_only(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            h, d, _ = matrix(rt, 6, 2)
            with h.lease_device_page((0,)):
                pass
            with h.snapshot() as snap:
                p = plan(rt, h, snap, d)
                observed = observe_resources(rt.device_residency)
                index = observed.evictable_by_version
                available = observed.available_versions
                self.assertTrue(index)
                self.assertIn(p.tile((0,)).input_pages[0].page_version_id, index)
                observed.obstruction(p.tile((0,)), d.dtype)
                observed.obstruction(p.tile((1,)), d.dtype)
                self.assertIs(observed.evictable_by_version, index)
                self.assertIs(observed.available_versions, available)
                with self.assertRaises(TypeError):
                    index["forbidden"] = (0, 1)

    def test_observation_copies_caller_supplied_indexes_before_freezing(self):
        supplied_index = {"v1": (8, 16)}
        supplied_versions = {"v1"}
        observation = ResourceObservation(
            alignment=1,
            reclaimable_ranges=((0, 8), (8, 16)),
            protected_bytes=0,
            protected_resident_bytes=0,
            residency_capacity_bytes=64,
            fixed_inputs=frozenset(),
            valid_versions=frozenset(),
            evictable_ranges=(),
            evictable_by_version=supplied_index,
            _available_versions=supplied_versions,
        )
        supplied_index["v1"] = (24, 16)
        supplied_versions.add("v2")
        self.assertEqual(observation.evictable_by_version["v1"], (8, 16))
        self.assertEqual(observation.available_versions, frozenset({"v1"}))
        with self.assertRaises(TypeError):
            observation.evictable_by_version["v2"] = (24, 16)

    def test_required_leased_page_is_not_double_charged(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=24)) as rt:
            h, d, data = matrix(rt, 4, 2)
            with (
                rt.device_pool.allocate(8),
                h.snapshot() as snap,
                h.lease_device_page((0,), snapshot=snap),
            ):
                p = plan(rt, h, snap, d)
                before = (rt.device_pool.stats(), rt.device_residency.stats())
                observed = observe_resources(rt.device_residency)
                self.assertEqual(observed.protected_bytes, 16)
                self.assertEqual(observed.available_bytes, 8)
                self.assertIsNone(observed.obstruction(p.tile((0,)), d.dtype))
                self.assertEqual(observed.obstruction(p.tile((1,)), d.dtype), "pool capacity")
                self.assertEqual((rt.device_pool.stats(), rt.device_residency.stats()), before)
            with h.begin_transaction() as tx:
                result = execute_live_page_plan(tx, plan(rt, h, tx.base_snapshot, d), increment)
                self.assertEqual(result.resource_blocked_candidates, 0)
                tx.commit()
            np.testing.assert_array_equal(h.read(), data + 1)

    def test_residency_limit_and_reusable_leased_input(self):
        budget = ResourceBudget(device_bytes=32)
        with DevicePool(32, backend=BytearrayDeviceBackend(), alignment=1) as pool:
            with Runtime(
                working_set_bytes=0, budget=budget, device_pool=pool, device_cache_bytes=8
            ) as rt:
                h, d, data = matrix(rt, 2, 2)
                other, _, _ = matrix(rt, 2, 2)
                with h.lease_device_page((0,)), other.snapshot() as snap:
                    observed = observe_resources(rt.device_residency)
                    self.assertEqual(
                        observed.obstruction(plan(rt, other, snap, d).tile((0,)), d.dtype),
                        "residency capacity",
                    )
                    with h.begin_transaction() as tx:
                        report = execute_live_page_plan(
                            tx, plan(rt, h, tx.base_snapshot, d), increment
                        )
                        self.assertEqual(report.observed_upload_bytes, 0)
                        tx.commit()
                    np.testing.assert_array_equal(h.read(), data + 1)

    def test_fragmentation_detected_even_when_total_bytes_fit(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=80)) as rt:
            h, d, _ = matrix(rt, 4, 4)
            buffers = [rt.device_pool.allocate(n) for n in (12, 8) * 4]
            try:
                for b in buffers[::2]:
                    b.close()
                with h.snapshot() as snap:
                    obs = observe_resources(rt.device_residency)
                    self.assertEqual(obs.available_bytes, 48)
                    self.assertEqual(
                        obs.obstruction(plan(rt, h, snap, d).tile((0,)), d.dtype),
                        "aligned joint allocation",
                    )
                # Release the adjacent block too, creating a 40-byte range
                # that can hold both simultaneous 16-byte allocations.
                buffers[1].close()
                buffers[3].close()
                with h.snapshot() as snap:
                    obs = observe_resources(rt.device_residency)
                    self.assertIsNone(obs.obstruction(plan(rt, h, snap, d).tile((0,)), d.dtype))
            finally:
                for b in buffers:
                    b.close()

    def test_blocked_hot_tile_not_dispatched_and_failure_rolls_back(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=40)) as rt:
            h, d, data = matrix(rt)
            order = []

            def kernel(inputs, out, workspace, tile, stream):
                order.append(tile.coordinate)
                increment(inputs, out, workspace, tile, stream)

            with rt.device_pool.allocate(16):
                with h.lease_device_page((0,)):
                    pass
                with h.begin_transaction() as tx:
                    with self.assertRaisesRegex(ResourceBudgetExceeded, "All ready Tiles blocked"):
                        execute_live_page_plan(tx, plan(rt, h, tx.base_snapshot, d), kernel)
                    with self.assertRaisesRegex(RuntimeError, "must roll back"):
                        tx.commit()
                self.assertEqual(order, [(1,)])
                np.testing.assert_array_equal(h.read(), data)
            with h.begin_transaction() as tx:
                result = execute_live_page_plan(tx, plan(rt, h, tx.base_snapshot, d), kernel)
                self.assertEqual(result.completed_tiles, 2)
                tx.commit()
            np.testing.assert_array_equal(h.read(), data + 1)

    def test_scratch_arena_included_in_observation(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=36)) as rt:
            h, d, data = matrix(rt, 2, 2)
            scratch = TileScratch(
                (ScratchSpec("s", "float32", (2,)),), (ScratchLifetime("s", 0, 0),)
            )
            called = []

            def kernel(inputs, out, workspace, tile, stream, scope):
                called.append(tile.coordinate)
                temp = scope.view("s")
                np.add(inputs.pages[0], 1, out=temp)
                out[:] = temp

            with rt.device_pool.allocate(16), h.begin_transaction() as tx:
                with self.assertRaisesRegex(ResourceBudgetExceeded, "pool capacity"):
                    execute_live_page_plan(
                        tx, plan(rt, h, tx.base_snapshot, d), kernel, scratch=scratch
                    )
                self.assertEqual(called, [])
            with h.begin_transaction() as tx:
                execute_live_page_plan(
                    tx, plan(rt, h, tx.base_snapshot, d), kernel, scratch=scratch
                )
                tx.commit()
            np.testing.assert_array_equal(h.read(), data + 1)
            self.assertIsNone(rt._compute_scope)


if __name__ == "__main__":
    unittest.main()
