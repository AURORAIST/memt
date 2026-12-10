"""R3 live ready selection uses actual residency on the CPU device backend."""

import unittest

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
from memt_stack.matrix_memory.execution.page_output_plan import (
    BoundSource,
    PageOutputPlan,
    ReadRegion,
)
from memt_stack.matrix_memory.planning.live.live_pages import execute_live_page_plan


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class LivePageTests(unittest.TestCase):
    def test_warm_page_selected_before_cold_and_snapshot_stays_immutable(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            h = rt.create_matrix(d, np.arange(8, dtype=np.float32))
            with h.snapshot() as old, h.begin_transaction() as tx:
                with h.lease_device_page((2,), snapshot=tx.base_snapshot):
                    pass
                plan = PageOutputPlan(rt, (BoundSource(h, tx.base_snapshot),), d, Identity())
                order = []

                def kernel(inputs, out, workspace, tile, stream):
                    order.append(tile.coordinate)
                    np.add(inputs.pages[0], 1, out=out)

                report = execute_live_page_plan(tx, plan, kernel, ready_window=3)
                self.assertEqual(order[0], (2,))
                self.assertEqual(report.completed_tiles, 4)
                self.assertEqual(report.max_ready_tiles, 3)
                np.testing.assert_array_equal(h.read(), np.arange(8))
                tx.commit()
                np.testing.assert_array_equal(h.read(snapshot=old), np.arange(8))
                np.testing.assert_array_equal(h.read(), np.arange(8) + 1)

    def test_scans_past_blocked_ready_window_and_retries_deferred_tiles(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=80)) as rt:
            descriptor = MatrixDescriptor(
                "float32", (10,), (4,), LayoutDescriptor("r35-deferred", (0,), 0)
            )
            data = np.arange(10, dtype=np.float32)
            handle = rt.create_matrix(descriptor, data)
            external = {"buffer": rt.device_pool.allocate(56)}
            try:
                with handle.lease_device_page((0,)):
                    pass
                with handle.begin_transaction() as tx:
                    plan = PageOutputPlan(
                        rt,
                        (BoundSource(handle, tx.base_snapshot),),
                        descriptor,
                        Identity(),
                    )
                    order = []

                    def kernel(inputs, out, workspace, tile, stream):
                        order.append(tile.coordinate)
                        np.add(inputs.pages[0], 1, out=out)
                        if tile.coordinate == (2,):
                            external["buffer"].close()
                            external["buffer"] = None

                    report = execute_live_page_plan(tx, plan, kernel, ready_window=2)
                    self.assertEqual(order, [(2,), (0,), (1,)])
                    self.assertEqual(report.completed_tiles, 3)
                    self.assertEqual(report.deferred_scan_candidates, 1)
                    self.assertEqual(report.deferred_queue_peak, 2)
                    tx.commit()
            finally:
                if external["buffer"] is not None:
                    external["buffer"].close()
            np.testing.assert_array_equal(handle.read(), data + 1)

    def test_fully_blocked_plan_scans_all_tiles_then_fails_without_dispatch(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=80)) as rt:
            descriptor = MatrixDescriptor(
                "float32", (10,), (4,), LayoutDescriptor("r35-no-fit", (0,), 0)
            )
            data = np.arange(10, dtype=np.float32)
            handle = rt.create_matrix(descriptor, data)
            external = rt.device_pool.allocate(80, owner="external-full-pool")
            called = []
            try:
                with handle.begin_transaction() as tx:
                    plan = PageOutputPlan(
                        rt,
                        (BoundSource(handle, tx.base_snapshot),),
                        descriptor,
                        Identity(),
                    )

                    def kernel(inputs, out, workspace, tile, stream):
                        called.append(tile.coordinate)
                        np.add(inputs.pages[0], 1, out=out)

                    with self.assertRaisesRegex(
                        ResourceBudgetExceeded, "No resource-feasible Tile exists"
                    ) as blocked:
                        execute_live_page_plan(tx, plan, kernel, ready_window=1)
                    self.assertEqual(blocked.exception.scanned_candidates, 2)
                    self.assertEqual(blocked.exception.deferred_queue_peak, 3)
                    with self.assertRaisesRegex(RuntimeError, "must roll back"):
                        tx.commit()
                self.assertEqual(called, [])
                np.testing.assert_array_equal(handle.read(), data)
            finally:
                external.close()

    def test_failed_callback_poisoned_transaction(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            h = rt.create_matrix(d, np.zeros(8, dtype=np.float32))
            with h.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(h, tx.base_snapshot),), d, Identity())

                def kernel(inputs, out, workspace, tile, stream):
                    out.fill(2)
                    if tile.coordinate == (1,):
                        raise ValueError("injected")

                with self.assertRaisesRegex(ValueError, "injected"):
                    execute_live_page_plan(tx, plan, kernel, ready_window=1)
                with self.assertRaisesRegex(RuntimeError, "must roll back"):
                    tx.commit()
            np.testing.assert_array_equal(h.read(), np.zeros(8))
