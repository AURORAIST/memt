"""R3.4: VABP selection inside the existing two-slot semantic Page pipeline."""

import unittest
from unittest.mock import patch

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.device.pool import BytearrayDeviceBackend, DevicePool
from memt_stack.matrix_memory.errors import ResourceBudgetExceeded, StreamingPlanError
from memt_stack.matrix_memory.execution.compute_scope import ScratchLifetime, ScratchSpec
from memt_stack.matrix_memory.execution.page_output_plan import (
    BoundSource,
    PageOutputPlan,
    ReadRegion,
)
from memt_stack.matrix_memory.planning import (
    BatchExecutionError,
    BatchSpec,
    PageTaskOperation,
    TaskSpec,
    TileScratch,
    VABPExecutor,
)
from memt_stack.matrix_memory.planning.batch.tile_scratch import preflight_tile_scratch
from memt_stack.matrix_memory.planning.live.live_pages import execute_live_page_pipeline


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class ReuseOneInput:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        from memt_stack.matrix_memory.core.region import Region

        return (ReadRegion(0, Region((0,), (2,))),)

    def workspace_bytes(self, output):
        return 0


class ReuseFirstThenSecondInput:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        from memt_stack.matrix_memory.core.region import Region

        start = 0 if output.starts[0] < 4 else 2
        return (ReadRegion(0, Region((start,), (start + 2,))),)

    def workspace_bytes(self, output):
        return 0


def descriptor(size, page=2):
    return MatrixDescriptor("float32", (size,), (page,), LayoutDescriptor("r34", (0,), 0))


def matrix(rt, size, page=2):
    data = np.arange(size, dtype=np.float32)
    return rt.create_matrix(descriptor(size, page), data), data


class LivePipelineTests(unittest.TestCase):
    def test_live_pipeline_reorders_only_within_declared_coordinates(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=512)) as rt:
            handle, data = matrix(rt, 8)
            with handle.lease_device_page((2,)):
                pass
            order = []
            scratch = TileScratch(
                (ScratchSpec("operand", "float32", (2,)),),
                (ScratchLifetime("operand", 1, 1),),
            )
            with handle.begin_transaction() as tx:
                plan = PageOutputPlan(
                    rt,
                    (BoundSource(handle, tx.base_snapshot),),
                    handle.descriptor(tx.base_snapshot),
                    Identity(),
                )

                def kernel(inputs, output, workspace, tile, stream, scope):
                    order.append(tile.coordinate)
                    scope.advance(1)
                    operand = scope.view("operand")
                    np.add(inputs.pages[0], 1, out=operand)
                    output[:] = operand

                report = execute_live_page_pipeline(
                    tx,
                    plan,
                    kernel,
                    coordinates=((0,), (2,)),
                    ready_window=2,
                    scratch=scratch,
                )
                self.assertEqual(order, [(2,), (0,)])
                self.assertEqual(report.completed_tiles, 2)
                self.assertGreaterEqual(report.candidate_count, 2)
                tx.commit()

            expected = data.copy()
            expected[0:2] += 1
            expected[4:6] += 1
            np.testing.assert_array_equal(handle.read(), expected)

    def test_scratch_admission_is_bound_to_exact_coordinate_subset(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=512)) as rt:
            handle, data = matrix(rt, 8)
            scratch = TileScratch(
                (ScratchSpec("operand", "float32", (2,)),),
                (ScratchLifetime("operand", 1, 1),),
            )
            order = []
            with handle.begin_transaction() as tx:
                plan = PageOutputPlan(
                    rt,
                    (BoundSource(handle, tx.base_snapshot),),
                    handle.descriptor(tx.base_snapshot),
                    Identity(),
                )
                full_admission = preflight_tile_scratch(plan, scratch)
                subset = ((0,), (2,))
                subset_admission = preflight_tile_scratch(plan, scratch, coordinates=subset)
                self.assertIsNone(full_admission.coordinates)
                self.assertEqual(subset_admission.coordinates, subset)

                def kernel(inputs, output, workspace, tile, stream, scope):
                    order.append(tile.coordinate)
                    scope.advance(1)
                    operand = scope.view("operand")
                    np.add(inputs.pages[0], 1, out=operand)
                    output[:] = operand

                with self.assertRaisesRegex(ValueError, "does not match"):
                    execute_live_page_pipeline(
                        tx,
                        plan,
                        kernel,
                        coordinates=subset,
                        ready_window=2,
                        scratch=scratch,
                        scratch_admission=full_admission,
                    )
                execution_order = tuple(reversed(subset))
                report = execute_live_page_pipeline(
                    tx,
                    plan,
                    kernel,
                    coordinates=execution_order,
                    ready_window=2,
                    scratch=scratch,
                    scratch_admission=subset_admission,
                )
                self.assertEqual(order, [(2,), (0,)])
                self.assertEqual(report.scratch_admission, subset_admission)
                tx.commit()

            expected = data.copy()
            expected[0:2] += 1
            expected[4:6] += 1
            np.testing.assert_array_equal(handle.read(), expected)

    def test_pipeline_scans_past_blocked_window_and_retries_deferred_coordinates(self):
        pool = DevicePool(80, backend=BytearrayDeviceBackend(), alignment=1)
        with Runtime(
            working_set_bytes=0,
            budget=ResourceBudget(device_bytes=80),
            device_pool=pool,
            device_cache_bytes=80,
            owns_device_pool=True,
        ) as rt:
            descriptor = MatrixDescriptor(
                "float32", (10,), (4,), LayoutDescriptor("r4-deferred", (0,), 0)
            )
            data = np.arange(10, dtype=np.float32)
            handle = rt.create_matrix(descriptor, data)
            external = {"buffer": rt.device_pool.allocate(56)}
            try:
                with handle.lease_device_page((0,)):
                    pass
                order = []
                with handle.begin_transaction() as tx:
                    plan = PageOutputPlan(
                        rt,
                        (BoundSource(handle, tx.base_snapshot),),
                        descriptor,
                        Identity(),
                    )

                    def kernel(inputs, output, workspace, tile, stream):
                        order.append(tile.coordinate)
                        np.add(inputs.pages[0], 1, out=output)
                        if tile.coordinate == (2,):
                            external["buffer"].close()
                            external["buffer"] = None

                    report = execute_live_page_pipeline(
                        tx,
                        plan,
                        kernel,
                        coordinates=((0,), (1,), (2,)),
                        ready_window=2,
                    )
                    self.assertEqual(order, [(2,), (0,), (1,)])
                    self.assertEqual(report.completed_tiles, 3)
                    self.assertEqual(report.deferred_scan_candidates, 1)
                    self.assertEqual(report.deferred_queue_peak, 2)
                    self.assertEqual(report.pipeline_depth, 2)
                    tx.commit()
            finally:
                if external["buffer"] is not None:
                    external["buffer"].close()
            np.testing.assert_array_equal(handle.read(), data + 1)

    def test_coordinate_subset_scan_never_escapes_to_feasible_outside_page(self):
        pool = DevicePool(80, backend=BytearrayDeviceBackend(), alignment=1)
        with Runtime(
            working_set_bytes=0,
            budget=ResourceBudget(device_bytes=80),
            device_pool=pool,
            device_cache_bytes=80,
            owns_device_pool=True,
        ) as rt:
            descriptor = MatrixDescriptor(
                "float32", (10,), (4,), LayoutDescriptor("r4-subset", (0,), 0)
            )
            data = np.arange(10, dtype=np.float32)
            handle = rt.create_matrix(descriptor, data)
            external = rt.device_pool.allocate(56, owner="external-fixed")
            called = []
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

                    def kernel(inputs, output, workspace, tile, stream):
                        called.append(tile.coordinate)
                        np.add(inputs.pages[0], 1, out=output)

                    with self.assertRaisesRegex(
                        ResourceBudgetExceeded, "No resource-feasible Tile exists"
                    ) as blocked:
                        execute_live_page_pipeline(
                            tx,
                            plan,
                            kernel,
                            coordinates=((0,), (1,)),
                            ready_window=2,
                        )
                    self.assertEqual(blocked.exception.scanned_candidates, 0)
                    self.assertEqual(blocked.exception.deferred_queue_peak, 2)
                    with self.assertRaisesRegex(RuntimeError, "must roll back"):
                        tx.commit()
                # Page (2,) would fit the remaining pool, but is outside the
                # declared subset and therefore must never be dispatched.
                self.assertEqual(called, [])
                np.testing.assert_array_equal(handle.read(), data)
            finally:
                external.close()

    def test_vabp_reorders_warm_tiles_inside_r2_two_slot_pipeline(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=512)) as rt:
            handle, data = matrix(rt, 8)
            with handle.lease_device_page((2,)):
                pass
            order = []

            def kernel(inputs, output, workspace, tile, stream):
                order.append(tile.coordinate)
                np.add(inputs.pages[0], 1, out=output)

            op = PageTaskOperation(Identity(), kernel, ready_window=3, pipeline_depth=2)
            batch = BatchSpec((TaskSpec("update", "page", (handle,), op, destination=handle),))
            result = VABPExecutor(rt).execute(batch)

            self.assertEqual(order, [(2,), (0,), (1,), (3,)])
            self.assertEqual(result.results["update"].live.completed_tiles, 4)
            self.assertEqual(result.results["update"].live.pipeline_depth, 2)
            self.assertFalse(result.results["update"].live.cuda_pipeline)
            self.assertGreater(result.results["update"].live.pipeline_pool_bytes, 0)
            self.assertEqual(result.results["update"].live.observed_upload_count, 3)
            np.testing.assert_array_equal(handle.read(), data + 1)

    def test_two_inflight_tiles_get_distinct_scratch_arenas_and_reuse_phases(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=4096)) as rt:
            handle, data = matrix(rt, 6)
            scratch = TileScratch(
                (ScratchSpec("q", "float32", (2,)), ScratchSpec("k", "float32", (2,))),
                (ScratchLifetime("q", 0, 0), ScratchLifetime("k", 1, 1)),
            )
            addresses = {}

            def kernel(inputs, output, workspace, tile, stream, scope):
                q = scope.view("q")
                np.add(inputs.pages[0], 1, out=q)
                address = q.ctypes.data
                output[:] = q
                del q
                scope.advance(1)
                k = scope.view("k")
                self.assertEqual(k.ctypes.data, address)
                np.multiply(k, 2, out=k)
                output[:] = k
                addresses[tile.coordinate] = address

            op = PageTaskOperation(
                Identity(), kernel, ready_window=3, scratch=scratch, pipeline_depth=2
            )
            batch = BatchSpec(
                (TaskSpec("scratch-update", "page", (handle,), op, destination=handle),)
            )
            result = VABPExecutor(rt).execute(batch)
            self.assertNotEqual(addresses[(0,)], addresses[(1,)])
            self.assertEqual(result.results["scratch-update"].live.scratch_admission.arena_bytes, 8)
            np.testing.assert_array_equal(handle.read(), (data + 1) * 2)
            self.assertIsNone(rt._compute_scope)

    def test_shared_inflight_input_version_is_not_uploaded_twice(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=512)) as rt:
            source, source_data = matrix(rt, 2)
            destination, _ = matrix(rt, 4)
            order = []

            def kernel(inputs, output, workspace, tile, stream):
                order.append(tile.coordinate)
                output[:] = inputs.pages[0]

            op = PageTaskOperation(ReuseOneInput(), kernel, ready_window=2, pipeline_depth=2)
            batch = BatchSpec((TaskSpec("fanout", "page", (source,), op, destination=destination),))
            result = VABPExecutor(rt).execute(batch)
            live = result.results["fanout"].live
            self.assertEqual(order, [(0,), (1,)])
            self.assertEqual(live.observed_upload_count, 1)
            self.assertEqual(live.estimated_missing_input_bytes, source_data.nbytes)
            np.testing.assert_array_equal(
                destination.read(), np.concatenate((source_data, source_data))
            )

    def test_backpressure_drains_one_inflight_tile_then_replans(self):
        pool = DevicePool(44, backend=BytearrayDeviceBackend(), alignment=1)
        with Runtime(
            working_set_bytes=0,
            budget=ResourceBudget(device_bytes=44),
            device_pool=pool,
            device_cache_bytes=44,
            owns_device_pool=True,
        ) as rt:
            source, source_data = matrix(rt, 4)
            destination, _ = matrix(rt, 6)
            order = []

            def kernel(inputs, output, workspace, tile, stream):
                order.append(tile.coordinate)
                output[:] = inputs.pages[0]

            op = PageTaskOperation(
                ReuseFirstThenSecondInput(), kernel, ready_window=3, pipeline_depth=2
            )
            batch = BatchSpec(
                (TaskSpec("pressure", "page", (source,), op, destination=destination),)
            )
            # Static two-slot admission still fits the 44-byte pool, but this
            # unrelated owner leaves only 12 bytes after the first Tile launches.
            external = rt.device_pool.allocate(16, owner="external-fixed")
            try:
                result = VABPExecutor(rt).execute(batch)
            finally:
                external.close()
            live = result.results["pressure"].live
            self.assertEqual(order, [(0,), (1,), (2,)])
            self.assertEqual(live.backpressure_drains, 1)
            self.assertEqual(live.pipeline_depth, 2)
            self.assertEqual(live.observed_upload_count, 2)
            expected = np.concatenate((source_data[:2], source_data[:2], source_data[2:]))
            np.testing.assert_array_equal(destination.read(), expected)

    def test_pipeline_kernel_failure_rolls_back_staged_and_inflight_tiles(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=512)) as rt:
            handle, data = matrix(rt, 6)
            calls = []

            def kernel(inputs, output, workspace, tile, stream):
                calls.append(tile.coordinate)
                np.add(inputs.pages[0], 1, out=output)
                if tile.coordinate == (1,):
                    raise ValueError("pipeline fault injection")

            op = PageTaskOperation(Identity(), kernel, ready_window=3, pipeline_depth=2)
            batch = BatchSpec((TaskSpec("fail", "page", (handle,), op, destination=handle),))
            with self.assertRaises(BatchExecutionError) as cm:
                VABPExecutor(rt).execute(batch)
            self.assertEqual(cm.exception.committed_task_ids, ())
            self.assertIsInstance(cm.exception.cause, ValueError)
            self.assertEqual(calls, [(0,), (1,)])
            np.testing.assert_array_equal(handle.read(), data)
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(
                rt.device_pool.stats().allocated_bytes, rt.device_residency.stats().resident_bytes
            )

    def test_two_slot_capacity_is_rejected_before_any_transaction(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=24)) as rt:
            handle, data = matrix(rt, 4)
            called = []

            def kernel(inputs, output, workspace, tile, stream):
                called.append(tile.coordinate)
                np.add(inputs.pages[0], 1, out=output)

            op = PageTaskOperation(Identity(), kernel, ready_window=2, pipeline_depth=2)
            batch = BatchSpec((TaskSpec("too-large", "page", (handle,), op, destination=handle),))
            with patch.object(type(handle), "begin_transaction", autospec=True) as begin:
                with self.assertRaisesRegex(StreamingPlanError, "Two-slot Page pipeline"):
                    VABPExecutor(rt).execute(batch)
                begin.assert_not_called()
            self.assertEqual(called, [])
            np.testing.assert_array_equal(handle.read(), data)


if __name__ == "__main__":
    unittest.main()
