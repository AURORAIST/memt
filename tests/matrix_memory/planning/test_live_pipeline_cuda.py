"""R3.4b real-CUDA numerical and event-safe lifecycle acceptance tests.

These tests are skipped on CPU-only hosts. Passing them proves CUDA-path
correctness and cleanup, not a performance speedup or physical overlap ratio.
"""
import unittest

import numpy as np

try:
    import torch
except ImportError:  # PyTorch is an optional GMMR dependency.
    torch = None

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.planning import BatchExecutionError, BatchSpec, PageTaskOperation, TaskSpec, VABPExecutor


CUDA_AVAILABLE = torch is not None and torch.cuda.is_available()


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class ReuseFirstPage:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        from memt_stack.matrix_memory.core.region import Region
        from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion
        return (ReadRegion(0, Region((0,), (16 * 1024,))),)

    def workspace_bytes(self, output):
        return 0


def _make_matrix(runtime, values):
    page = 16 * 1024
    descriptor = MatrixDescriptor(
        "float32", tuple(values.shape), (page,), LayoutDescriptor("r34-cuda", (0,), 0)
    )
    return runtime.create_matrix(descriptor, values)


def _run(runtime, handle, task_id, *, depth, kernel):
    operation = PageTaskOperation(
        Identity(), kernel, ready_window=8, pipeline_depth=depth
    )
    batch = BatchSpec((
        TaskSpec(task_id, "page", (handle,), operation, destination=handle),
    ))
    return VABPExecutor(runtime).execute(batch).results[task_id]


@unittest.skipUnless(CUDA_AVAILABLE, "requires a CUDA-enabled PyTorch runtime")
class LivePipelineCudaTests(unittest.TestCase):
    def test_two_slot_cuda_pipeline_matches_serial_and_releases_events(self):
        # 64 full Pages (4 MiB total) exercise repeated H2D/compute/D2H
        # retirement while keeping the managed pool comfortably bounded.
        values = np.arange(64 * 16 * 1024, dtype=np.float32)
        expected = values + 1

        with Runtime.open(
            device="cuda:0", budget=ResourceBudget(device_bytes=16 << 20)
        ) as runtime:
            serial_handle = _make_matrix(runtime, values)
            pipeline_handle = _make_matrix(runtime, values)

            def increment(inputs, output, workspace, tile, stream):
                torch.add(inputs.pages[0], 1, out=output)

            serial = _run(runtime, serial_handle, "serial", depth=1, kernel=increment)
            pipeline = _run(runtime, pipeline_handle, "pipeline", depth=2, kernel=increment)

            self.assertEqual(serial.live.completed_tiles, 64)
            self.assertEqual(pipeline.live.completed_tiles, 64)
            self.assertEqual(pipeline.live.pipeline_depth, 2)
            self.assertTrue(pipeline.live.cuda_pipeline)
            self.assertEqual(pipeline.live.observed_upload_count, 64)
            np.testing.assert_array_equal(serial_handle.read(), expected)
            np.testing.assert_array_equal(pipeline_handle.read(), expected)

            pool_stats = runtime.device_pool.stats()
            residency_stats = runtime.device_residency.stats()
            self.assertEqual(pool_stats.active_leases, 0)
            self.assertEqual(pool_stats.deferred_release_allocations, 0)
            self.assertEqual(residency_stats.active_page_leases, 0)
            self.assertEqual(pool_stats.allocated_bytes, residency_stats.resident_bytes)

    def test_shared_page_version_is_uploaded_once(self):
        page_elements = 16 * 1024
        source_values = np.arange(page_elements, dtype=np.float32)
        destination_values = np.zeros(4 * page_elements, dtype=np.float32)
        expected = np.tile(source_values, 4)

        with Runtime.open(
            device="cuda:0", budget=ResourceBudget(device_bytes=16 << 20)
        ) as runtime:
            source = _make_matrix(runtime, source_values)
            destination = _make_matrix(runtime, destination_values)

            def fanout(inputs, output, workspace, tile, stream):
                torch.add(inputs.pages[0], 0, out=output)

            operation = PageTaskOperation(
                ReuseFirstPage(), fanout, ready_window=4, pipeline_depth=2
            )
            batch = BatchSpec((
                TaskSpec("fanout", "page", (source,), operation, destination=destination),
            ))
            result = VABPExecutor(runtime).execute(batch).results["fanout"]

            self.assertEqual(result.live.completed_tiles, 4)
            self.assertEqual(result.live.pipeline_depth, 2)
            self.assertTrue(result.live.cuda_pipeline)
            self.assertEqual(result.live.observed_upload_count, 1)
            self.assertEqual(result.live.estimated_missing_input_bytes, source_values.nbytes)
            np.testing.assert_array_equal(destination.read(), expected)

            pool_stats = runtime.device_pool.stats()
            residency_stats = runtime.device_residency.stats()
            self.assertEqual(pool_stats.active_leases, 0)
            self.assertEqual(pool_stats.deferred_release_allocations, 0)
            self.assertEqual(residency_stats.active_page_leases, 0)
            self.assertEqual(pool_stats.allocated_bytes, residency_stats.resident_bytes)

    def test_cuda_scratch_arena_is_tile_local_and_event_protected(self):
        values = np.arange(8 * 16 * 1024, dtype=np.float32)
        expected = (values + 1) * 2

        from memt_stack.matrix_memory.execution.compute_scope import ScratchLifetime, ScratchSpec
        from memt_stack.matrix_memory.planning import TileScratch

        scratch = TileScratch(
            (ScratchSpec("tmp", "float32", (16 * 1024,)),),
            (ScratchLifetime("tmp", 0, 0),),
        )
        with Runtime.open(
            device="cuda:0", budget=ResourceBudget(device_bytes=16 << 20)
        ) as runtime:
            handle = _make_matrix(runtime, values)

            def transform(inputs, output, workspace, tile, stream, scope):
                temporary = scope.view("tmp")
                torch.add(inputs.pages[0], 1, out=temporary)
                torch.mul(temporary, 2, out=output)

            operation = PageTaskOperation(
                Identity(), transform, ready_window=8, scratch=scratch, pipeline_depth=2
            )
            batch = BatchSpec((
                TaskSpec("scratch", "page", (handle,), operation, destination=handle),
            ))
            result = VABPExecutor(runtime).execute(batch).results["scratch"]

            self.assertTrue(result.live.cuda_pipeline)
            self.assertEqual(result.live.pipeline_depth, 2)
            self.assertEqual(result.live.scratch_admission.arena_bytes, 64 << 10)
            np.testing.assert_array_equal(handle.read(), expected)

            pool_stats = runtime.device_pool.stats()
            residency_stats = runtime.device_residency.stats()
            self.assertEqual(pool_stats.active_leases, 0)
            self.assertEqual(pool_stats.deferred_release_allocations, 0)
            self.assertEqual(residency_stats.active_page_leases, 0)
            self.assertEqual(pool_stats.allocated_bytes, residency_stats.resident_bytes)

    def test_cuda_kernel_failure_fences_inflight_work_and_rolls_back(self):
        values = np.arange(4 * 16 * 1024, dtype=np.float32)

        with Runtime.open(
            device="cuda:0", budget=ResourceBudget(device_bytes=16 << 20)
        ) as runtime:
            handle = _make_matrix(runtime, values)
            calls = []

            def fail_second_tile(inputs, output, workspace, tile, stream):
                calls.append(tile.coordinate)
                torch.add(inputs.pages[0], 1, out=output)
                if tile.coordinate == (2,):
                    raise ValueError("CUDA pipeline fault injection after first staged Tile")

            with self.assertRaises(BatchExecutionError) as caught:
                _run(runtime, handle, "fault", depth=2, kernel=fail_second_tile)

            self.assertEqual(caught.exception.committed_task_ids, ())
            self.assertIsInstance(caught.exception.cause, ValueError)
            # Tile 0 has completed D2H and entered transaction staging;
            # Tile 1 is still in flight when Tile 2 fails.
            self.assertEqual(calls, [(0,), (1,), (2,)])
            np.testing.assert_array_equal(handle.read(), values)

            pool_stats = runtime.device_pool.stats()
            residency_stats = runtime.device_residency.stats()
            self.assertEqual(pool_stats.active_leases, 0)
            self.assertEqual(pool_stats.deferred_release_allocations, 0)
            self.assertEqual(residency_stats.active_page_leases, 0)
            self.assertEqual(pool_stats.allocated_bytes, residency_stats.resident_bytes)


if __name__ == "__main__":
    unittest.main()
