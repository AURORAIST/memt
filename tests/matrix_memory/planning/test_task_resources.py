"""Task-level resource filtering must use actual DevicePool ownership."""

import unittest
from unittest.mock import patch

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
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
from memt_stack.matrix_memory.planning.live.live_tasks import LiveTaskScheduler, score_prefix
from memt_stack.matrix_memory.planning.live.resource_availability import observe_resources


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


def matrix(rt, size):
    d = MatrixDescriptor("float32", (size,), (size,), LayoutDescriptor("c", (0,), 0))
    return rt.create_matrix(d, np.arange(size, dtype=np.float32))


def operation(calls, name, scratch=None):
    def kernel(inputs, out, workspace, tile, stream, *scope):
        calls.append(name)
        np.add(inputs.pages[0], 1, out=out)

    return PageTaskOperation(Identity(), kernel, ready_window=1, scratch=scratch)


class TaskResourceTests(unittest.TestCase):
    def test_blocked_warm_task_yields_to_cold_task(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=40)) as rt:
            a, b = matrix(rt, 4), matrix(rt, 2)
            calls = []
            batch = BatchSpec(
                (
                    TaskSpec("a", "page", (a,), operation(calls, "a"), destination=a),
                    TaskSpec("b", "page", (b,), operation(calls, "b"), destination=b),
                )
            )
            with rt.device_pool.allocate(16):
                with a.lease_device_page((0,)):
                    pass
                with self.assertRaises(BatchExecutionError) as cm:
                    VABPExecutor(rt).execute(batch)
                self.assertEqual(calls, ["b"])
                self.assertEqual(cm.exception.committed_task_ids, ("b",))
                self.assertIsInstance(cm.exception.cause, ResourceBudgetExceeded)
                np.testing.assert_array_equal(a.read(), np.arange(4))
                np.testing.assert_array_equal(b.read(), np.arange(2) + 1)
            # Explicit caller retry of only the uncommitted task, not the batch.
            VABPExecutor(rt).execute(BatchSpec((batch.tasks[0],)))
            np.testing.assert_array_equal(a.read(), np.arange(4) + 1)

    def test_all_blocked_does_not_start_transaction(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=40)) as rt:
            a = matrix(rt, 4)
            calls = []
            batch = BatchSpec((TaskSpec("a", "page", (a,), operation(calls, "a"), destination=a),))
            with (
                rt.device_pool.allocate(16),
                patch.object(type(a), "begin_transaction", autospec=True) as begin,
            ):
                with self.assertRaises(BatchExecutionError) as cm:
                    VABPExecutor(rt).execute(batch)
                self.assertEqual(cm.exception.committed_task_ids, ())
                self.assertIsNone(cm.exception.task_id)
                self.assertEqual(cm.exception.cause.blocked_task_ids, ("a",))
                begin.assert_not_called()
            self.assertEqual(calls, [])
            np.testing.assert_array_equal(a.read(), np.arange(4))

    def test_scratch_is_part_of_task_obstruction(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=40)) as rt:
            a, b = matrix(rt, 2), matrix(rt, 2)
            calls = []
            scratch = TileScratch(
                (ScratchSpec("q", "float32", (2,)),), (ScratchLifetime("q", 0, 0),)
            )
            batch = BatchSpec(
                (
                    TaskSpec("a", "page", (a,), operation(calls, "a", scratch), destination=a),
                    TaskSpec("b", "page", (b,), operation(calls, "b"), destination=b),
                )
            )
            with rt.device_pool.allocate(20):
                with self.assertRaises(BatchExecutionError) as cm:
                    VABPExecutor(rt).execute(batch)
                self.assertEqual(calls, ["b"])
                self.assertEqual(cm.exception.cause.blocked_task_ids, ("a",))
                self.assertEqual(cm.exception.committed_task_ids, ("b",))
            self.assertIsNone(rt._compute_scope)
            np.testing.assert_array_equal(a.read(), np.arange(2))

    def test_bounded_window_is_not_global_impossibility(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=40)) as rt:
            a, b = matrix(rt, 4), matrix(rt, 2)
            calls = []
            batch = BatchSpec(
                (
                    TaskSpec("a", "page", (a,), operation(calls, "a"), destination=a),
                    TaskSpec("b", "page", (b,), operation(calls, "b"), destination=b),
                )
            )
            with rt.device_pool.allocate(16):
                with self.assertRaises(BatchExecutionError) as cm:
                    VABPExecutor(rt, live_task_window=1).execute(batch)
                self.assertEqual(cm.exception.cause.ready_count, 1)
                self.assertEqual(cm.exception.cause.blocked_task_ids, ("a",))
                self.assertEqual(cm.exception.committed_task_ids, ("b",))
                self.assertEqual(calls, ["b"])

    def test_observation_shared_and_blocked_report_survives_release(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=40)) as rt:
            a, b = matrix(rt, 4), matrix(rt, 2)
            with a.snapshot() as sa, b.snapshot() as sb:
                plans = {
                    "a": PageOutputPlan(rt, (BoundSource(a, sa),), a.descriptor(sa), Identity()),
                    "b": PageOutputPlan(rt, (BoundSource(b, sb),), b.descriptor(sb), Identity()),
                }
                observations = []

                def observe():
                    observation = observe_resources(rt.device_residency)
                    observations.append(observation)
                    return observation

                def score(key, observation):
                    self.assertIs(observation, observations[-1])
                    return score_prefix(plans[key], observation, tile_window=1), (key,)

                scheduler = LiveTaskScheduler(
                    {"a": set(), "b": set()}, score, window=2, observe=observe
                )
                with rt.device_pool.allocate(16):
                    before = (rt.device_pool.stats(), rt.device_residency.stats())
                    self.assertEqual(scheduler.select(()), "b")
                    self.assertEqual((rt.device_pool.stats(), rt.device_residency.stats()), before)
                self.assertEqual(scheduler.select(("b",)), "a")
                report = scheduler.report()
                self.assertEqual(len(observations), 2)
                self.assertEqual(report.candidate_count, 3)
                self.assertEqual(report.resource_blocked_candidates, 1)
                self.assertEqual(report.choices[0].blocked_task_ids, ("a",))
                self.assertEqual(report.choices[1].blocked_task_ids, ())

    def test_partial_prefix_is_not_whole_task_admission(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=40)) as rt:
            d = MatrixDescriptor("float32", (6,), (4,), LayoutDescriptor("c", (0,), 0))
            data = np.arange(6, dtype=np.float32)
            a = rt.create_matrix(d, data)
            calls = []

            def kernel(inputs, out, workspace, tile, stream):
                calls.append(tile.coordinate)
                np.add(inputs.pages[0], 1, out=out)

            op = PageTaskOperation(Identity(), kernel, ready_window=2)
            batch = BatchSpec((TaskSpec("a", "page", (a,), op, destination=a),))
            with rt.device_pool.allocate(16):
                with self.assertRaises(BatchExecutionError) as cm:
                    VABPExecutor(rt).execute(batch)
                self.assertEqual(cm.exception.task_id, "a")
                self.assertEqual(calls, [(1,)])
                self.assertEqual(cm.exception.committed_task_ids, ())
                np.testing.assert_array_equal(a.read(), data)
