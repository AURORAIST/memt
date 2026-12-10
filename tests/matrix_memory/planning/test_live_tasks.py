"""R3.2c real CPU residency, dependency barriers and bounded lookahead."""

import unittest

import numpy as np

from memt_stack.matrix_memory import (
    AffineOperation,
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
)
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
    VABPExecutor,
    VABPPlanner,
)
from memt_stack.matrix_memory.planning.live.live_tasks import (
    LiveTaskScheduler,
    TaskPrefixScore,
    TaskWindowBlocked,
    score_prefix,
)


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


def op(scale=1, bias=0, fail=False):
    def kernel(inputs, out, workspace, tile, stream):
        np.multiply(inputs.pages[0], scale, out=out)
        out += bias
        if fail and tile.coordinate == (1,):
            raise ValueError("injected")

    return PageTaskOperation(Identity(), kernel, ready_window=1)


class LiveTasksTests(unittest.TestCase):
    def setUp(self):
        self.rt = Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128))
        self.addCleanup(self.rt.close)
        self.d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
        self.data = np.arange(8, dtype=np.float32)

    def matrix(self):
        return self.rt.create_matrix(self.d, self.data.copy())

    def test_live_task_scheduler_scans_past_fully_blocked_window(self):
        dependencies = {
            "a-blocked": frozenset(),
            "b-blocked": frozenset(),
            "c-feasible": frozenset(),
        }
        scores = {
            "a-blocked": TaskPrefixScore(0, 1, ((("0",), "pool capacity"),), True),
            "b-blocked": TaskPrefixScore(0, 1, ((("0",), "residency capacity"),), True),
            "c-feasible": TaskPrefixScore(16, 1, (), True),
        }
        scheduler = LiveTaskScheduler(
            dependencies,
            lambda task_id, observation: (scores[task_id], (f"manifest-{task_id}",)),
            window=2,
            observe=lambda: "one-consistent-observation",
        )
        self.assertEqual(scheduler.select(set()), "c-feasible")
        choice = scheduler.report().choices[0]
        self.assertEqual(choice.ready_count, 3)
        self.assertEqual(choice.scored_count, 3)
        self.assertEqual(choice.deferred_scan_count, 1)
        self.assertEqual(choice.blocked_task_ids, ("a-blocked", "b-blocked"))

    def test_live_task_scan_never_selects_a_task_before_its_dependencies(self):
        dependencies = {
            "a-blocked-prerequisite": frozenset(),
            "b-not-ready": frozenset({"a-blocked-prerequisite"}),
            "c-independent-feasible": frozenset(),
        }
        scores = {
            "a-blocked-prerequisite": TaskPrefixScore(0, 1, (((0,), "pool capacity"),), True),
            "b-not-ready": TaskPrefixScore(0, 1, (), True),
            "c-independent-feasible": TaskPrefixScore(8, 1, (), True),
        }
        scheduler = LiveTaskScheduler(
            dependencies,
            lambda task_id, observation: (scores[task_id], (task_id,)),
            window=1,
            observe=lambda: "one-observation",
        )
        self.assertEqual(scheduler.select(set()), "c-independent-feasible")
        choice = scheduler.report().choices[0]
        self.assertEqual(choice.ready_count, 2)
        self.assertEqual(choice.scored_count, 2)
        self.assertEqual(choice.deferred_scan_count, 1)
        self.assertNotIn("b-not-ready", choice.blocked_task_ids)

    def test_task_window_blocked_reports_exhaustive_scan(self):
        dependencies = {
            "a": frozenset(),
            "b": frozenset(),
            "c": frozenset(),
        }
        blocked = TaskPrefixScore(0, 1, ((("0",), "pool capacity"),), True)
        scheduler = LiveTaskScheduler(
            dependencies,
            lambda task_id, observation: (blocked, ()),
            window=2,
            observe=lambda: None,
        )
        with self.assertRaises(TaskWindowBlocked) as cm:
            scheduler.select(set())
        self.assertEqual(cm.exception.blocked_task_ids, ("a", "b", "c"))
        self.assertEqual(cm.exception.scanned_count, 3)

    def test_blocked_prefix_does_not_prove_larger_task_is_blocked(self):
        class FirstTwoBlocked:
            available_versions = frozenset()

            def obstruction(self, tile, output_dtype, scratch_layout=None):
                return "pool capacity" if tile.coordinate in ((0,), (1,)) else None

        handle = self.matrix()
        with handle.snapshot() as snapshot:
            plan = PageOutputPlan(
                self.rt,
                (BoundSource(handle, snapshot),),
                handle.descriptor(snapshot),
                Identity(),
            )
            score = score_prefix(plan, FirstTwoBlocked(), tile_window=2)
        self.assertEqual(score.tile_count, 3)
        self.assertFalse(score.complete)
        self.assertEqual(len(score.obstructions), 2)
        self.assertEqual(score.feasibility_scanned_tiles, 1)
        self.assertFalse(score.blocked)

    def test_incomplete_prefix_scans_suffix_to_prove_whole_task_blocked(self):
        class AllBlocked:
            available_versions = frozenset()

            def obstruction(self, tile, output_dtype, scratch_layout=None):
                return "pool capacity"

        handle = self.matrix()
        with handle.snapshot() as snapshot:
            plan = PageOutputPlan(
                self.rt,
                (BoundSource(handle, snapshot),),
                handle.descriptor(snapshot),
                Identity(),
            )
            score = score_prefix(plan, AllBlocked(), tile_window=2)

        self.assertEqual(score.tile_count, 4)
        self.assertTrue(score.complete)
        self.assertEqual(score.blocked_tile_count, 4)
        self.assertEqual(score.feasibility_scanned_tiles, 2)
        self.assertTrue(score.blocked)

    def test_scheduler_skips_task_proven_blocked_after_prefix_scan(self):
        class AllBlocked:
            available_versions = frozenset()

            def obstruction(self, tile, output_dtype, scratch_layout=None):
                return "pool capacity"

        handle = self.matrix()
        with handle.snapshot() as snapshot:
            plan = PageOutputPlan(
                self.rt,
                (BoundSource(handle, snapshot),),
                handle.descriptor(snapshot),
                Identity(),
            )
            blocked_score = score_prefix(plan, AllBlocked(), tile_window=2)

        feasible_score = TaskPrefixScore(8, 1, (), True)
        scores = {
            "a-large-blocked": blocked_score,
            "b-feasible": feasible_score,
        }
        scheduler = LiveTaskScheduler(
            {"a-large-blocked": frozenset(), "b-feasible": frozenset()},
            lambda task_id, observation: (scores[task_id], (task_id,)),
            window=1,
            observe=lambda: "one-observation",
        )
        self.assertEqual(scheduler.select(set()), "b-feasible")
        choice = scheduler.report().choices[0]
        self.assertEqual(choice.scored_count, 2)
        self.assertEqual(choice.deferred_scan_count, 1)
        self.assertEqual(choice.feasibility_scanned_tiles, 2)

    def test_warm_task_then_new_ready_task_uses_actual_residency(self):
        cold, warm, x, y, z = (self.matrix() for _ in range(5))
        with warm.lease_device_page((0,)):
            pass
        batch = BatchSpec(
            (
                TaskSpec("a-cold", "page", (cold,), op(), destination=x),
                TaskSpec("b-warm", "page", (warm,), op(1, 1), destination=y),
                TaskSpec("c-next", "page", (warm,), op(2), destination=z, after=("b-warm",)),
            )
        )
        result = VABPExecutor(self.rt).execute(batch)
        self.assertEqual(result.plan.order, ("b-warm", "c-next", "a-cold"))
        self.assertEqual(result.plan.policy, "hierarchical-live-page-batch")
        choices = result.live_tasks.choices
        self.assertEqual([c.prefix_missing_bytes for c in choices], [0, 0, 8])
        self.assertEqual([c.ready_count for c in choices], [2, 2, 1])
        self.assertEqual(result.live_tasks.candidate_count, 5)
        self.assertEqual(result.results["c-next"].live.observed_upload_bytes, 0)
        np.testing.assert_array_equal(x.read(), self.data)
        np.testing.assert_array_equal(y.read(), self.data + 1)
        np.testing.assert_array_equal(z.read(), self.data * 2)

    def test_deferred_choice_binds_new_manifest_not_warm_old_version(self):
        h, frozen = self.matrix(), self.matrix()
        with h.snapshot() as old:
            with h.lease_device_page((0,), snapshot=old):
                pass
            batch = BatchSpec(
                (
                    TaskSpec("first", "page", (h,), op(1, 1), destination=h),
                    TaskSpec(
                        "second", "page", (h,), op(2), destination=h, read_mode="after_dependencies"
                    ),
                    TaskSpec("frozen", "page", (h,), op(), destination=frozen),
                )
            )
            result = VABPExecutor(self.rt).execute(batch)
            self.assertEqual(result.plan.order, ("first", "second", "frozen"))
            first, second, last = result.live_tasks.choices
            self.assertEqual(first.source_manifest_ids, (old.manifest_id,))
            self.assertEqual(
                second.source_manifest_ids, (result.results["first"].commit.manifest_id,)
            )
            self.assertEqual(second.prefix_missing_bytes, 8)
            self.assertEqual(last.source_manifest_ids, (old.manifest_id,))
            for choice in result.live_tasks.choices:
                self.assertEqual(
                    choice.source_manifest_ids, result.results[choice.task_id].source_manifest_ids
                )
            np.testing.assert_array_equal(h.read(), (self.data + 1) * 2)
            np.testing.assert_array_equal(frozen.read(), self.data)
            np.testing.assert_array_equal(h.read(snapshot=old), self.data)

    def test_bounded_window_and_explicit_baseline(self):
        a, b, x, y = (self.matrix() for _ in range(4))
        with b.lease_device_page((0,)):
            pass
        batch = BatchSpec(
            (
                TaskSpec("a", "page", (a,), op(), destination=x),
                TaskSpec("b", "page", (b,), op(), destination=y),
            )
        )
        result = VABPExecutor(self.rt, live_task_window=1).execute(batch)
        self.assertEqual(result.plan.order, ("a", "b"))
        self.assertEqual([c.scored_count for c in result.live_tasks.choices], [1, 1])
        self.assertEqual(result.live_tasks.choices[0].ready_count, 2)
        baseline = VABPExecutor(self.rt, live_task_window=None).execute(batch)
        self.assertIsNone(baseline.live_tasks)
        self.assertEqual(baseline.plan.policy, "dependency-only-page-batch")
        custom = VABPExecutor(self.rt, planner=VABPPlanner()).execute(batch)
        self.assertIsNone(custom.live_tasks)
        self.assertEqual(custom.plan.order, ("a", "b"))

    def test_failure_preserves_predecessor_and_does_not_run_successor(self):
        h, y = self.matrix(), self.matrix()
        batch = BatchSpec(
            (
                TaskSpec("a", "page", (h,), op(1, 1), destination=h),
                TaskSpec(
                    "b",
                    "page",
                    (h,),
                    op(2, fail=True),
                    destination=h,
                    read_mode="after_dependencies",
                ),
                TaskSpec(
                    "c",
                    "page",
                    (h,),
                    op(),
                    destination=y,
                    after=("b",),
                    read_mode="after_dependencies",
                ),
            )
        )
        with self.assertRaises(BatchExecutionError) as cm:
            VABPExecutor(self.rt).execute(batch)
        self.assertEqual(cm.exception.committed_task_ids, ("a",))
        np.testing.assert_array_equal(h.read(), self.data + 1)
        np.testing.assert_array_equal(y.read(), self.data)

    def test_cycle_rejected_before_any_commit_and_mixed_fallback(self):
        a, b = self.matrix(), self.matrix()
        batch = BatchSpec(
            (
                TaskSpec("a", "page", (a,), op(1, 1), destination=a, after=("b",)),
                TaskSpec("b", "page", (b,), op(1, 1), destination=b, after=("a",)),
            )
        )
        with self.assertRaisesRegex(ValueError, "cycle"):
            VABPExecutor(self.rt).execute(batch)
        np.testing.assert_array_equal(a.read(), self.data)
        mixed = BatchSpec(
            (
                TaskSpec("a", "map", (a,), AffineOperation(1, 1), destination=a),
                TaskSpec("b", "page", (a,), op(2), destination=b, read_mode="after_dependencies"),
            )
        )
        result = VABPExecutor(self.rt).execute(mixed)
        self.assertIsNone(result.live_tasks)
        np.testing.assert_array_equal(b.read(), (self.data + 1) * 2)
