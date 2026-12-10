"""Coverage for prefix_cost, score_prefix edge cases, and LiveTaskReport aggregation."""

import unittest

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.execution.page_output_plan import (
    BoundSource,
    PageOutputPlan,
    ReadRegion,
)
from memt_stack.matrix_memory.planning.live.live_tasks import (
    LiveTaskChoice,
    LiveTaskReport,
    TaskPrefixScore,
    TaskWindowBlocked,
    prefix_cost,
    score_prefix,
)


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class _AlwaysClear:
    """Observation that declares every tile feasible and no version resident."""

    available_versions = frozenset()

    def obstruction(self, tile, output_dtype, scratch_layout=None):
        return None


class _AlwaysBlocked:
    """Observation that declares every tile blocked."""

    available_versions = frozenset()

    def obstruction(self, tile, output_dtype, scratch_layout=None):
        return "pool capacity"


class LiveTasksCoverageTests(unittest.TestCase):
    def setUp(self):
        self.rt = Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128))
        self.addCleanup(self.rt.close)
        self.d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
        self.data = np.arange(8, dtype=np.float32)

    def _matrix(self):
        return self.rt.create_matrix(self.d, self.data.copy())

    # ------------------------------------------------------------------
    # score_prefix: tile_window validation (L169)
    # ------------------------------------------------------------------

    def test_score_prefix_bad_tile_window_raises(self):
        handle = self._matrix()
        with handle.snapshot() as snap:
            plan = PageOutputPlan(
                self.rt,
                (BoundSource(handle, snap),),
                handle.descriptor(snap),
                Identity(),
            )
            with self.assertRaisesRegex(ValueError, "positive integer"):
                score_prefix(plan, _AlwaysClear(), tile_window=0)

    def test_score_prefix_non_integer_tile_window_raises(self):
        handle = self._matrix()
        with handle.snapshot() as snap:
            plan = PageOutputPlan(
                self.rt,
                (BoundSource(handle, snap),),
                handle.descriptor(snap),
                Identity(),
            )
            with self.assertRaisesRegex(ValueError, "positive integer"):
                score_prefix(plan, _AlwaysClear(), tile_window=1.5)

    # ------------------------------------------------------------------
    # score_prefix: complete prefix with no blockage (L175-178 branch)
    # ------------------------------------------------------------------

    def test_score_prefix_complete_all_clear(self):
        handle = self._matrix()
        with handle.snapshot() as snap:
            plan = PageOutputPlan(
                self.rt,
                (BoundSource(handle, snap),),
                handle.descriptor(snap),
                Identity(),
            )
            # tile_window larger than total tiles → complete=True
            score = score_prefix(plan, _AlwaysClear(), tile_window=100)
        self.assertTrue(score.complete)
        self.assertEqual(score.feasibility_scanned_tiles, 0)
        self.assertFalse(score.blocked)

    # ------------------------------------------------------------------
    # score_prefix: partial prefix with some feasible tiles (L191 branch)
    # ------------------------------------------------------------------

    def test_score_prefix_partial_prefix_some_feasible(self):
        """Prefix window < total tiles; at least one prefix tile is clear → not blocked."""
        handle = self._matrix()
        with handle.snapshot() as snap:
            plan = PageOutputPlan(
                self.rt,
                (BoundSource(handle, snap),),
                handle.descriptor(snap),
                Identity(),
            )
            score = score_prefix(plan, _AlwaysClear(), tile_window=2)
        self.assertFalse(score.complete)
        self.assertEqual(score.feasibility_scanned_tiles, 0)
        self.assertFalse(score.blocked)

    # ------------------------------------------------------------------
    # prefix_cost (L92 / L106 paths)
    # ------------------------------------------------------------------

    def test_prefix_cost_all_cold(self):
        handle = self._matrix()
        with handle.snapshot() as snap:
            plan = PageOutputPlan(
                self.rt,
                (BoundSource(handle, snap),),
                handle.descriptor(snap),
                Identity(),
            )
            cost = prefix_cost(plan, self.rt.device_residency, tile_window=2)
            # Two cold tiles; shared inputs counted once per unique version.
            self.assertGreater(cost, 0)

    def test_prefix_cost_warm_tile_costs_zero(self):
        handle = self._matrix()
        with handle.lease_device_page((0,)):
            with handle.snapshot() as snap:
                plan = PageOutputPlan(
                    self.rt,
                    (BoundSource(handle, snap),),
                    handle.descriptor(snap),
                    Identity(),
                )
                cost_warm = prefix_cost(plan, self.rt.device_residency, tile_window=1)
                # Tile (0,) is warm; its input bytes should not be counted.
                self.assertEqual(cost_warm, 0)

    def test_prefix_cost_window_larger_than_tiles(self):
        handle = self._matrix()
        with handle.snapshot() as snap:
            plan = PageOutputPlan(
                self.rt,
                (BoundSource(handle, snap),),
                handle.descriptor(snap),
                Identity(),
            )
            cost_full = prefix_cost(plan, self.rt.device_residency, tile_window=100)
            # Must not raise; cost is non-negative.
            self.assertGreaterEqual(cost_full, 0)

    # ------------------------------------------------------------------
    # LiveTaskReport aggregation properties (L77 / L81)
    # ------------------------------------------------------------------

    def test_live_task_report_aggregation(self):
        choices = (
            LiveTaskChoice("a", ("m1",), 8, 3, 2, ("blocked-x",), 0, 0),
            LiveTaskChoice("b", ("m2",), 4, 2, 1, (), 1, 3),
        )
        report = LiveTaskReport(choices, 0.01)
        self.assertEqual(report.candidate_count, 3)  # 2+1
        self.assertEqual(report.resource_blocked_candidates, 1)  # len(("blocked-x",))
        self.assertEqual(report.prefix_missing_bytes, 12)  # 8+4
        self.assertEqual(report.feasibility_scanned_tiles, 3)  # 0+3

    # ------------------------------------------------------------------
    # TaskWindowBlocked scanned_count default (L92)
    # ------------------------------------------------------------------

    def test_task_window_blocked_default_scanned_count(self):
        blocked = [("a", ()), ("b", ())]
        exc = TaskWindowBlocked(blocked, ready_count=5)
        # When scanned_count is not supplied, defaults to len(blocked_tasks)
        self.assertEqual(exc.scanned_count, 2)
        self.assertEqual(exc.ready_count, 5)

    # ------------------------------------------------------------------
    # TaskPrefixScore.blocked edge cases (L106 path via blocked_tile_count)
    # ------------------------------------------------------------------

    def test_task_prefix_score_blocked_uses_blocked_tile_count(self):
        # complete=True, tile_count=3, blocked_tile_count=3 → blocked
        score = TaskPrefixScore(0, 3, (("x", "cap"),), True, 3, 0)
        self.assertTrue(score.blocked)

    def test_task_prefix_score_not_blocked_when_incomplete(self):
        score = TaskPrefixScore(0, 3, (("x", "cap"), ("y", "cap"), ("z", "cap")), False, 3, 0)
        self.assertFalse(score.blocked)

    def test_task_prefix_score_not_blocked_when_no_tiles(self):
        score = TaskPrefixScore(0, 0, (), True, 0, 0)
        self.assertFalse(score.blocked)
