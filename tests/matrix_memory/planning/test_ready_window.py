"""DeferredReadyWindow unit tests covering validation and error-path branches."""

import unittest

from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
from memt_stack.matrix_memory.execution.ready_window import DeferredReadyWindow


class _Tile:
    """Minimal Tile stand-in."""

    def __init__(self, coordinate):
        self.coordinate = coordinate


class _Plan:
    """Minimal plan stand-in that reconstructs Tiles from coordinates."""

    def __init__(self, tiles):
        self._by_coord = {t.coordinate: t for t in tiles}

    def tile(self, coordinate):
        return self._by_coord[coordinate]


def _make_window(n, window):
    tiles = [_Tile((i,)) for i in range(n)]
    plan = _Plan(tiles)
    return DeferredReadyWindow(plan, iter(tiles), window=window), tiles, plan


class DeferredReadyWindowTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # Construction validation (L20)
    # ------------------------------------------------------------------

    def test_non_integer_window_raises(self):
        tiles = [_Tile((0,))]
        plan = _Plan(tiles)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            DeferredReadyWindow(plan, iter(tiles), window=1.0)

    def test_zero_window_raises(self):
        tiles = [_Tile((0,))]
        plan = _Plan(tiles)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            DeferredReadyWindow(plan, iter(tiles), window=0)

    # ------------------------------------------------------------------
    # _take_selected ValueError (L33)
    # ------------------------------------------------------------------

    def test_take_selected_bad_coordinate_raises(self):
        drw, tiles, _ = _make_window(3, 2)
        # Pass a coordinate that is not in the ready window
        with self.assertRaisesRegex(ValueError, "selector must return a coordinate"):
            drw.pop_selected((99,))

    # ------------------------------------------------------------------
    # scan_after_blocked: non-ResourceBudgetExceeded exception during
    # deferred-chunk scan restores both deferred queue and current coords (L72-93)
    # ------------------------------------------------------------------

    def test_scan_deferred_non_budget_exception_restores_coordinates(self):
        # 4 tiles; window=2.  Manually defer coords (2,) and (3,) so the
        # deferred chunk is processed first by scan_after_blocked.
        tiles = [_Tile((i,)) for i in range(4)]
        plan = _Plan(tiles)
        drw = DeferredReadyWindow(plan, iter(tiles[:2]), window=2)
        drw._defer([(2,), (3,)])
        initial_ready_coords = [t.coordinate for t in drw.ready]

        boom_error = RuntimeError("unexpected error")

        def selector(candidates):
            raise boom_error

        initial_blocked = ResourceBudgetExceeded("initial window fully blocked")
        with self.assertRaises(RuntimeError) as cm:
            drw.scan_after_blocked(selector, initial_blocked)
        self.assertIs(cm.exception, boom_error)
        # Both deferred coords and original window coords must be re-queued.
        queued = list(drw._deferred)
        for coord in [(2,), (3,)] + initial_ready_coords:
            self.assertIn(coord, queued)

    # ------------------------------------------------------------------
    # scan_after_blocked: non-ResourceBudgetExceeded during future-source
    # scan also restores current coords (L107-110)
    # ------------------------------------------------------------------

    def test_scan_source_non_budget_exception_restores_coordinates(self):
        # window=2, only 4 tiles total.  No pre-existing deferred entries.
        tiles = [_Tile((i,)) for i in range(4)]
        plan = _Plan(tiles)
        drw = DeferredReadyWindow(plan, iter(tiles), window=2)
        # Consume the initial window so ready = [(0,),(1,)] and source still
        # has (2,) and (3,).
        initial_ready_coords = [t.coordinate for t in drw.ready]

        boom_error = RuntimeError("source scan fault")

        def selector(candidates):
            raise boom_error

        initial_blocked = ResourceBudgetExceeded("initial window fully blocked")
        with self.assertRaises(RuntimeError) as cm:
            drw.scan_after_blocked(selector, initial_blocked)
        self.assertIs(cm.exception, boom_error)
        queued = list(drw._deferred)
        for coord in initial_ready_coords:
            self.assertIn(coord, queued)

    # ------------------------------------------------------------------
    # scan_after_blocked: ResourceBudgetExceeded terminates cleanly (L78-93)
    # ------------------------------------------------------------------

    def test_scan_all_blocked_raises_resource_exceeded_with_diagnostics(self):
        tiles = [_Tile((i,)) for i in range(3)]
        plan = _Plan(tiles)
        drw = DeferredReadyWindow(plan, iter(tiles), window=1)
        drw._defer([(1,), (2,)])

        def selector(candidates):
            raise ResourceBudgetExceeded("blocked")

        initial = ResourceBudgetExceeded("window blocked")
        with self.assertRaises(ResourceBudgetExceeded) as cm:
            drw.scan_after_blocked(selector, initial)
        exc = cm.exception
        self.assertGreater(exc.scanned_candidates, 0)
        self.assertGreaterEqual(exc.deferred_queue_peak, 0)
        # Deferred queue cleared after terminal failure.
        self.assertEqual(len(drw._deferred), 0)

    # ------------------------------------------------------------------
    # scan_after_blocked: source iterator itself raises mid-iteration
    # (new guard: candidates = list(islice(...)) wrapped in try/except)
    # ------------------------------------------------------------------

    def test_scan_source_iterator_raises_restores_current_coordinates(self):
        """If the source iterator raises during islice, current_coordinates
        must still be deferred so they are not silently lost."""
        tiles = [_Tile((i,)) for i in range(2)]
        plan = _Plan(tiles)

        boom = RuntimeError("iterator fault")

        def _bad_source():
            yield _Tile((2,))
            raise boom

        drw = DeferredReadyWindow(plan, _bad_source(), window=1)
        # Consume the initial window: ready = [Tile(2,)].
        initial_ready_coords = [t.coordinate for t in drw.ready]

        def selector(candidates):
            raise ResourceBudgetExceeded("blocked")

        initial_blocked = ResourceBudgetExceeded("window blocked")
        with self.assertRaises(RuntimeError) as cm:
            drw.scan_after_blocked(selector, initial_blocked)
        self.assertIs(cm.exception, boom)
        queued = list(drw._deferred)
        for coord in initial_ready_coords:
            self.assertIn(coord, queued)

    # ------------------------------------------------------------------
    # scan_after_blocked: selector returns illegal coordinate in deferred
    # segment — _take_selected ValueError must restore all coordinates
    # ------------------------------------------------------------------

    def test_scan_deferred_bad_selector_return_restores_coordinates(self):
        tiles = [_Tile((i,)) for i in range(4)]
        plan = _Plan(tiles)
        drw = DeferredReadyWindow(plan, iter(tiles[:2]), window=2)
        drw._defer([(2,), (3,)])
        initial_ready_coords = [t.coordinate for t in drw.ready]

        def selector(candidates):
            # Return a coordinate not present in the window.
            return (99,)

        initial_blocked = ResourceBudgetExceeded("window blocked")
        with self.assertRaisesRegex(ValueError, "selector must return a coordinate"):
            drw.scan_after_blocked(selector, initial_blocked)
        queued = list(drw._deferred)
        # Both deferred chunk and original window must be recoverable.
        for coord in [(2,), (3,)] + initial_ready_coords:
            self.assertIn(coord, queued)

    # ------------------------------------------------------------------
    # scan_after_blocked: selector returns illegal coordinate in source
    # segment — same recovery guarantee
    # ------------------------------------------------------------------

    def test_scan_source_bad_selector_return_restores_coordinates(self):
        tiles = [_Tile((i,)) for i in range(4)]
        plan = _Plan(tiles)
        drw = DeferredReadyWindow(plan, iter(tiles), window=2)
        initial_ready_coords = [t.coordinate for t in drw.ready]

        def selector(candidates):
            return (99,)

        initial_blocked = ResourceBudgetExceeded("window blocked")
        with self.assertRaisesRegex(ValueError, "selector must return a coordinate"):
            drw.scan_after_blocked(selector, initial_blocked)
        queued = list(drw._deferred)
        for coord in initial_ready_coords:
            self.assertIn(coord, queued)

    # ------------------------------------------------------------------
    # deferred_peak tracking
    # ------------------------------------------------------------------

    def test_deferred_peak_tracks_high_water_mark(self):
        tiles = [_Tile((i,)) for i in range(5)]
        plan = _Plan(tiles)
        drw = DeferredReadyWindow(plan, iter(tiles), window=2)
        drw._defer([(2,), (3,), (4,)])
        self.assertEqual(drw.deferred_peak, 3)
        drw._deferred.popleft()
        drw._defer([(2,)])
        self.assertEqual(drw.deferred_peak, 3)
