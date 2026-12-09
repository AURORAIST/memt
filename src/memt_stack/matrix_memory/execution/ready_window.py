"""Bounded ready windows with deterministic deferred-candidate scanning.

The normal path remains bounded by the configured window. Only when every
candidate in that window is resource-blocked do we scan deferred and future
coordinates in bounded chunks. Deferred state stores coordinates, not
materialized Tile plans; its high-water mark is exposed for measurement.
"""

from collections import deque
from itertools import islice

from ..errors import ResourceBudgetExceeded


class DeferredReadyWindow:
    """A bounded Tile window with a lightweight coordinate-only deferred queue."""

    def __init__(self, plan, tiles, *, window, reserve=None, release=None, retain_tile=None, release_tile=None):
        if type(window) is not int or window <= 0:
            raise ValueError("ready window must be a positive integer")
        self.plan = plan
        self.window = window
        self._source = iter(tiles)
        self._deferred = deque()
        if (reserve is None) != (release is None):
            raise ValueError("reserve and release must be supplied together")
        self._reserve = reserve
        self._release = release
        self.deferred_peak = 0
        if (retain_tile is None) != (release_tile is None):
            raise ValueError("Tile ownership callbacks must be paired")
        self._retain_tile = retain_tile
        self._release_tile = release_tile
        self._owned = {}
        self.ready = []
        self._retry_coordinate = None
        try:
            self.refill()
        except BaseException:
            self.close()
            raise

    def retain(self, tile):
        if self._retain_tile is not None:
            if tile.coordinate in self._owned:
                raise ValueError("Duplicate retained Tile coordinate")
            self._retain_tile(tile)
            try:
                self._owned[tile.coordinate] = tile
            except BaseException:
                self._release_tile(tile)
                raise
        return tile

    def release_selected(self, tile):
        if self._release_tile is not None:
            owned = self._owned.get(tile.coordinate)
            if owned is not None:
                self._release_tile(owned)
                del self._owned[tile.coordinate]

    def _batch(self, source, count):
        return [self.retain(tile) for tile in islice(source, count)]

    def _take_selected(self, candidates, coordinate):
        coordinate = tuple(coordinate)
        for tile in candidates:
            if tile.coordinate == coordinate:
                return tile
        raise ValueError("selector must return a coordinate from the supplied window")

    def _defer(self, coordinates):
        coordinates = tuple(coordinates)
        for coordinate in coordinates:
            owned = self._owned.get(coordinate)
            if owned is not None:
                self.release_selected(owned)
        if self._reserve is not None and not self._reserve(len(coordinates)):
            raise ResourceBudgetExceeded("Deferred Tile metadata budget exhausted")
        self._deferred.extend(coordinates)
        self.deferred_peak = max(self.deferred_peak, len(self._deferred))

    def _take_deferred(self):
        coordinate = self._deferred.popleft()
        if self._release is not None:
            self._release(1)
        return coordinate

    def close(self):
        count = len(self._deferred)
        self._deferred.clear()
        self.ready.clear()
        if self._retry_coordinate is not None:
            self._retry_coordinate = None
            if self._release is not None:
                self._release(1)
        for tile in tuple(self._owned.values()):
            self.release_selected(tile)
        if self._release is not None:
            self._release(count)

    def refill(self):
        """Refill the active window from deferred coordinates, then the source."""
        while len(self.ready) < self.window:
            if self._retry_coordinate is not None:
                coordinate = self._retry_coordinate
                self._retry_coordinate = None
                if self._release is not None:
                    self._release(1)
                tile = self.plan.tile(coordinate)
            elif self._deferred:
                tile = self.plan.tile(self._take_deferred())
            else:
                try:
                    tile = next(self._source)
                except StopIteration:
                    break
            try:
                self.ready.append(self.retain(tile))
            except ResourceBudgetExceeded:
                if not self.ready or self._retain_tile is None:
                    raise
                # Keep the consumed coordinate, not the failed full plan.
                # A failed coordinate reservation is fatal, never silently lost.
                if self._reserve is not None and not self._reserve(1):
                    raise
                self._retry_coordinate = tile.coordinate
                self.window = len(self.ready)
                break

    def pop_selected(self, coordinate):
        """Remove a selected active Tile and refill the bounded window."""
        selected = self._take_selected(self.ready, coordinate)
        self.ready.remove(selected)
        if self._retain_tile is None:
            self.refill()
        return selected

    def scan_after_blocked(self, selector, initial_error):
        """Find a feasible Tile outside the current window after it fully blocks.

        The old deferred queue is scanned once, in bounded chunks, followed by
        not-yet-seen source Tiles. Blocked candidates are rotated to the tail.
        This gives every deferred coordinate a chance after resource state
        changes, without materializing the entire remaining plan as Tile plans.
        """
        current_coordinates = [tile.coordinate for tile in self.ready]
        self.ready.clear()
        # Drop full plans before scanning; keep their coordinates for deferral.
        for coordinate in current_coordinates:
            owned = self._owned.get(coordinate)
            if owned is not None:
                self.release_selected(owned)
        last_error = initial_error
        scanned = 0

        if self._retry_coordinate is not None:
            self._deferred.appendleft(self._retry_coordinate)
            self._retry_coordinate = None
        deferred_remaining = len(self._deferred)
        while deferred_remaining:
            count = min(self.window, deferred_remaining)
            coordinates = [self._take_deferred() for _ in range(count)]
            candidates = [self.retain(self.plan.tile(coordinate)) for coordinate in coordinates]
            try:
                selected_coordinate = selector(tuple(candidates))
                selected = self._take_selected(candidates, selected_coordinate)
            except ResourceBudgetExceeded as exc:
                last_error = exc
                self._defer(coordinates)
                scanned += count
                deferred_remaining -= count
                continue
            except BaseException:
                self._defer(coordinates)
                self._defer(current_coordinates)
                raise
            self._defer(
                tile.coordinate for tile in candidates if tile is not selected
            )
            self._defer(current_coordinates)
            scanned += count
            return selected, scanned

        while True:
            try:
                candidates = self._batch(self._source, self.window)
            except BaseException:
                self._defer(current_coordinates)
                raise
            if not candidates:
                break
            coordinates = [tile.coordinate for tile in candidates]
            try:
                selected_coordinate = selector(tuple(candidates))
                selected = self._take_selected(candidates, selected_coordinate)
            except ResourceBudgetExceeded as exc:
                last_error = exc
                self._defer(coordinates)
                scanned += len(candidates)
                continue
            except BaseException:
                self._defer(coordinates)
                self._defer(current_coordinates)
                raise
            self._defer(
                tile.coordinate for tile in candidates if tile is not selected
            )
            self._defer(current_coordinates)
            scanned += len(candidates)
            return selected, scanned

        self._defer(current_coordinates)
        error = ResourceBudgetExceeded(
            "No resource-feasible Tile exists in the remaining plan after "
            f"scanning {scanned} deferred/future candidate(s); "
            f"last window obstruction: {last_error}"
        )
        error.scanned_candidates = scanned
        error.deferred_queue_peak = self.deferred_peak
        # No candidate can be executed to make progress. Release the retained
        # coordinates immediately instead of holding the full queue in traceback.
        self.close()
        raise error from last_error
