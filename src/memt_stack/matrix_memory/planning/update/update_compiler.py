"""Pure geometry compiler for snapshot-bound dynamic matrix updates.

No allocation, payload access or publication occurs here. Consumers must
validate the base snapshot and execute declared transitions transactionally.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Iterator, Literal

from ...core.descriptor import MatrixDescriptor
from ...core.page_resolver import iter_coordinates
from ...core.region import Region


def _intersection(a: Region, b: Region) -> Region:
    starts = tuple(max(x, y) for x, y in zip(a.starts, b.starts))
    stops = tuple(max(s, min(x, y)) for s, x, y in zip(starts, a.stops, b.stops))
    return Region(starts, stops)


def _subtract(a: Region, b: Region) -> tuple[Region, ...]:
    """Disjoint rectangles covering a minus b, at most twice the rank."""
    overlap = _intersection(a, b)
    if overlap.is_empty:
        return () if a.is_empty else (a,)
    starts, stops = list(a.starts), list(a.stops)
    result = []
    for axis in range(a.rank):
        if starts[axis] < overlap.starts[axis]:
            end = stops.copy()
            end[axis] = overlap.starts[axis]
            result.append(Region(tuple(starts), tuple(end)))
            starts[axis] = overlap.starts[axis]
        if stops[axis] > overlap.stops[axis]:
            begin = starts.copy()
            begin[axis] = overlap.stops[axis]
            result.append(Region(tuple(begin), tuple(stops)))
            stops[axis] = overlap.stops[axis]
    return tuple(result)


def _coordinates(grid):
    return iter_coordinates(*(range(n) for n in grid))


def _inside(coordinate, grid):
    return len(coordinate) == len(grid) and all(0 <= c < n for c, n in zip(coordinate, grid))


@dataclass(frozen=True)
class UpdateSpec:
    """Geometry only: writes are explicit disjoint dense logical regions.

    Sparse coordinates are normalized to singleton writes per target page.
    Algorithm-specific read dependencies require a later extension.
    fill_new declares initialization of otherwise unwritten newly exposed cells.
    """
    target: MatrixDescriptor
    writes: tuple[Region, ...] = ()
    fill_new: bool = False
    sparse: tuple[tuple[int, ...], ...] = ()
    _full_page_writes: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.target, MatrixDescriptor):
            raise TypeError("target must be MatrixDescriptor")
        if type(self.fill_new) is not bool:
            raise TypeError("fill_new must be bool")
        writes = tuple(Region(tuple(r.starts), tuple(r.stops)) for r in self.writes)
        full_pages = set()
        all_full = True
        for region in writes:
            region.validate_within(self.target.shape)
            if region.is_empty:
                raise ValueError("empty write region")
            q = tuple(a // p for a, p in zip(region.starts, self.target.page_shape))
            if region != self.target.page_valid_region(q):
                all_full = False
            elif q in full_pages:
                raise ValueError("overlapping write regions")
            else:
                full_pages.add(q)
        if not all_full:
            # Sweep first axis; only intersecting intervals need rank-N checks.
            active = []
            for region in sorted(writes, key=lambda r: r.starts[0]):
                active = [r for r in active if r.stops[0] > region.starts[0]]
                if any(not _intersection(region, r).is_empty for r in active):
                    raise ValueError("overlapping write regions")
                active.append(region)
        object.__setattr__(self, "_full_page_writes", all_full)
        sparse = tuple(tuple(q) for q in self.sparse)
        seen = set()
        for q in sparse:
            if len(q) != self.target.rank or any(
                type(c) is not int or c < 0 or c >= n
                for c, n in zip(q, self.target.shape)
            ):
                raise ValueError("sparse coordinate outside target")
            if q in seen:
                raise ValueError("duplicate sparse coordinate")
            if (tuple(c // p for c, p in zip(q, self.target.page_shape)) in full_pages
                    if all_full else any(all(a <= c < b for a, c, b in zip(w.starts, q, w.stops))
                                         for w in writes)):
                raise ValueError("sparse coordinate overlaps dense write")
            seen.add(q)
        object.__setattr__(self, "sparse", tuple(sorted(sparse, key=lambda q: (
            tuple(c // p for c, p in zip(q, self.target.page_shape)), q))))
        object.__setattr__(self, "writes", tuple(sorted(writes, key=lambda r: r.starts)) if all_full else writes)


class _SparseLookup:
    def __init__(self, spec):
        self.spec = spec

    def get(self, coordinate, default=()):
        points = self.spec.sparse
        shape = self.spec.target.page_shape
        key = lambda point: tuple(c // p for c, p in zip(point, shape))
        start = bisect_left(points, coordinate, key=key)
        if start == len(points) or key(points[start]) != coordinate:
            return default
        def regions():
            for i in range(start, len(points)):
                point = points[i]
                if key(point) != coordinate:
                    break
                yield Region(point, tuple(c + 1 for c in point))
        return regions()


@dataclass(frozen=True)
class PageTransition:
    coordinate: tuple[int, ...]
    kind: Literal["INHERIT", "PRODUCE", "MERGE", "DROP"]
    old_region: Region | None
    new_region: Region | None
    writes: tuple[Region, ...] = ()
    preserve: tuple[Region, ...] = ()
    initialize: tuple[Region, ...] = ()
    source_fragments: tuple[tuple[tuple[int, ...], Region], ...] = ()


@dataclass(frozen=True)
class UpdatePlan:
    """Geometry plan labeled by base manifest; not an execution authorization."""
    base_manifest_id: str
    base: MatrixDescriptor
    spec: UpdateSpec

    def sparse_index(self):
        """Compatibility view: binary search the normalized declaration.

        No duplicated per-point dictionary or singleton Region list is retained.
        """
        return _SparseLookup(self.spec)

    def transition_at(self, coordinate, *, sparse_index=None) -> PageTransition:
        """Reconstruct one target transition without scanning the matrix."""
        q = tuple(coordinate)
        target = self.spec.target
        new = target.page_valid_region(q)
        same_layout = self.base.page_shape == target.page_shape and self.base.layout == target.layout
        old = self.base.page_valid_region(q) if same_layout and _inside(q, self.base.page_grid) else None
        old_extent = Region.full(self.base.shape)
        index = self.sparse_index() if sparse_index is None else sparse_index
        if self.spec._full_page_writes:
            declared = self.spec.writes
            pos = bisect_left(declared, new.starts, key=lambda r: r.starts)
            writes = (new,) if pos < len(declared) and declared[pos] == new else ()
        else:
            writes = tuple(r for w in self.spec.writes
                           if not (r := _intersection(new, w)).is_empty)
        writes += tuple(index.get(q, ()))
        remaining = (new,)
        for w in writes:
            remaining = tuple(piece for r in remaining for piece in _subtract(r, w))
        preserve = tuple(p for r in remaining
                         if not (p := _intersection(r, old_extent)).is_empty)
        initialize = tuple(p for r in remaining for p in _subtract(r, old_extent))
        if old == new and not writes:
            kind = "INHERIT"
        elif preserve:
            kind = "MERGE"
        else:
            kind = "PRODUCE"
        fragments = []
        if kind == "MERGE":
            from ...core.page_resolver import PageResolver
            for region in preserve:
                for fragment in PageResolver.iter_resolve(
                    "geometry", "base", region, self.base
                ):
                    fragments.append((fragment.page_key.coordinate, fragment.global_region))
        return PageTransition(q, kind, old, new, writes, preserve, initialize, tuple(fragments))

    def transitions(self) -> Iterator[PageTransition]:
        target = self.spec.target
        old_grid, new_grid = self.base.page_grid, target.page_grid
        same_layout = self.base.page_shape == target.page_shape and self.base.layout == target.layout
        index = self.sparse_index()
        for q in _coordinates(new_grid):
            yield self.transition_at(q, sparse_index=index)
        for q in _coordinates(old_grid):
            if not same_layout or not _inside(q, new_grid):
                yield PageTransition(q, "DROP", self.base.page_valid_region(q), None)


def compile_update(spec: UpdateSpec, base: MatrixDescriptor, *,
                   base_manifest_id: str) -> UpdatePlan:
    """Validate geometry without allocating a full page-transition table.

    The caller must bind base_manifest_id to a real immutable snapshot.
    Layout changes must advance the layout epoch.
    """
    if not isinstance(spec, UpdateSpec) or not isinstance(base, MatrixDescriptor):
        raise TypeError("expected UpdateSpec and MatrixDescriptor")
    if not isinstance(base_manifest_id, str) or not base_manifest_id:
        raise ValueError("base manifest identity required")
    target = spec.target
    if base.rank != target.rank or base.dtype != target.dtype:
        raise ValueError("rank/dtype change requires a separate operator")
    if base.page_shape != target.page_shape or base.layout != target.layout:
        if target.layout.layout_epoch <= base.layout.layout_epoch:
            raise ValueError("relayout requires an increased layout epoch")
    if not spec.fill_new:
        for new_region in _subtract(Region.full(target.shape), Region.full(base.shape)):
            covered = sum(_intersection(new_region, w).size for w in spec.writes)
            covered += sum(all(a <= c < b for a, c, b in
                               zip(new_region.starts, q, new_region.stops))
                           for q in spec.sparse)
            if covered != new_region.size:
                raise ValueError("new cells require explicit writes or initialization")
    return UpdatePlan(base_manifest_id, base, spec)


@dataclass(frozen=True)
class BoundUpdatePlan:
    """Plan bound to a caller-owned live Snapshot; does not own its lifetime."""
    geometry: UpdatePlan
    handle: object
    snapshot: object
    identity: tuple[str, str, str, int]

    def _validate(self):
        snap = self.snapshot
        actual = (snap.runtime_id, snap.object_id, snap.manifest_id, snap.generation)
        if (snap.closed or actual != self.identity
                or not self.handle._runtime.snapshot_manager.is_active(snap)):
            raise ValueError("update snapshot is closed or changed")
        if self.handle.descriptor(snap) != self.geometry.base:
            raise ValueError("update base descriptor changed")

    def transitions(self):
        """Resolve preservation dependencies lazily to immutable PageVersion IDs."""
        for transition in self.geometry.transitions():
            with self.handle._runtime._metadata_lock:
                self._validate()
                coordinates = dict.fromkeys(q for q, _ in transition.source_fragments)
                if transition.kind == "INHERIT":
                    coordinates[transition.coordinate] = None
                versions = tuple(
                    (q, self.handle._resolve_page_version(q, self.snapshot).page_version_id)
                    for q in coordinates
                )
            yield transition, versions

    def validate_transaction(self, transaction):
        """Check the transaction's captured base, not a racy current-root read."""
        with self.handle._runtime._metadata_lock:
            self._validate()
            transaction._ensure_open()
            snap = transaction.base_snapshot
            actual = (snap.runtime_id, snap.object_id, snap.manifest_id, snap.generation)
            if transaction.runtime is not self.handle._runtime or actual != self.identity:
                raise ValueError("transaction does not match update plan base")
            if transaction.base_descriptor != self.geometry.base:
                raise ValueError("transaction base descriptor mismatch")


def compile_snapshot_update(spec: UpdateSpec, handle, snapshot) -> BoundUpdatePlan:
    """Bind geometry to an existing Snapshot. Caller must keep it open."""
    from ...core.runtime import MemoryHandle
    from ...core.snapshot import Snapshot

    if not isinstance(handle, MemoryHandle) or not isinstance(snapshot, Snapshot):
        raise TypeError("expected MemoryHandle and Snapshot")
    with handle._runtime._metadata_lock:
        # Validate the Snapshot's declared owner before asking this Runtime's
        # registry. A valid Snapshot from another object/Runtime is not an
        # unregistered local Snapshot; preserve the ownership error contract.
        handle._validate_snapshot(snapshot)
        base = handle.descriptor(snapshot)
        identity = (snapshot.runtime_id, snapshot.object_id,
                    snapshot.manifest_id, snapshot.generation)
        geometry = compile_update(spec, base, base_manifest_id=snapshot.manifest_id)
        return BoundUpdatePlan(geometry, handle, snapshot, identity)
