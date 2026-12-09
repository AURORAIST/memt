"""Read-only resource obstruction checks for bounded Page execution.

The observation is optimistic: unrelated evictable replicas may be reclaimed,
but Pages required by the candidate remain resident. A passing candidate is
not guaranteed to allocate because another owner can change the pool afterward.
"""
from dataclasses import dataclass, field
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np


@dataclass(frozen=True)
class ResourceObservation:
    alignment: int
    reclaimable_ranges: tuple[tuple[int, int], ...]
    protected_bytes: int
    protected_resident_bytes: int
    residency_capacity_bytes: int
    fixed_inputs: frozenset[str]
    valid_versions: frozenset[str]
    evictable_ranges: tuple[tuple[str, int, int], ...] = ()
    # Build the PageVersion -> allocation index once per observation, not once
    # per candidate Tile. The mapping is immutable for the lifetime of the
    # snapshot and safe to share across all obstruction checks in its window.
    evictable_by_version: Mapping[str, tuple[int, int]] | None = field(
        default=None, repr=False, compare=False
    )
    _available_versions: frozenset[str] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self):
        index = (
            {
                version: (offset, length)
                for version, offset, length in self.evictable_ranges
            }
            if self.evictable_by_version is None
            else dict(self.evictable_by_version)
        )
        object.__setattr__(self, "evictable_by_version", MappingProxyType(index))
        available = (
            self.valid_versions | self.fixed_inputs
            if self._available_versions is None
            else frozenset(self._available_versions)
        )
        object.__setattr__(self, "_available_versions", available)

    @property
    def available_bytes(self):
        return sum(length for _, length in self.reclaimable_ranges)

    @property
    def available_versions(self):
        """VALID or UPLOADING versions already backed by a live allocation."""
        return self._available_versions

    @staticmethod
    def _remove_range(ranges, offset, length):
        end = offset + length
        for index, (start, size) in enumerate(ranges):
            stop = start + size
            if start <= offset and end <= stop:
                replacement = []
                if start < offset:
                    replacement.append((start, offset - start))
                if end < stop:
                    replacement.append((end, stop - end))
                ranges[index:index + 1] = replacement
                return True
        return False

    @staticmethod
    def _allocate_best_fit(ranges, size, alignment):
        """Mirror DevicePool's deterministic best-fit aligned allocation."""
        best = None
        for index, (start, length) in enumerate(ranges):
            aligned = (start + alignment - 1) // alignment * alignment
            prefix = aligned - start
            if prefix + size > length:
                continue
            key = (length, start)
            if best is None or key < best[0]:
                best = (key, index, start, length, aligned)
        if best is None:
            return False
        _, index, start, length, aligned = best
        end = aligned + size
        replacement = []
        if aligned > start:
            replacement.append((start, aligned - start))
        if end < start + length:
            replacement.append((end, start + length - end))
        ranges[index:index + 1] = replacement
        return True

    def obstruction(self, tile, output_dtype, scratch_layout=None):
        """Return a known current-ownership obstruction, or None if not ruled out."""
        evictable = self.evictable_by_version
        ranges = list(self.reclaimable_ranges)
        absent_inputs = []
        required_evictable_bytes = 0
        seen = set()
        for page in tile.input_pages:
            version = page.page_version_id
            if version in seen or version in self.fixed_inputs:
                continue
            seen.add(version)
            resident = evictable.get(version)
            if resident is not None:
                offset, length = resident
                if not self._remove_range(ranges, offset, length):
                    return "stale evictable Page range"
                required_evictable_bytes += length
            else:
                absent_inputs.append((page.byte_length, np.dtype(page.dtype).alignment))

        if (self.protected_resident_bytes + required_evictable_bytes
                + sum(size for size, _ in absent_inputs) > self.residency_capacity_bytes):
            return "residency capacity"

        requests = list(absent_inputs)
        requests.extend(((tile.output_bytes, np.dtype(output_dtype).alignment),
                         (tile.workspace_bytes, 1)))
        if scratch_layout is not None:
            requests.append((scratch_layout.arena_bytes, scratch_layout.alignment))
        requests = [(size, max(align, self.alignment)) for size, align in requests if size]
        if sum(size for size, _ in requests) > sum(length for _, length in ranges):
            return "pool capacity"
        for size, alignment in requests:
            if not self._allocate_best_fit(ranges, size, alignment):
                return "aligned joint allocation"
        return None


def observe_resources(manager):
    """Capture consistent allocator and residency metadata without changing LRU.

    Use the existing manager -> pool lock order. Unowned free ranges and
    evictable VALID replicas form an optimistic free space. Candidate-required
    evictable replicas are put back into the fixed footprint during scoring.
    Everything else, including pending Events, is protected for this snapshot.
    """
    pool = manager.pool
    with manager._lock, pool._lock:
        manager._ensure_open()
        pool._ensure_open()
        evictable = set()
        evictable_ranges = []
        fixed_inputs = set()
        valid = set()
        protected_resident = 0
        for version, record in manager._records.items():
            buffer = record.buffer
            key = buffer.allocation_id
            allocation = pool._allocations.get(key)
            if allocation is None or allocation.generation != buffer.generation:
                continue
            live = not buffer.closed and key not in pool._release_requested
            if record.state == "VALID" and live:
                valid.add(version)
                if (version in manager._lru and not record.active_leases
                        and not pool._allocation_leases.get(key)):
                    evictable.add(key)
                    evictable_ranges.append((version, allocation.offset, allocation.length))
                    continue
            protected_resident += allocation.length
            if live and record.state in ("VALID", "UPLOADING"):
                fixed_inputs.add(version)
        # Backed private outputs are physical reclaim opportunities, never
        # published versions or input-cache hits.
        for record in manager._backed_candidates.values():
            if manager._candidate_reclaimable_locked(record):
                evictable.add(record.buffer.allocation_id)
        fixed = sorted((a.offset, a.length) for key, a in pool._allocations.items()
                       if key not in evictable)
        free = []
        cursor = 0
        for start, length in fixed:
            if cursor < start:
                free.append((cursor, start - cursor))
            cursor = start + length
        if cursor < pool.capacity_bytes:
            free.append((cursor, pool.capacity_bytes - cursor))
        return ResourceObservation(
            pool.alignment, tuple(free), sum(n for _, n in fixed),
            protected_resident, manager.capacity_bytes, frozenset(fixed_inputs),
            frozenset(valid), tuple(sorted(evictable_ranges)),
        )
