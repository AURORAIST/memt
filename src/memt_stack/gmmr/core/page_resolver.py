from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

from .descriptor import MatrixDescriptor
from .metadata import PageKey
from .region import Region


def iter_coordinates(*axes: range):
    """Lexicographic Cartesian product of ranges using O(rank) state."""
    if not axes:
        yield ()
        return
    if any(len(axis) == 0 for axis in axes):
        return
    indices = [0] * len(axes)
    while True:
        yield tuple(axis[i] for axis, i in zip(axes, indices))
        for dim in range(len(axes) - 1, -1, -1):
            indices[dim] += 1
            if indices[dim] < len(axes[dim]):
                break
            indices[dim] = 0
        else:
            return


@dataclass(frozen=True)
class PageInfo:
    page_key: PageKey
    valid_region: Region


@dataclass(frozen=True)
class PageFragment:
    page_key: PageKey
    global_region: Region
    page_local_region: Region
    output_region: Region


class PageResolver:
    """Deterministic resolver for dense, axis-aligned, rank-N page grids."""

    @staticmethod
    def enumerate_pages(
        object_id: str,
        segment_id: str,
        descriptor: MatrixDescriptor,
    ) -> Iterator[PageInfo]:
        if not object_id or not segment_id:
            raise ValueError("object_id and segment_id must be non-empty")

        grid = descriptor.page_grid
        if any(dim == 0 for dim in grid):
            return

        for coordinate in iter_coordinates(*(range(dim) for dim in grid)):
            key = PageKey(object_id, segment_id, tuple(coordinate))
            yield PageInfo(key, descriptor.page_valid_region(tuple(coordinate)))

    @staticmethod
    def iter_resolve(
        object_id: str,
        segment_id: str,
        region: Region,
        descriptor: MatrixDescriptor,
    ) -> Iterator[PageFragment]:
        """Yield page intersections lazily in deterministic coordinate order."""
        if region.rank != descriptor.rank:
            raise ValueError("region rank does not match descriptor rank")
        region.validate_within(descriptor.shape)
        if region.is_empty:
            return

        page_ranges = []
        for start, stop, page_dim in zip(
            region.starts, region.stops, descriptor.page_shape
        ):
            first = start // page_dim
            last_exclusive = ((stop - 1) // page_dim) + 1
            page_ranges.append(range(first, last_exclusive))

        for coordinate in iter_coordinates(*page_ranges):
            page_starts = tuple(
                coord * page_dim
                for coord, page_dim in zip(coordinate, descriptor.page_shape)
            )
            page_valid = descriptor.page_valid_region(tuple(coordinate))

            global_starts = tuple(
                max(req_start, page_start)
                for req_start, page_start in zip(region.starts, page_starts)
            )
            global_stops = tuple(
                min(req_stop, page_stop)
                for req_stop, page_stop in zip(region.stops, page_valid.stops)
            )

            global_region = Region(global_starts, global_stops)
            local_region = Region(
                tuple(s - p for s, p in zip(global_starts, page_starts)),
                tuple(s - p for s, p in zip(global_stops, page_starts)),
            )
            output_region = Region(
                tuple(s - r for s, r in zip(global_starts, region.starts)),
                tuple(s - r for s, r in zip(global_stops, region.starts)),
            )

            yield PageFragment(
                page_key=PageKey(object_id, segment_id, tuple(coordinate)),
                global_region=global_region,
                page_local_region=local_region,
                output_region=output_region,
            )

    @staticmethod
    def resolve(
        object_id: str,
        segment_id: str,
        region: Region,
        descriptor: MatrixDescriptor,
    ) -> Tuple[PageFragment, ...]:
        """Materializing compatibility API; use iter_resolve for streaming."""
        return tuple(
            PageResolver.iter_resolve(object_id, segment_id, region, descriptor)
        )
