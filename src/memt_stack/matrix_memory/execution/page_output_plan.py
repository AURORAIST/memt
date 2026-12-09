"""Experimental semantic-to-physical plan for independent full-page outputs.

Unlike AccessPlan.for_map, input regions may have different shapes, layouts,
and ranks. Adapters declare the dependency; GMMR resolves the physical
PageVersions. This is a plan, not an executor or proof of operator algebra.
"""

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from .._internal import host_window
from ..core.descriptor import MatrixDescriptor
from ..core.page_resolver import PageResolver, iter_coordinates
from ..core.region import Region
from ..errors import ResourceBudgetExceeded, StreamingPlanError
from .streaming import AccessPlan


@dataclass(frozen=True)
class ReadRegion:
    source: int
    region: Region


class PageOutputDecomposition(Protocol):
    """Independent output pages reading only frozen inputs.

    Implementations must be deterministic and side-effect free. They certify
    mathematical legality and fully initialize each output Page. A rejected
    layout must raise, not silently shrink a semantic dependency.
    """

    def validate_output(self, descriptor: MatrixDescriptor) -> None: ...

    def read_regions(self, output: Region) -> Sequence[ReadRegion]: ...

    def workspace_bytes(self, output: Region) -> int: ...


@dataclass(frozen=True)
class BoundSource:
    handle: object
    snapshot: object


@dataclass(frozen=True)
class InputPage:
    source: int
    coordinate: tuple[int, ...]
    page_version_id: str
    region: Region
    dtype: str
    byte_length: int


@dataclass(frozen=True)
class ReadFragment:
    """Map one declared logical read into one immutable physical Page."""
    read_index: int
    page_index: int
    page_local_region: Region
    read_local_region: Region


@dataclass(frozen=True)
class PageTilePlan:
    coordinate: tuple[int, ...]
    output: Region
    reads: tuple[ReadRegion, ...]
    input_pages: tuple[InputPage, ...]
    fragments: tuple[ReadFragment, ...]
    input_bytes: int
    output_bytes: int
    workspace_bytes: int
    minimum_pool_bytes: int


@dataclass(frozen=True)
class PagePlanSummary:
    tile_count: int
    max_input_bytes: int
    max_output_bytes: int
    max_workspace_bytes: int
    minimum_pool_bytes: int


class PageOutputPlan:
    """Lazy planner; caller owns source snapshots for its entire lifetime.

    All output Pages are covered exactly once in deterministic order.
    Whole input Pages are charged, even for a small intersecting read.
    Repeated PageVersion IDs within one tile share a single physical input.
    Input leases, output and one workspace are assumed simultaneously live.
    """

    def __init__(self, runtime, sources, output, policy):
        runtime._ensure_open()
        if runtime.budget is None or runtime.device_residency is None:
            raise StreamingPlanError("PageOutputPlan needs a managed DevicePool")
        if not isinstance(output, MatrixDescriptor):
            raise TypeError("output must be a MatrixDescriptor")
        self.runtime = runtime
        self.sources = tuple(sources)
        self.output = output
        self.policy = policy
        if any(not isinstance(s, BoundSource) for s in self.sources):
            raise TypeError("sources must be BoundSource values")
        if any(s.handle._runtime is not runtime for s in self.sources):
            raise ValueError("All sources must belong to this Runtime")
        with runtime._metadata_lock:
            self._descriptors = tuple(s.handle.descriptor(s.snapshot) for s in self.sources)
            self._segments = tuple(
                runtime.manifest_store.get_segment(
                    runtime.manifest_store.get_manifest(s.snapshot.manifest_id).segment_version_id
                ).segment_id for s in self.sources
            )
        policy.validate_output(output)

    def tile(self, coordinate, *, _metadata_allowance=None):
        runtime = self.runtime
        runtime._ensure_open()
        coordinate = tuple(coordinate)
        output = self.output.page_valid_region(coordinate)
        # Bound each individual plan before extending its retained lists.
        # This is an admission ceiling, not a lifetime reservation.
        with runtime._metadata_lock:
            if _metadata_allowance is None:
                metadata_limit = max(0, runtime.budget.cached_metadata_entries
                                     - runtime._metadata_entry_count())
            else:
                # Internal protected path owns this entry reservation for the
                # entire lifetime of the Tile; do not charge it twice.
                if type(_metadata_allowance) is not int or _metadata_allowance < 0:
                    raise ValueError("invalid reserved Tile metadata allowance")
                metadata_limit = _metadata_allowance
        def check_entries(count):
            if count > metadata_limit:
                raise ResourceBudgetExceeded("Tile dependency metadata exceeds available entry budget")
        reads_list = []
        for read in self.policy.read_regions(output):
            check_entries(len(reads_list) + 1)
            reads_list.append(read)
        reads = tuple(reads_list)
        del reads_list
        workspace = self.policy.workspace_bytes(output)
        if type(workspace) is not int or workspace < 0:
            raise ValueError("workspace_bytes must be a nonnegative integer")
        pages = []
        fragments = []
        seen = {}
        input_bytes = 0
        pool = runtime.device_pool
        residency = runtime.device_residency
        with runtime._metadata_lock:
            for binding, descriptor in zip(self.sources, self._descriptors, strict=True):
                if binding.handle.descriptor(binding.snapshot) != descriptor:
                    raise StreamingPlanError("Bound source descriptor changed")
            for index, read in enumerate(reads):
                if (
                    not isinstance(read, ReadRegion)
                    or type(read.source) is not int
                    or not 0 <= read.source < len(self.sources)
                    or not isinstance(read.region, Region)
                    or read.region.is_empty
                ):
                    raise ValueError("Invalid declared read region")
                binding = self.sources[read.source]
                descriptor = self._descriptors[read.source]
                for frag in PageResolver.iter_resolve(
                    binding.handle.object_id, self._segments[read.source],
                    read.region, descriptor,
                ):
                    coord = frag.page_key.coordinate
                    version = binding.handle._resolve_page_version(coord, binding.snapshot)
                    key = version.page_version_id
                    if key not in seen:
                        size = version.valid_region.size * np.dtype(version.dtype).itemsize
                        input_bytes += size
                        if input_bytes > residency.capacity_bytes or input_bytes > pool.capacity_bytes:
                            raise StreamingPlanError("Declared dependency Pages exceed residency capacity")
                        check_entries(len(reads) + 2 * (len(pages) + 1) + len(fragments))
                        seen[key] = len(pages)
                        pages.append(InputPage(
                            read.source, coord, key, version.valid_region, version.dtype, size
                        ))
                    check_entries(len(reads) + 2 * len(pages) + len(fragments) + 1)
                    fragments.append(ReadFragment(
                        index, seen[key], frag.page_local_region, frag.output_region
                    ))
        output_bytes = output.size * self.output.itemsize
        sizes = [p.byte_length for p in pages] + [output_bytes, workspace]
        aligns = [np.dtype(p.dtype).alignment for p in pages]
        aligns += [np.dtype(self.output.dtype).alignment, 1]
        # Fixed allocation order: unique inputs, candidate, workspace.
        # Like AccessPlan, this assumes a fresh unfragmented pool.
        minimum = AccessPlan._align_requirement(sizes, pool.alignment, aligns)
        if minimum > pool.capacity_bytes:
            raise StreamingPlanError(
                f"Tile {coordinate} requires {minimum} pool bytes; capacity is {pool.capacity_bytes}"
            )
        window = host_window(runtime)
        if 4 * output_bytes + min(64 << 10, window // 4) > window:
            raise StreamingPlanError("Candidate Page exceeds R2a Host window")
        tile = PageTilePlan(
            coordinate, output, reads, tuple(pages), tuple(fragments),
            input_bytes, output_bytes, workspace, minimum,
        )
        validator = getattr(self.policy, 'validate_tile', None)
        if validator is not None:
            validator(tile)
        return tile

    def iter_tiles(self):
        axes = self.output.layout.axis_order
        for values in iter_coordinates(*(range(self.output.page_grid[a]) for a in axes)):
            coordinate = [0] * self.output.rank
            for axis, value in zip(axes, values, strict=True):
                coordinate[axis] = value
            yield self.tile(tuple(coordinate))

    def preflight(self):
        """Validate all tiles without allocating device buffers or staging data."""
        count = inputs = outputs = scratch = minimum = 0
        for tile in self.iter_tiles():
            count += 1
            inputs = max(inputs, tile.input_bytes)
            outputs = max(outputs, tile.output_bytes)
            scratch = max(scratch, tile.workspace_bytes)
            minimum = max(minimum, tile.minimum_pool_bytes)
        return PagePlanSummary(count, inputs, outputs, scratch, minimum)
