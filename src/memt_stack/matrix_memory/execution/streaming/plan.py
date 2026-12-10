# 流式执行计划：Tile 访问、依赖区域与按字节核算的 AccessPlan。

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import prod
from typing import Any, Optional, Protocol, Sequence

import numpy as np

from ...core.descriptor import MatrixDescriptor
from ...core.region import Region
from ...errors import StreamingPlanError


@dataclass(frozen=True)
class TileAccess:
    """One logical tile in a sequential execution plan."""

    coordinate: tuple[int, ...]
    region: Region
    input_bytes: tuple[int, ...]
    output_bytes: int


@dataclass(frozen=True)
class HaloRegion:
    """A requested dependency Region that may extend outside the matrix."""

    starts: tuple[int, ...]
    stops: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "starts", tuple(self.starts))
        object.__setattr__(self, "stops", tuple(self.stops))
        if not self.starts or len(self.starts) != len(self.stops):
            raise ValueError("HaloRegion starts/stops must have the same non-zero rank")
        if any(stop < start for start, stop in zip(self.starts, self.stops)):
            raise ValueError("each HaloRegion dimension must satisfy start <= stop")

    @property
    def rank(self) -> int:
        return len(self.starts)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(stop - start for start, stop in zip(self.starts, self.stops))

    @property
    def is_empty(self) -> bool:
        return any(start == stop for start, stop in zip(self.starts, self.stops))


@dataclass(frozen=True)
class DependencyInput:
    """One extra read a Tile declared, already clipped to the matrix bounds."""

    requested_region: HaloRegion
    content_region: Region
    values: Optional[np.ndarray]


@dataclass(frozen=True)
class AccessPlan:
    """Lazy, byte-accounted plan for a page-wise map or reduction.

    The plan does not materialize a list of every Page. It stores only matrix
    descriptors and generates TileAccess records on demand. ``minimum_pool_bytes``
    is the capacity needed for the planned simultaneously-live input, output and
    workspace buffers in a fresh, unfragmented pool, including alignment gaps.
    Existing fragmentation or unrelated external pool allocations can still
    cause a later allocation to fail explicitly.
    """

    input_descriptors: tuple[MatrixDescriptor, ...]
    output_descriptor: Optional[MatrixDescriptor]
    workspace_bytes: int
    tile_count: int
    max_input_page_bytes: tuple[int, ...]
    max_output_page_bytes: int
    minimum_pool_bytes: int
    pool_capacity_bytes: int
    residency_capacity_bytes: int
    alignment: int
    operation_kind: str
    pipeline_depth: int = 1

    @staticmethod
    def _align_requirement(sizes: Sequence[int], alignment: int, buffer_alignments: Sequence[int]) -> int:
        offset = 0
        for size, requested_alignment in zip(sizes, buffer_alignments):
            if size:
                required = max(alignment, requested_alignment)
                offset += (-offset) % required + size
        return offset

    @classmethod
    def for_map(
        cls,
        input_descriptors: Sequence[MatrixDescriptor],
        output_descriptor: MatrixDescriptor,
        *,
        workspace_bytes: int,
        pool_capacity_bytes: int,
        residency_capacity_bytes: int,
        alignment: int,
        pipeline_depth: int = 1,
    ) -> "AccessPlan":
        descriptors = tuple(input_descriptors)
        if not descriptors:
            raise StreamingPlanError("map plan requires at least one input matrix")
        if not isinstance(output_descriptor, MatrixDescriptor):
            raise TypeError("output_descriptor must be a MatrixDescriptor")
        first = descriptors[0]
        for index, descriptor in enumerate(descriptors[1:], start=1):
            if descriptor.shape != first.shape or descriptor.page_shape != first.page_shape:
                raise StreamingPlanError(
                    f"input matrix {index} must have the same shape and page_shape as input 0"
                )
        if output_descriptor.shape != first.shape or output_descriptor.page_shape != first.page_shape:
            raise StreamingPlanError(
                "output descriptor must preserve the input shape and page_shape"
            )
        cls._validate_budgets(workspace_bytes, pool_capacity_bytes, residency_capacity_bytes, alignment)
        if not isinstance(pipeline_depth, int) or isinstance(pipeline_depth, bool) or pipeline_depth <= 0:
            raise ValueError("pipeline_depth must be a positive integer")
        max_shape = tuple(min(dim, page) for dim, page in zip(first.shape, first.page_shape))
        max_input = tuple(int(prod(max_shape) * item.itemsize) for item in descriptors)
        max_output = int(prod(max_shape) * output_descriptor.itemsize)
        input_live = sum(max_input)
        pipeline_input_live = input_live * pipeline_depth
        if pipeline_input_live > residency_capacity_bytes:
            raise StreamingPlanError(
                f"{pipeline_depth} in-flight input tile(s) require {pipeline_input_live} bytes, "
                f"exceeding the PageResidency budget {residency_capacity_bytes}"
            )
        one_slot_sizes = list(max_input) + [max_output]
        one_slot_alignments = [np.dtype(item.dtype).alignment for item in (*descriptors, output_descriptor)]
        if workspace_bytes:
            one_slot_sizes.append(workspace_bytes)
            one_slot_alignments.append(1)
        sizes = one_slot_sizes * pipeline_depth
        minimum = cls._align_requirement(sizes, alignment, one_slot_alignments * pipeline_depth)
        if minimum > pool_capacity_bytes:
            raise StreamingPlanError(
                f"one execution tile requires at least {minimum} DevicePool bytes "
                f"(inputs={input_live}, output={max_output}, workspace={workspace_bytes}, "
                f"alignment={alignment}), but pool capacity is {pool_capacity_bytes}"
            )
        return cls(
            input_descriptors=descriptors,
            output_descriptor=output_descriptor,
            workspace_bytes=workspace_bytes,
            tile_count=first.page_count,
            max_input_page_bytes=max_input,
            max_output_page_bytes=max_output,
            minimum_pool_bytes=minimum,
            pool_capacity_bytes=pool_capacity_bytes,
            residency_capacity_bytes=residency_capacity_bytes,
            alignment=alignment,
            operation_kind="map",
            pipeline_depth=pipeline_depth,
        )

    @classmethod
    def for_reduce(
        cls,
        input_descriptor: MatrixDescriptor,
        *,
        workspace_bytes: int,
        pool_capacity_bytes: int,
        residency_capacity_bytes: int,
        alignment: int,
    ) -> "AccessPlan":
        cls._validate_budgets(workspace_bytes, pool_capacity_bytes, residency_capacity_bytes, alignment)
        max_shape = tuple(
            min(dim, page)
            for dim, page in zip(input_descriptor.shape, input_descriptor.page_shape)
        )
        max_input = int(prod(max_shape) * input_descriptor.itemsize)
        if max_input > residency_capacity_bytes:
            raise StreamingPlanError(
                f"one input Page requires {max_input} bytes, exceeding PageResidency "
                f"budget {residency_capacity_bytes}"
            )
        sizes = [max_input]
        buffer_alignments = [np.dtype(input_descriptor.dtype).alignment]
        if workspace_bytes:
            sizes.append(workspace_bytes)
            buffer_alignments.append(1)
        minimum = cls._align_requirement(sizes, alignment, buffer_alignments)
        if minimum > pool_capacity_bytes:
            raise StreamingPlanError(
                f"one reduction tile requires at least {minimum} DevicePool bytes, "
                f"but pool capacity is {pool_capacity_bytes}"
            )
        return cls(
            input_descriptors=(input_descriptor,),
            output_descriptor=None,
            workspace_bytes=workspace_bytes,
            tile_count=input_descriptor.page_count,
            max_input_page_bytes=(max_input,),
            max_output_page_bytes=0,
            minimum_pool_bytes=minimum,
            pool_capacity_bytes=pool_capacity_bytes,
            residency_capacity_bytes=residency_capacity_bytes,
            alignment=alignment,
            operation_kind="reduce",
        )

    @staticmethod
    def _validate_budgets(workspace, pool_capacity, residency_capacity, alignment):
        for name, value in (
            ("workspace_bytes", workspace),
            ("pool_capacity_bytes", pool_capacity),
            ("residency_capacity_bytes", residency_capacity),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0:
            raise ValueError("alignment must be a positive integer")
        if pool_capacity <= 0:
            raise StreamingPlanError("DevicePool capacity must be positive")

    def iter_tiles(self, *, reverse: bool = False):
        """Yield tiles lazily in the first input descriptor's declared axis order.

        ``reverse=True`` yields the exact reverse of that sequence, decoded from
        a descending flat index, so a repeated pass over the same sources can
        start where the previous pass left resident Pages without materializing
        the tile list.
        """
        descriptor = self.input_descriptors[0]
        if self.tile_count == 0:
            return
        axes = descriptor.layout.axis_order
        ranges = [range(descriptor.page_grid[axis]) for axis in axes]
        if reverse:
            grid = [len(item) for item in ranges]
            total = prod(grid)
            for flat in range(total - 1, -1, -1):
                remainder = flat
                values = [0] * len(grid)
                for index in range(len(grid) - 1, -1, -1):
                    remainder, values[index] = divmod(remainder, grid[index])
                yield self._tile(descriptor, axes, values)
            return
        for ordered_coordinate in product(*ranges):
            yield self._tile(descriptor, axes, ordered_coordinate)

    def _tile(self, descriptor, axes, values):
        coordinate = [0] * descriptor.rank
        for axis, value in zip(axes, values):
            coordinate[axis] = value
        coordinate = tuple(coordinate)
        region = descriptor.page_valid_region(coordinate)
        input_bytes = tuple(
            int(prod(region.shape) * item.itemsize)
            for item in self.input_descriptors
        )
        output_bytes = (
            int(prod(region.shape) * self.output_descriptor.itemsize)
            if self.output_descriptor is not None else 0
        )
        return TileAccess(coordinate, region, input_bytes, output_bytes)


class StreamingOperation(Protocol):
    """Operation contract for one tile.

    Implementations must write into the provided output view and return None.
    Any scratch storage must fit in ``workspace_bytes`` and use the supplied
    workspace view. Avoid unaccounted full-tile GPU temporaries: they are outside
    the DevicePool budget and invalidate the bounded-working-set guarantee.
    """

    workspace_bytes: int

    def process_tile(
        self,
        inputs: Sequence[Any],
        output: Any,
        workspace: Any,
        tile: TileAccess,
        stream: Any,
    ) -> None: ...

    def dependencies(self, tile: TileAccess) -> Sequence[HaloRegion]: ...

    def dependency_mode(self) -> str: ...
