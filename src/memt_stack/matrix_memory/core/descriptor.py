from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class LayoutDescriptor:
    """Logical-to-layout metadata.

    axis_order describes traversal/storage order only. It does not change
    the meaning of logical coordinates or PageKey coordinates.
    """

    layout_id: str
    axis_order: Tuple[int, ...]
    layout_epoch: int = 0

    def __post_init__(self):
        object.__setattr__(self, "axis_order", tuple(self.axis_order))
        if not isinstance(self.layout_epoch, int) or isinstance(self.layout_epoch, bool):
            raise ValueError("layout_epoch must be an integer")
        if self.layout_epoch < 0:
            raise ValueError("layout_epoch must be non-negative")

    def validate(self, rank: int) -> None:
        if not self.layout_id:
            raise ValueError("layout_id must be non-empty")
        if len(self.axis_order) != rank:
            raise ValueError("axis_order rank does not match matrix rank")
        if tuple(sorted(self.axis_order)) != tuple(range(rank)):
            raise ValueError("axis_order must be a permutation of range(rank)")
        if self.layout_epoch < 0:
            raise ValueError("layout_epoch must be non-negative")


@dataclass(frozen=True)
class MatrixDescriptor:
    dtype: str
    shape: Tuple[int, ...]
    page_shape: Tuple[int, ...]
    layout: LayoutDescriptor

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "page_shape", tuple(self.page_shape))
        try:
            normalized_dtype = np.dtype(self.dtype).name
        except TypeError as exc:
            raise ValueError(f"unsupported dtype: {self.dtype}") from exc

        if not self.shape:
            raise ValueError("rank-0 arrays are not supported; rank must be >= 1")
        if len(self.shape) != len(self.page_shape):
            raise ValueError("shape and page_shape must have the same rank")
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in self.shape):
            raise ValueError("shape dimensions must be non-negative integers")
        if any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in self.page_shape):
            raise ValueError("page_shape dimensions must be positive integers")

        self.layout.validate(len(self.shape))
        object.__setattr__(self, "dtype", normalized_dtype)

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def itemsize(self) -> int:
        return int(np.dtype(self.dtype).itemsize)

    @property
    def logical_nbytes(self) -> int:
        return int(prod(self.shape) * self.itemsize)

    @property
    def page_grid(self) -> Tuple[int, ...]:
        return tuple((dim + page - 1) // page for dim, page in zip(self.shape, self.page_shape))

    @property
    def page_count(self) -> int:
        return int(prod(self.page_grid))

    def page_valid_region(self, coordinate: Tuple[int, ...]):
        """Return a global-coordinate Region occupied by a logical page."""
        from .region import Region

        if len(coordinate) != self.rank:
            raise ValueError("page coordinate rank mismatch")

        starts = []
        stops = []
        for coord, grid_dim, page_dim, shape_dim in zip(
            coordinate, self.page_grid, self.page_shape, self.shape
        ):
            if not isinstance(coord, int) or isinstance(coord, bool):
                raise ValueError("page coordinates must be integers")
            if coord < 0 or coord >= grid_dim:
                raise IndexError(f"page coordinate {coordinate} outside page grid {self.page_grid}")
            start = coord * page_dim
            starts.append(start)
            stops.append(min(start + page_dim, shape_dim))
        return Region(tuple(starts), tuple(stops))
