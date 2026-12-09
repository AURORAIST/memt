from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Tuple


@dataclass(frozen=True)
class Region:
    """A dense, axis-aligned, half-open logical region [starts, stops)."""

    starts: Tuple[int, ...]
    stops: Tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.starts or len(self.starts) != len(self.stops):
            raise ValueError("Region starts/stops must have the same non-zero rank")
        for start, stop in zip(self.starts, self.stops):
            if not isinstance(start, int) or isinstance(start, bool):
                raise ValueError("region starts must be integers")
            if not isinstance(stop, int) or isinstance(stop, bool):
                raise ValueError("region stops must be integers")
            if start < 0 or stop < start:
                raise ValueError("each region dimension must satisfy 0 <= start <= stop")

    @classmethod
    def full(cls, shape: Tuple[int, ...]) -> "Region":
        return cls(tuple(0 for _ in shape), tuple(shape))

    @classmethod
    def from_slices(cls, slices, shape: Tuple[int, ...]) -> "Region":
        if len(slices) != len(shape):
            raise ValueError("slice rank does not match shape")
        starts, stops = [], []
        for axis_slice, dim in zip(slices, shape):
            if not isinstance(axis_slice, slice):
                raise TypeError("only slice objects are supported")
            if axis_slice.step not in (None, 1):
                raise ValueError("strided regions are not supported in Step 1")
            start = 0 if axis_slice.start is None else axis_slice.start
            stop = dim if axis_slice.stop is None else axis_slice.stop
            if not isinstance(start, int) or not isinstance(stop, int):
                raise ValueError("slice bounds must be integers")
            if start < 0 or stop < start or stop > dim:
                raise ValueError(f"slice [{start}:{stop}] outside dimension of size {dim}")
            starts.append(start)
            stops.append(stop)
        return cls(tuple(starts), tuple(stops))

    @property
    def rank(self) -> int:
        return len(self.starts)

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(stop - start for start, stop in zip(self.starts, self.stops))

    @property
    def size(self) -> int:
        return int(prod(self.shape))

    @property
    def is_empty(self) -> bool:
        return any(start == stop for start, stop in zip(self.starts, self.stops))

    def validate_within(self, shape: Tuple[int, ...]) -> None:
        if len(shape) != self.rank:
            raise ValueError("region rank does not match descriptor rank")
        for start, stop, dim in zip(self.starts, self.stops, shape):
            if stop > dim:
                raise ValueError(f"region stop {stop} exceeds dimension size {dim}")
