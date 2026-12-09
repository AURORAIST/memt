"""Adapter SPI contract (Experimental until 2.0).

The core library knows nothing about any concrete memory algorithm. An adapter
declares the matrix shapes it manages, the operators it can execute and the
resources those operators need; the core executes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Protocol, Sequence, runtime_checkable

import numpy as np

from ..core.descriptor import LayoutDescriptor, MatrixDescriptor

UPDATE_MODES = frozenset({"overwrite", "append", "region", "sparse", "resize"})
OPERATOR_KINDS = frozenset({"map", "reduce", "update"})


@dataclass(frozen=True)
class MemoryDescriptor:
    """Declarative shape of one managed matrix state."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    page_shape_candidates: tuple[tuple[int, ...], ...]
    update_modes: frozenset[str]

    def __post_init__(self):
        if not self.name:
            raise ValueError("memory descriptor name must be non-empty")
        try:
            np.dtype(self.dtype)
        except TypeError as exc:
            raise ValueError(f"unsupported dtype {self.dtype!r}") from exc
        shape = tuple(int(dim) for dim in self.shape)
        if not shape or any(dim <= 0 for dim in shape):
            raise ValueError("shape must be a non-empty tuple of positive dimensions")
        candidates = tuple(tuple(int(dim) for dim in candidate)
                           for candidate in self.page_shape_candidates)
        if not candidates:
            raise ValueError("at least one page_shape candidate is required")
        if any(len(candidate) != len(shape) for candidate in candidates):
            raise ValueError("page_shape candidates must match the matrix rank")
        if any(dim <= 0 for candidate in candidates for dim in candidate):
            raise ValueError("page_shape candidates must be positive")
        modes = frozenset(str(mode) for mode in self.update_modes)
        unknown = modes - UPDATE_MODES
        if unknown:
            raise ValueError(f"unsupported update mode(s): {sorted(unknown)}")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "page_shape_candidates", candidates)
        object.__setattr__(self, "update_modes", modes)

    def matrix_descriptor(
        self, page_shape_index: int = 0, *, layout_id: str = "logical-c-order",
        layout_epoch: int = 0,
    ) -> MatrixDescriptor:
        """Build the concrete core descriptor for one Page candidate."""
        if not 0 <= page_shape_index < len(self.page_shape_candidates):
            raise IndexError("page_shape_index is out of range")
        rank = len(self.shape)
        return MatrixDescriptor(
            dtype=self.dtype,
            shape=self.shape,
            page_shape=self.page_shape_candidates[page_shape_index],
            layout=LayoutDescriptor(layout_id, tuple(range(rank)), layout_epoch),
        )


@dataclass(frozen=True)
class NumericalPolicy:
    """Declared numeric behaviour for conformance comparisons."""

    compute_dtype: str | None = None
    accumulate_dtype: str | None = None
    rtol: float = 0.0
    atol: float = 0.0

    def __post_init__(self):
        if self.compute_dtype is not None:
            np.dtype(self.compute_dtype)
        if self.accumulate_dtype is not None:
            np.dtype(self.accumulate_dtype)
        for value, name in ((self.rtol, "rtol"), (self.atol, "atol")):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be a real number")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class ResourceProfile:
    """Upper bounds an operator promises to respect for every Tile."""

    workspace_bytes: Callable[[tuple[int, ...]], int]
    max_tile_bytes: int

    def __post_init__(self):
        if not callable(self.workspace_bytes):
            raise TypeError("workspace_bytes must be callable")
        if not isinstance(self.max_tile_bytes, int) or isinstance(self.max_tile_bytes, bool):
            raise TypeError("max_tile_bytes must be an integer")
        if self.max_tile_bytes < 0:
            raise ValueError("max_tile_bytes must be non-negative")

    def workspace_for(self, shape) -> int:
        value = self.workspace_bytes(tuple(shape))
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("workspace_bytes must return a non-negative integer")
        return value


@runtime_checkable
class DecompositionPolicy(Protocol):
    """How an operator is split into Tiles, and what extra data a Tile reads."""

    def tile_shape(self, descriptor: MemoryDescriptor, budget) -> tuple[int, ...]: ...

    def dependencies(self, tile) -> Sequence[object]: ...


@dataclass(frozen=True)
class OperatorDescriptor:
    """One executable operator an adapter exposes."""

    name: str
    kind: Literal["map", "reduce", "update"]
    input_count: int
    factory: Callable[[], object]
    decomposition: DecompositionPolicy
    numerical: NumericalPolicy
    resource: ResourceProfile
    reference: Callable[[tuple[np.ndarray, ...]], object] | None = None

    def __post_init__(self):
        if not self.name:
            raise ValueError("operator name must be non-empty")
        if self.kind not in OPERATOR_KINDS:
            raise ValueError(f"unsupported operator kind {self.kind!r}")
        if not isinstance(self.input_count, int) or isinstance(self.input_count, bool):
            raise TypeError("input_count must be an integer")
        if self.input_count < 0:
            raise ValueError("input_count must be non-negative")
        if not callable(self.factory):
            raise TypeError("factory must be callable")
        if self.reference is not None and not callable(self.reference):
            raise TypeError("reference must be callable when provided")

    def build(self):
        instance = self.factory()
        if instance is None:
            raise ValueError(f"operator {self.name!r} factory returned None")
        return instance


@runtime_checkable
class MemoryContract(Protocol):
    """An opened adapter bound to one managed state."""

    def describe(self, handle) -> MemoryDescriptor: ...

    def operators(self) -> Sequence[OperatorDescriptor]: ...


@runtime_checkable
class MemoryAdapter(Protocol):
    """Adapter entry point: open a state, list operators, close."""

    name: str
    version: str

    def open(self, handle) -> MemoryContract: ...

    def close(self) -> None: ...
