"""Bind packed read, update and fusion at the model adapter boundary."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points
from operator import add
from typing import TYPE_CHECKING, Protocol

from memt_sglang.runtime.config import DEFAULT_MEMORY_METHOD, RuntimeConfig

if TYPE_CHECKING:
    import torch


class PackedStep(Protocol):
    def __call__(
        self, hidden, state, *, lengths, commit, write_states
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...


class PackedSlotRead(Protocol):
    def __call__(
        self, hidden, state_pool, slots, *, lengths
    ) -> tuple[torch.Tensor, None]: ...


class Fusion(Protocol):
    def __call__(self, hidden, residual, /) -> torch.Tensor: ...


@dataclass(frozen=True)
class MemoryRead:
    """A packed reader and its optional equivalent slot-indexed implementation."""

    packed: PackedStep
    packed_query_slots: PackedSlotRead | None = None


@dataclass(frozen=True)
class MemoryMethod:
    """One layer's eager method for the existing FP32 packed state layout.

    Read returns a residual and no state update. Update can fuse residual
    computation and the candidate update in one call. Packed states have one
    leading row per sample. A slot reader must treat the pool as read-only and
    support masked slot -1 for padded decode.
    """

    state_shape: tuple[int, ...]
    read: PackedStep | MemoryRead
    update: PackedStep
    fuse: Fusion

    @property
    def packed_read(self) -> PackedStep:
        return self.read.packed if isinstance(self.read, MemoryRead) else self.read

    @property
    def packed_query_slots(self) -> PackedSlotRead | None:
        return (
            self.read.packed_query_slots if isinstance(self.read, MemoryRead) else None
        )

    def validate(self, state_shape):
        if self.state_shape != tuple(state_shape) or self.state_shape[:1] != (1,):
            raise ValueError("Memory method has an incompatible packed state shape")
        if not all(
            callable(step) for step in (self.packed_read, self.update, self.fuse)
        ):
            raise ValueError("Memory method requires callable read, update and fusion")
        if self.packed_query_slots is not None and not callable(
            self.packed_query_slots
        ):
            raise ValueError("Memory method slot reader must be callable")


def default_memory_method(block, state_shape):
    """Reuse the model block's fused kernels and the native residual addition."""
    return MemoryMethod(
        tuple(state_shape),
        MemoryRead(block.packed, block.packed_query_slots),
        block.packed,
        add,
    )


ENTRY_POINT_GROUP = "memt_sglang.memory_methods"
MemoryMethodFactory = Callable[[int, MemoryMethod], MemoryMethod]
_methods: dict[str, MemoryMethodFactory] = {}


def register_memory_method(name: str, factory: MemoryMethodFactory) -> None:
    """Register an in-process factory. Serving workers can use entry points."""
    if name == DEFAULT_MEMORY_METHOD or not name:
        raise ValueError(f"Reserved or empty memory method name: {name!r}")
    if not callable(factory):
        raise ValueError("Memory method factory must be callable")
    if name in _methods:
        raise ValueError(f"Memory method already registered: {name!r}")
    _methods[name] = factory


def memory_method_factory(name: str) -> MemoryMethodFactory:
    if name in _methods:
        return _methods[name]
    candidates = entry_points(group=ENTRY_POINT_GROUP, name=name)
    if len(candidates) != 1:
        raise ValueError(f"Expected one installed memory method named {name!r}")
    factory = next(iter(candidates)).load()
    if not callable(factory):
        raise ValueError(f"Memory method {name!r} does not expose a callable factory")
    return factory


def configured_memory_methods(
    config, blocks, state_shapes
) -> Mapping[int, MemoryMethod] | None:
    """Bind one method per loaded layer using the runtime config sent to workers."""
    runtime = RuntimeConfig.from_hf_config(config)
    if runtime.memory_method == DEFAULT_MEMORY_METHOD:
        return None
    factory = memory_method_factory(runtime.memory_method)
    return {
        layer: factory(layer, default_memory_method(block, state_shapes[layer]))
        for layer, block in blocks.items()
    }
