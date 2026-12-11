"""Bind packed read, update and fusion at the model adapter boundary."""

from dataclasses import dataclass
from operator import add
from typing import Protocol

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
class MemoryMethod:
    """One layer's eager method for the existing FP32 packed state layout.

    Read returns a residual and no state update. Update can fuse residual
    computation and the candidate update in one call. Packed states have one
    leading row per sample. A slot reader must treat the pool as read-only and
    support masked slot -1 for padded decode.
    """

    state_shape: tuple[int, ...]
    read: PackedStep
    update: PackedStep
    fuse: Fusion
    packed_query_slots: PackedSlotRead | None = None

    def validate(self, state_shape):
        if self.state_shape != tuple(state_shape) or self.state_shape[:1] != (1,):
            raise ValueError("Memory method has an incompatible packed state shape")
        if not all(callable(step) for step in (self.read, self.update, self.fuse)):
            raise ValueError("Memory method requires callable read, update and fusion")
        if self.packed_query_slots is not None and not callable(
            self.packed_query_slots
        ):
            raise ValueError("Memory method slot reader must be callable")


def default_memory_method(block, state_shape):
    """Reuse the model block's fused kernels and the native residual addition."""
    return MemoryMethod(
        tuple(state_shape),
        block.packed,
        block.packed,
        add,
        block.packed_query_slots,
    )
