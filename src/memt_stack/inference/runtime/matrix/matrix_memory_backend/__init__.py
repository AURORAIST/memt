"""Opt-in GMMR live state backend, R1c (synchronous reference path)."""

from memt_stack.inference.runtime.matrix.matrix_memory_backend.pool import (
    GMMRMemoryStatePool,
)
from memt_stack.inference.runtime.matrix.matrix_memory_backend.step import (
    GMMRMemoryStep,
)

__all__ = ["GMMRMemoryStatePool", "GMMRMemoryStep"]
