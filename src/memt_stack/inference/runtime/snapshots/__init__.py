"""Snapshot backends for the inference state pool.

The default backend writes one shared ``.safetensors`` file per snapshot.  The
optional ``memt_stack.matrix_memory`` backend additionally publishes the same
tensors into :mod:`memt_stack.snapshot_store`, which keeps a per-rank,
crash-safe copy.  Reads prefer the matrix-memory copy and fall back to the
shared file; a successful file read backfills the per-rank copy.
"""

from __future__ import annotations

from memt_stack.inference.protocol import SNAPSHOT_FORMAT
from memt_stack.inference.runtime.snapshots.backend import (
    _STORES,  # noqa: F401  兼容测试对快照缓存的重置
    BACKEND_FILE,
    BACKEND_MATRIX_MEMORY,
)
from memt_stack.inference.runtime.snapshots.memory import load_memory, save_memory
from memt_stack.inference.runtime.snapshots.store import load_snapshot, save_snapshot

__all__ = [
    "BACKEND_FILE",
    "BACKEND_MATRIX_MEMORY",
    "SNAPSHOT_FORMAT",
    "load_memory",
    "load_snapshot",
    "save_memory",
    "save_snapshot",
]
