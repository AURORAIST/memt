"""Crash-safe tensor snapshot storage built on matrix-memory groups."""

from .store import (
    INDEX_FORMAT,
    MAX_KEY_LENGTH,
    Snapshot,
    SnapshotConflict,
    SnapshotCorrupt,
    SnapshotNotFound,
    StoreError,
    TensorSnapshotStore,
)

__all__ = [
    "INDEX_FORMAT",
    "MAX_KEY_LENGTH",
    "Snapshot",
    "SnapshotConflict",
    "SnapshotCorrupt",
    "SnapshotNotFound",
    "StoreError",
    "TensorSnapshotStore",
]

__version__ = "0.1.0"
