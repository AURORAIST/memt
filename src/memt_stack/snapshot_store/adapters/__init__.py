"""Framework adapters built on the generic snapshot kernel.

Each adapter only translates one framework's vocabulary into a tensor spec, an
ownership metadata tag, and per-snapshot metadata; the storage, atomicity, and
validation behaviour come from :class:`memt_stack.snapshot_store.TensorSnapshotStore`.
"""

from .memt import MEMT_SNAPSHOT_FORMAT, MemtSnapshotStore

__all__ = ["MEMT_SNAPSHOT_FORMAT", "MemtSnapshotStore"]
