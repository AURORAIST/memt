# 持久化配置、报告与 checkpoint/schema 常量。

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

SCHEMA_VERSION = 2
READABLE_CHECKPOINT_SCHEMAS = frozenset({1, SCHEMA_VERSION})
CHECKPOINT_NAME = "state.json"

# Checkpoint classification. "missing" and "damaged" are different states: a
# damaged checkpoint usually appears *after* the journal it superseded has been
# reset, so degrading it to "absent" would silently open an empty Runtime over
# committed data.
CHECKPOINT_ABSENT = "absent"
CHECKPOINT_VALID = "valid"
CHECKPOINT_CORRUPTED = "corrupted"
CHECKPOINT_UNSUPPORTED_VERSION = "unsupported_version"


@dataclass(frozen=True)
class StorageConfig:
    """Explicit durable-storage settings.

    ``directory=None`` keeps the in-memory/temporary behaviour. ``durable``
    enables the journal, fsync and crash recovery; a bare ``Path`` passed to
    ``Runtime.open(storage=...)`` is equivalent to ``durable=True``.
    """

    directory: Optional[Path] = None
    durable: bool = False
    fsync: bool = True
    checkpoint_bytes: int = 64 << 20
    remove_orphans: bool = True
    fault_hook: Optional[Callable[[str], None]] = None

    def __post_init__(self):
        if self.directory is not None:
            object.__setattr__(self, "directory", Path(self.directory))
        if not isinstance(self.durable, bool) or not isinstance(self.fsync, bool):
            raise TypeError("durable and fsync must be booleans")
        if not isinstance(self.remove_orphans, bool):
            raise TypeError("remove_orphans must be a boolean")
        if (
            not isinstance(self.checkpoint_bytes, int)
            or isinstance(self.checkpoint_bytes, bool)
            or self.checkpoint_bytes < 0
        ):
            raise ValueError("checkpoint_bytes must be a non-negative integer")
        if self.fault_hook is not None and not callable(self.fault_hook):
            raise TypeError("fault_hook must be callable")


@dataclass(frozen=True)
class RecoveryReport:
    """What a durable ``Runtime.open`` replayed from disk."""

    replayed_records: int
    discarded_records: int
    orphans_removed: int
    last_seq: int
    checkpoint_loaded: bool
