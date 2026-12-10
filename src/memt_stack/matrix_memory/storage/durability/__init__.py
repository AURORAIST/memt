# 持久化组合根：配置、journal、恢复与 checkpoint 管理器。

"""Crash-durable storage assembled from config, journal, recovery and manager."""

from .codecs import _canonical, _record_crc
from .config import (
    CHECKPOINT_ABSENT,
    CHECKPOINT_CORRUPTED,
    CHECKPOINT_NAME,
    CHECKPOINT_UNSUPPORTED_VERSION,
    CHECKPOINT_VALID,
    READABLE_CHECKPOINT_SCHEMAS,
    SCHEMA_VERSION,
    RecoveryReport,
    StorageConfig,
)
from .journal import Journal
from .manager import DurabilityManager
from .recovery import (
    RecoveredState,
    _JournalScan,
    _read_checkpoint,
    _read_journal,
    _remove_orphans,
    _validate_references,
)

__all__ = [
    "CHECKPOINT_ABSENT",
    "CHECKPOINT_CORRUPTED",
    "CHECKPOINT_NAME",
    "CHECKPOINT_UNSUPPORTED_VERSION",
    "CHECKPOINT_VALID",
    "DurabilityManager",
    "Journal",
    "READABLE_CHECKPOINT_SCHEMAS",
    "RecoveredState",
    "RecoveryReport",
    "SCHEMA_VERSION",
    "StorageConfig",
    "_JournalScan",
    "_canonical",
    "_read_checkpoint",
    "_read_journal",
    "_record_crc",
    "_remove_orphans",
    "_validate_references",
]
