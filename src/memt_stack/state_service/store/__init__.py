"""SQLite 元数据存储组合根。

表结构只保存目录与状态元数据，不保存状态张量。按领域拆分的 Repository
组合成同一个 Store；后续替换 PostgreSQL 时保持同一组方法签名即可。
"""

from .base import BaseStore
from .leases import LeaseRepository
from .sessions import SessionRepository
from .snapshots import SnapshotRepository
from .stats import StatsRepository
from .transactions import TransactionRepository
from .users import UserRepository


class Store(
    UserRepository,
    SessionRepository,
    LeaseRepository,
    TransactionRepository,
    SnapshotRepository,
    StatsRepository,
    BaseStore,
):
    pass


__all__ = ["Store"]
