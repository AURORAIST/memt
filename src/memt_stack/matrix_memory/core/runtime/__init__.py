# Runtime 组合根：生命周期、持久化、对象管理、计算入口与维护流程分文件组合。

"""Runtime orchestration assembled from lifecycle, durability and feature modules."""

from .base import RuntimeBase
from .durability import DurabilityMixin
from .handle import MemoryHandle
from .maintenance import MaintenanceMixin
from .matrices import MatrixMixin
from .operations import OperationMixin
from .types import GCReport, RuntimeStats


class Runtime(
    RuntimeBase,
    DurabilityMixin,
    MatrixMixin,
    OperationMixin,
    MaintenanceMixin,
):
    """Reference Runtime with a bounded Host working set and file backing tier."""


__all__ = ["GCReport", "MemoryHandle", "Runtime", "RuntimeStats"]
