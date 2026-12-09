# GPU 驻留准入：整次前向的工作集、事件绑定 pin 与安全 LRU 换入换出。
# 只管理物理驻留，不改变逻辑状态所有权。

"""Whole-forward GPU residency admission and safe LRU caching.

- ``manager``: orchestration of admission, waiting, release and drain.
- ``pins``: leases stay owned until GPU completion is confirmed.
- ``policy``: deterministic LRU over states already proven safe to evict.
- ``migration``: host<->device loads and writeback.
- ``types``/``events``/``config``: immutable requests, stream completion and
  deployment capacity.
"""

from memt_stack.inference.runtime.residency.manager import MemoryResidencyManager
from memt_stack.inference.runtime.residency.types import (
    ResidencyLease,
    ResidencyNotReady,
    ResidencyRequest,
    ResidentState,
)

__all__ = [
    "MemoryResidencyManager",
    "ResidencyLease",
    "ResidencyNotReady",
    "ResidencyRequest",
    "ResidentState",
]
