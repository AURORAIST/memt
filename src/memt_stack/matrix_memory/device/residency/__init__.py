# 设备驻留组合根：数据模型、候选管理与 PageResidencyManager。

"""Device Page residency assembled from records, candidates and manager."""

from .candidates import CandidateMixin
from .manager import PageResidencyManager
from .records import (
    DeviceReplicaInfo,
    DeviceResidencyStats,
    PageDeviceLease,
    _BackedCandidateKey,
)

__all__ = [
    "CandidateMixin",
    "DeviceReplicaInfo",
    "DeviceResidencyStats",
    "PageDeviceLease",
    "PageResidencyManager",
    "_BackedCandidateKey",
]
