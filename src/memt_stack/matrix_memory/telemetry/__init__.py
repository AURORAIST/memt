"""统一资源事件与分层记账。

本包只做观测：记录分配、释放、搬运、内核与事务事件，供成本评估使用，
不参与调度决策。对外入口为 :class:`ResourceRecorder` 与
:class:`ResourceEvent`。
"""

from .events import (
    SCHEMA_VERSION,
    ResourceEvent,
    ResourceRecorder,
    TierSnapshot,
)

__all__ = [
    "SCHEMA_VERSION",
    "ResourceEvent",
    "ResourceRecorder",
    "TierSnapshot",
]
