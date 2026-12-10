"""P0 多用户状态管理控制面（FastAPI + SQLite 参考实现）。

只管理元数据：用户、会话、租约、事务、快照索引、配额与审计。
状态张量不经过本服务；推理节点上的 Agent 负责本机状态。
"""

from .app import create_app
from .auth import Principal
from .errors import StateError
from .service import StateService

__all__ = ["create_app", "Principal", "StateError", "StateService"]
