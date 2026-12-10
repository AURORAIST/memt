# 在 HTTP 服务侧管理会话、独占租约和请求生命周期，通过控制通道等待工作进程确认事务结果。

"""Tokenizer-owned leases and worker-confirmed transactions on one server."""

from memt_stack.inference.runtime.server.service.base import SessionServiceBase
from memt_stack.inference.runtime.server.service.context import ContextMixin
from memt_stack.inference.runtime.server.service.create import CreateMixin
from memt_stack.inference.runtime.server.service.dispatch import ControlDispatchMixin
from memt_stack.inference.runtime.server.service.leases import LeaseMixin
from memt_stack.inference.runtime.server.service.requests import RequestFlowMixin
from memt_stack.inference.runtime.server.service.session import Session
from memt_stack.inference.runtime.server.service.snapshots import SnapshotMixin
from memt_stack.inference.runtime.server.service.state_control import StateControlMixin
from memt_stack.inference.runtime.server.service.transactions import TransactionMixin


class SessionService(
    SessionServiceBase,
    ContextMixin,
    StateControlMixin,
    CreateMixin,
    ControlDispatchMixin,
    LeaseMixin,
    TransactionMixin,
    SnapshotMixin,
    RequestFlowMixin,
):
    pass


__all__ = ["Session", "SessionService"]
