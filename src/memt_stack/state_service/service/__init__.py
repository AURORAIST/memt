"""控制面业务规则组合根：身份、配额、租约、事务、快照目录。"""

from ..auth import Principal
from ..errors import StateError
from .base import ServiceBase
from .leases import LeaseOperations
from .sessions import SessionOperations
from .snapshots import SnapshotOperations
from .state_report import StateReportOperations
from .transactions import TransactionOperations
from .usage import UsageOperations
from .users import UserOperations


class StateService(
    ServiceBase,
    UserOperations,
    SessionOperations,
    LeaseOperations,
    TransactionOperations,
    SnapshotOperations,
    StateReportOperations,
    UsageOperations,
):
    pass


__all__ = ["Principal", "StateError", "StateService"]
