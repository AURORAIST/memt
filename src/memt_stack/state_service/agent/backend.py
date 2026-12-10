"""本机数据面接口；由 MemT 运行时实现。"""

from typing import Protocol


class StateBackend(Protocol):
    """本机数据面接口；由 MemT 运行时实现。"""

    def pin(self, session_id, version):
        """准入本机状态，返回后端句柄。"""

    def unpin(self, handle):
        """释放本机准入。"""

    def prepare_commit(self, session_id, transaction_id):
        """在 Candidate 上完成写入，等待控制面发布。"""

    def abort_commit(self, session_id, transaction_id):
        """丢弃未发布的 Candidate。"""

    def prefetch(self, session_id, version):
        """冷恢复预热。"""

    def evict(self, session_id, tier):
        """按策略换出到指定层级。"""

    def capacity(self):
        """返回本机容量与队列水位。"""
