"""把控制面租约/事务与本机后端组合成一次状态生命周期。"""

from contextlib import contextmanager

from .backend import StateBackend


class StateAgent:
    """把控制面租约/事务与本机后端组合成一次状态生命周期。"""

    def __init__(self, control, backend: StateBackend, *, node_id=None):
        self.control = control
        self.backend = backend
        self.node_id = node_id

    @contextmanager
    def lease(self, session_id, *, ttl=30.0):
        acquired = self.control.lease(
            session_id, "acquire", ttl=ttl, holder=self.node_id
        )
        token = acquired["token"]
        try:
            yield token
        finally:
            self.control.lease(session_id, "release", token=token)

    def begin(self, session_id, lease, *, transaction_id=None):
        return self.control.transaction(
            session_id, "begin", lease, transaction_id=transaction_id
        )

    def commit(self, session_id, lease, transaction_id):
        """先在本机完成 Candidate，再由控制面发布；发布失败则回滚 Candidate。"""
        self.backend.prepare_commit(session_id, transaction_id)
        try:
            return self.control.transaction(
                session_id, "publish", lease, transaction_id=transaction_id
            )
        except BaseException:
            self.backend.abort_commit(session_id, transaction_id)
            raise

    def abort(self, session_id, lease, transaction_id):
        self.backend.abort_commit(session_id, transaction_id)
        return self.control.transaction(
            session_id, "abort", lease, transaction_id=transaction_id
        )

    def pin(self, session_id, lease, version):
        """准入后把本机驻留字节上报给控制面。"""
        handle = self.backend.pin(session_id, version)
        capacity = self.backend.capacity()
        self.control.report_state(
            session_id,
            int(capacity.get("resident_bytes", 0)),
            node_id=self.node_id,
            lease=lease,
        )
        return handle

    def unpin(self, handle):
        self.backend.unpin(handle)

    def restore(self, session_id, version):
        self.backend.prefetch(session_id, version)

    def evict(self, session_id, tier):
        self.backend.evict(session_id, tier)
