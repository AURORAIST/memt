"""Bind WorkerSessions and its pools to StateAgent operations."""

from memt_stack.inference.protocol import ReceiptStatus, SessionError

from .errors import AgentError


class WorkerSessionsBackend:
    """Bind WorkerSessions and its pools to :class:`StateAgent` operations.

    P0 owns no cold tier: ``prefetch`` and ``evict`` only validate the session.
    Whole-state Host/GPU migration stays with the residency manager so the agent
    cannot fight the layer-level admission path.
    """

    def __init__(self, sessions, pool=None, *, host_pool=None):
        self.sessions = sessions
        self.pool = pool if pool is not None else getattr(sessions, "pool", None)
        self.host_pool = host_pool

    def pin(self, session_id, version):
        self.sessions.require(session_id)
        record = self.sessions.states.inspect(self.sessions.sessions[session_id])
        if version is not None and version != record.content_version:
            raise AgentError(
                f"Session {session_id} has content version {record.content_version}, "
                f"not {version}"
            )
        return {
            "session_id": session_id,
            "state_id": record.handle.state_id,
            "version": record.content_version,
            "resident_bytes": self.resident_bytes(session_id),
        }

    def unpin(self, handle):
        return None

    def prepare_commit(self, session_id, transaction_id):
        try:
            transaction = self.sessions.transaction(session_id, transaction_id)
        except SessionError as error:
            raise AgentError(str(error)) from error
        if any(
            status != ReceiptStatus.APPLIED for status in transaction.receipts.values()
        ):
            raise AgentError("Transaction has incomplete or aborted requests")
        return self.sessions.publish_decision(session_id, transaction_id)

    def abort_commit(self, session_id, transaction_id):
        return None

    def prefetch(self, session_id, version):
        self.sessions.require(session_id)
        return {"session_id": session_id, "version": version}

    def evict(self, session_id, tier):
        self.sessions.require(session_id)
        return {"session_id": session_id, "tier": tier}

    def capacity(self):
        return {
            "sessions": len(self.sessions.sessions),
            "transactions": len(self.sessions.transactions),
            "requests": len(self.sessions.requests),
            "gpu_slots_total": getattr(self.pool, "capacity", 0),
            "gpu_slots_free": getattr(self.pool, "free_slots", 0),
            "gpu_state_bytes": getattr(self.pool, "nbytes", 0),
            "host_slots_total": getattr(self.host_pool, "capacity", 0),
            "host_slots_free": getattr(self.host_pool, "free_slots", 0),
        }

    def resident_bytes(self, session_id):
        """Approximate one session's resident bytes from its occupied slots."""
        self.sessions.require(session_id)
        record = self.sessions.states.inspect(self.sessions.sessions[session_id])
        # One logical state occupies at most one GPU, Host and external slot.
        gpu_bytes = 0
        capacity = getattr(self.pool, "capacity", 0)
        if capacity:
            gpu_bytes = getattr(self.pool, "nbytes", 0) // capacity
        host_bytes = 0
        host_capacity = getattr(self.host_pool, "capacity", 0)
        if host_capacity:
            host_bytes = getattr(self.host_pool, "nbytes", 0) // host_capacity
        total = 0
        if record.gpu_slot is not None or record.external_slot is not None:
            total += gpu_bytes
        if record.host_slot is not None:
            total += host_bytes
        return total
