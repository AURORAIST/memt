"""Same-process agent: local state operations plus capacity reporting."""

from .backend import StateBackend


class StateAgent:
    """Same-process agent: local state operations plus capacity reporting."""

    def __init__(self, backend: StateBackend):
        self.backend = backend

    def pin(self, session_id, version):
        return self.backend.pin(session_id, version)

    def unpin(self, handle):
        return self.backend.unpin(handle)

    def prepare_commit(self, session_id, transaction_id):
        return self.backend.prepare_commit(session_id, transaction_id)

    def abort_commit(self, session_id, transaction_id):
        return self.backend.abort_commit(session_id, transaction_id)

    def prefetch(self, session_id, version):
        return self.backend.prefetch(session_id, version)

    def evict(self, session_id, tier):
        return self.backend.evict(session_id, tier)

    def capacity(self):
        return self.backend.capacity()

    def resident_bytes(self, session_id):
        return self.backend.resident_bytes(session_id)
