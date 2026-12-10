"""测试/演示用的最小后端，不持有真实张量。"""


class InMemoryBackend:
    """测试/演示用的最小后端，不持有真实张量。"""

    def __init__(self):
        self.pinned = {}
        self.prepared = {}
        self.evicted = []
        self.resident_bytes = 0

    def pin(self, session_id, version):
        handle = {"session_id": session_id, "version": version}
        self.pinned[session_id] = handle
        return handle

    def unpin(self, handle):
        self.pinned.pop(handle["session_id"], None)

    def prepare_commit(self, session_id, transaction_id):
        self.prepared[transaction_id] = session_id

    def abort_commit(self, session_id, transaction_id):
        self.prepared.pop(transaction_id, None)

    def prefetch(self, session_id, version):
        return {"session_id": session_id, "version": version}

    def evict(self, session_id, tier):
        self.evicted.append((session_id, tier))
        self.pinned.pop(session_id, None)

    def capacity(self):
        return {
            "pinned": len(self.pinned),
            "prepared": len(self.prepared),
            "resident_bytes": self.resident_bytes,
        }
