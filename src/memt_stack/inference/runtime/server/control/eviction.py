# 空闲会话的容量驱逐：选择牺牲者、持久化并释放槽位。

"""Idle-session eviction handlers."""

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.session import session_kv
from memt_stack.inference.runtime.session.kv import close_kv
from memt_stack.inference.runtime.state.snapshot import export_state


class EvictionControlMixin:
    def _evictable(self, session):
        return (
            session in self.sessions.sessions
            and not self.sessions.has_active_request(session)
            and session not in self.sessions.transactions
            and session not in self.sessions.closing
        )

    def _eviction_victim(self, protected):
        """Least-recently-used idle session that the caller does not need."""
        order = [
            name
            for name in self.sessions.access_order
            if name in self.sessions.sessions
        ]
        order += [
            name
            for name in sorted(self.sessions.sessions)
            if name not in self.sessions.access_order
        ]
        for name in order:
            if name not in protected and self._evictable(name):
                return name
        return None

    def _evict_session(self, session):
        """Persist one idle session and release its slot."""
        handle = self.sessions.sessions[session]
        has_memory = self.sessions.states.resolve(handle).has_memory
        options = self._persistence_options()
        directory, identity = options["directory"], options["identity"]
        if directory and identity and self.scheduler.ps.attn_tp_rank == 0:
            export_state(
                self.sessions.states,
                handle,
                f"{session}.safetensors",
                overwrite=True,
                **options,
            )
        if directory and identity:
            session_kv.swap_out(
                self.scheduler,
                session,
                directory=directory,
                identity=identity,
                rank=self.scheduler.ps.attn_tp_rank,
            )
        if session in self.runtime.kv_sessions:
            close_kv(self.scheduler, session)
            self.runtime.kv_sessions.remove(session)
        self.sessions.reset(session, close=True)
        self.sessions.access_order.pop(session, None)
        return has_memory

    def _evict(self, envelope):
        """Persist one idle session and free its slot.

        Unlike a capacity eviction this one is synchronous: the caller asked
        for a durable copy, so the memory snapshot and KV copy are written
        before the session is closed.
        """
        session = envelope["session"]
        self.sessions.require(session)
        if not self._evictable(session):
            raise SessionError(f"Cannot evict busy session {session!r}")
        has_memory = self._evict_session(session)
        return {
            "evicted": session,
            "has_memory": has_memory,
            "remaining": len(self.sessions.sessions),
        }
