# 工作进程侧会话命令：创建、事务、请求准备与发布、状态与关闭。

"""Worker control handlers that delegate to WorkerSessions."""

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.config import state_directory
from memt_stack.inference.runtime.rank.publish import publish_transaction
from memt_stack.inference.runtime.session import session_kv
from memt_stack.inference.runtime.session.kv import (
    close_kv,
    kv_status,
    open_kv,
    reset_kv,
)


class SessionControlMixin:
    def _create(self, envelope):
        session = envelope["session"]
        source = envelope.get("source")
        if source is not None:
            self.sessions.validate_incarnation(
                source, envelope.get("source_incarnation")
            )
        # Sessions a client is still using must survive another create's
        # eviction pass: the service sees leases the worker cannot.
        protected = set(envelope.get("protect") or ())
        evicted = []
        for _ in range(3):
            try:
                self.sessions.create(
                    session,
                    source,
                    memory_read=envelope.get("memory_read", True),
                    incarnation=envelope.get("incarnation"),
                )
                break
            except CapacityError:
                victim = self._eviction_victim(protected)
                if victim is None:
                    raise
                self._evict_session(victim)
                evicted.append(victim)
        retain_kv = bool(envelope.get("retain_kv"))
        if retain_kv:
            try:
                open_kv(self.scheduler, session)
            except BaseException:
                self.sessions.reset(session, close=True)
                raise
            self.runtime.kv_sessions.add(session)
        # A source copy already carries memory, so it is never overwritten by
        # whatever this id left on disk.
        restored = source is None and self._restore_snapshot(session)
        restored_kv = False
        degraded = False
        if session in self.runtime.kv_sessions:
            restored_kv = source is None and self._restore_kv(session)
            if not restored_kv:
                directory = state_directory()
                rank = self.scheduler.ps.attn_tp_rank
                # A create that did not install KV must not leave a stale copy
                # for this id: the native session starts empty, so the next
                # capture would append to a prefix this session never had.
                session_kv.discard(session, directory=directory, rank=rank)
                # A copy dropped by the retention cap or cost policy comes back
                # as memory only. Native continuation is impossible without
                # that prefix, so close the native session and report the
                # downgrade: the service then stops requiring a KV prefix.
                if restored and session_kv.dropped(session, directory, rank):
                    close_kv(self.scheduler, session)
                    self.runtime.kv_sessions.remove(session)
                    session_kv.forget_dropped(session, directory, rank)
                    degraded = True
        return {
            **self.sessions.status(session),
            "memory_read": self.sessions.memory_read[session],
            "restored": restored,
            "restored_kv": restored_kv,
            "retain_kv": session in self.runtime.kv_sessions,
            "degraded": degraded,
            "evicted": evicted,
        }

    def _begin(self, envelope):
        session = envelope["session"]
        self.sessions.begin(session, envelope["transaction"])

    def _prepare(self, envelope):
        self.sessions.prepare(
            envelope["request_id"],
            envelope.get("transaction"),
            receipt=envelope.get("receipt"),
        )
        if getattr(self.runtime, "coordinated_native", False):
            self.runtime.prepare_coordinated_request(envelope["request_id"])
        from memt_stack.inference.runtime.features import enabled

        if enabled("NATIVE_RADIX_CACHE"):
            from memt_stack.inference.runtime.session.prefix_cache import cache_identity

            return {
                **self.sessions.status(envelope["session"]),
                "memory_read": self.sessions.memory_read[envelope["session"]],
                "prefix_cache_identity": cache_identity(
                    self.sessions, envelope["request_id"]
                ),
            }

    def _fence(self, envelope):
        session = envelope["session"]
        from sglang.srt.managers.io_struct import AbortReq

        rid = envelope.get("request_id")
        ids = [
            key
            for key, record in self.sessions.requests.items()
            if record.request.session == session and (rid is None or key == rid)
        ]
        self.sessions.fence(session, rid)
        for key in ids:
            self.scheduler.abort_request(AbortReq(rid=key))

    def _publish(self, envelope):
        publish_transaction(self.runtime, self.scheduler, envelope)

    def _abort(self, envelope):
        session = envelope["session"]
        self.sessions.abort(session, envelope["transaction"])

    def _status(self, envelope):
        session = envelope["session"]
        self.sessions.require(session)
        result = {
            **self.sessions.status(session),
            "memory_read": self.sessions.memory_read[session],
        }
        actual = getattr(self.scheduler, "max_total_num_tokens", None)
        if actual is not None:
            allocator = self.scheduler.token_to_kv_pool_allocator
            result["native_kv_capacity"] = {
                "full_tokens": actual,
                "swa_tokens": getattr(allocator, "_size_swa", None),
                "requested_full_tokens": self.scheduler.server_args.max_total_tokens,
            }
        if session in self.runtime.kv_sessions:
            result = {**result, "kv": kv_status(self.scheduler, session)}
        return result

    def _state(self, envelope):
        """Local data-plane view used by the state Agent and control plane."""
        session = envelope["session"]
        return {
            "capacity": self.state_agent.capacity(),
            "resident_bytes": self.state_agent.resident_bytes(session),
        }

    def _memory_read(self, envelope):
        session = envelope["session"]
        self.sessions.require(session)
        enabled = envelope["enabled"]
        if session in self.sessions.transactions or self.sessions.has_active_request(
            session
        ):
            raise SessionError("Reading policy requires an idle session")
        if session in self.runtime.kv_sessions:
            reset_kv(self.scheduler, session)
        self.sessions.set_memory_read(session, enabled)
        return {"memory_read": enabled}

    def _kv_reset(self, envelope):
        session = envelope["session"]
        if session not in self.runtime.kv_sessions:
            raise SessionError("Session does not retain native KV")
        reset_kv(self.scheduler, session)

    def _reset(self, envelope):
        session = envelope["session"]
        # Commit the logical reset first: a failure before this point leaves
        # native KV untouched, keeping the tokenizer's acknowledged prefix valid.
        self.sessions.reset(session)
        if session in self.runtime.kv_sessions:
            reset_kv(self.scheduler, session)

    def _close(self, envelope):
        session = envelope["session"]
        if session in self.runtime.kv_sessions:
            close_kv(self.scheduler, session)
            self.runtime.kv_sessions.remove(session)
        self.sessions.reset(session, close=True)
