# 创建会话：选择 rank、镜像控制面目录、恢复上下文并处理容量驱逐结果。

"""Session creation handler."""

from memt_stack.inference.protocol import (
    SessionError,
    validate_boolean,
    validate_session_id,
)
from memt_stack.inference.runtime.server.service.session import Session
from memt_stack.inference.runtime.state_agent import AgentError, ControlPlaneUnavailable


class CreateMixin:
    async def _create(self, payload, session):
        if session in self.sessions:
            raise SessionError("Session already exists")
        user_id = None
        control_created = False
        if self.state_control is not None:
            user_id = payload.get("user_id")
            if not isinstance(user_id, str) or not user_id:
                raise ValueError(
                    "State service mode requires a nonempty user_id on session create"
                )
            try:
                record = self.state_control.create_session(
                    user_id,
                    self.model_identity,
                    session_id=session,
                    node_id=self.node_id,
                )
            except ControlPlaneUnavailable as error:
                raise SessionError(
                    "State control plane is unavailable; new sessions are disabled "
                    "until it recovers"
                ) from error
            except AgentError as error:
                raise SessionError(
                    f"State control plane rejected session: {error}"
                ) from error
            # 重附着复用的是既有目录记录，本地建会话失败时不能把它删掉。
            control_created = not (
                isinstance(record, dict) and record.get("attached") is True
            )
        try:
            source = payload.get("source")
            if source is not None:
                validate_session_id(source)
            source_state = (
                self._owned(source, payload.get("source_lease")) if source else None
            )
            counts = [
                sum(
                    session_state.rank == rank
                    for session_state in self.sessions.values()
                )
                for rank in range(self.dp_size)
            ]
            candidates = [
                rank for rank, count in enumerate(counts) if count < self.max_sessions
            ]
            if source_state:
                candidates = (
                    [source_state.rank]
                    if counts[source_state.rank] < self.max_sessions
                    else []
                )
            if not candidates:
                # The worker may evict an idle session to make room; the
                # service still prefers the least loaded rank.
                candidates = [
                    min(range(self.dp_size), key=lambda rank: (counts[rank], rank))
                ]
            retain_kv = payload.get("retain_kv", False)
            validate_boolean(retain_kv, "retain_kv")
            memory_read = payload.get("memory_read", True)
            validate_boolean(memory_read, "memory_read")
            state = Session(
                min(candidates, key=lambda rank: (counts[rank], rank)),
                busy=True,
                user_id=user_id,
                retain_kv=retain_kv,
                memory_read=memory_read,
            )
            self.sessions[session] = state
            if source_state:
                source_state.busy = True
            # Sessions a client is still using must survive another create's
            # eviction pass: the worker sees no request for a lease that was
            # handed out but not yet exercised, so this table supplies names.
            protected = [
                name
                for name, other in self.sessions.items()
                if name != session
                and (other.busy or (other.token and self.clock() < other.expires))
            ]
            try:
                result = await self._call(
                    state,
                    "create",
                    session,
                    source=source,
                    source_incarnation=source_state.incarnation
                    if source_state
                    else None,
                    retain_kv=retain_kv,
                    memory_read=memory_read,
                    protect=protected,
                )
                for victim in result.pop("evicted", ()):
                    self._persist_context(victim)
                    self.sessions.pop(victim, None)
                # The worker closes native KV when an eviction dropped it under
                # the retention cap. Mirror that here so a memory-only session
                # is not asked for a KV prefix it no longer has.
                state.retain_kv = result.get("retain_kv", retain_kv)
                if source_state is not None:
                    # A copy carries memory, not native KV, so the new native
                    # session starts empty; the prefix is still known.
                    self._set_context(state, source_state.context_ids, primed=False)
                elif result.get("restored") or result.get("restored_kv"):
                    self._restore_context(session, state)
                if type(result.get("memory_read")) is bool:
                    state.memory_read = result["memory_read"]
                return {"session": session, "epoch": self.epoch, **result}
            except (SessionError, ValueError):
                del self.sessions[session]
                raise
            finally:
                state.busy = False
                if source_state:
                    source_state.busy = False
        except (SessionError, ValueError):
            if control_created:
                self._delete_control_session(session)
            raise
