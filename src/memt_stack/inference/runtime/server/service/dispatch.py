# 服务端控制入口：校验 epoch/租约并按动作分派到会话、事务与快照处理器。

"""Service-side control dispatcher and inspection/cancel actions."""

import asyncio
from time import monotonic

from memt_stack.inference.protocol import (
    DEFAULT_LEASE_SECONDS,
    MAX_LEASE_SECONDS,
    SessionError,
    validate_session_id,
)
from memt_stack.inference.runtime.config import (
    RETIRE_POLL_SECONDS,
    RETIRE_TIMEOUT_SECONDS,
)


class ControlDispatchMixin:
    async def control(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Expected a control object")
        self._check_epoch(payload.get("epoch"))
        action = payload.get("action")
        session = payload.get("session")
        validate_session_id(session)
        match action:
            case "create":
                return await self._create(payload, session)
            case "inspect":
                return await self._inspect(session, self._state(session))
            case "cancel":
                return await self._cancel(payload, session, self._state(session))
            case "evict":
                # Administrative: the worker refuses a busy session, and the
                # caller keeps the acknowledged prefix durable before the
                # mirror is dropped so a re-create can continue without a full
                # client replay.
                state = self._state(session)
                if state.busy:
                    raise SessionError("Session has an active operation")
                result = await self._call(state, "evict", session)
                self._persist_context(session)
                del self.sessions[session]
                return result
            case (
                "acquire"
                | "renew"
                | "release"
                | "begin"
                | "publish"
                | "abort"
                | "status"
                | "reset"
                | "close"
                | "kv_reset"
                | "export"
                | "import"
                | "memory_read"
                | "recover"
            ):
                state = self._state(session)
            case _:
                raise ValueError("Unknown control action")
        ttl = payload.get("ttl", DEFAULT_LEASE_SECONDS)
        if type(ttl) not in (int, float) or not 1 <= ttl <= MAX_LEASE_SECONDS:
            raise ValueError(
                f"Lease ttl must be between 1 and {MAX_LEASE_SECONDS} seconds"
            )
        if action == "acquire":
            return await self._acquire(session, state, ttl)
        state = self._owned(
            session,
            payload.get("lease"),
            recovery=action in {"recover", "status", "release", "close"},
        )
        state.busy = True
        try:
            match action:
                case "renew":
                    return await self._renew(session, state, ttl)
                case "release":
                    return await self._release(session, state)
                case "recover":
                    return await self._recover_control(session, state, ttl)
                case "begin":
                    return await self._begin(payload, session, state)
                case "publish":
                    return await self._publish(payload, session, state)
                case "abort":
                    return await self._abort(payload, session, state)
                case "status":
                    return await self._status(session, state)
                case "reset":
                    return await self._reset(session, state)
                case "close":
                    return await self._close(session, state)
                case "kv_reset":
                    return await self._kv_reset(session, state)
                case "export":
                    return await self._export(payload, session, state)
                case "import":
                    return await self._import(payload, session, state)
                case "memory_read":
                    return await self._memory_read(payload, session, state)
        finally:
            state.busy = False

    async def _inspect(self, session, state):
        return {
            "session": session,
            "epoch": self.epoch,
            "busy": state.busy,
            "uncertain": state.uncertain,
            "memory_read": state.memory_read,
            "retain_kv": state.retain_kv,
            "lease_held": state.token is not None,
        }

    async def _cancel(self, payload, session, state):
        if not payload.get("lease") or payload["lease"] != state.token:
            raise SessionError("A valid session lease is required")
        rid = payload.get("request_id")
        if not isinstance(rid, str):
            raise ValueError("cancel requires request_id")
        if state.busy:
            if rid != state.active_query or state.active_internal is None:
                raise SessionError("Cancel ID does not match the active query")
            state.cancelled_query = rid
            await self._call(state, "fence", session, request_id=state.active_internal)
            deadline = monotonic() + RETIRE_TIMEOUT_SECONDS
            while state.busy:
                if monotonic() >= deadline:
                    state.uncertain = True
                    raise TimeoutError("Cancelled request has not retired")
                await asyncio.sleep(RETIRE_POLL_SECONDS)
        elif rid not in {state.last_query, state.cancelled_query}:
            raise SessionError("Cancel ID does not match the latest query")
        # Also handle stop arriving just after natural completion. The
        # caller keeps authoritative pre-turn context and replays it next.
        if state.uncertain:
            raise SessionError("Recover the uncertain cancellation before reuse")
        state.busy = True
        try:
            if state.retain_kv:
                await self._call(state, "kv_reset", session)
                state.context_ids.clear()
            state.cancelled_query = rid
            return {"status": "cancelled", "request_id": rid}
        finally:
            state.busy = False
