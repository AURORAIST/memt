"""Correlated control messages on SGLang's existing typed control channel.

GetInternalStateReq.rid carries the versioned JSON envelope. Ordinary messages
retain native handling. There is no new pickle message, socket or global flush.
"""

import asyncio
import json
import os
from uuid import uuid4

from memt_sglang.protocol import (
    SNAPSHOT_FORMAT,
    CapacityError,
    SessionError,
    UnknownSessionError,
    validate_boolean,
)
from memt_sglang.runtime.config import control_timeout_seconds
from memt_sglang.runtime.kv import close_kv, kv_status, open_kv, reset_kv
from memt_sglang.runtime.snapshots import load_snapshot, save_snapshot

PREFIX = "memt-control-v1:"


class ControlChannel:
    def __init__(self, manager, *, timeout=None):
        self.manager = manager
        self.timeout = control_timeout_seconds() if timeout is None else timeout
        self.pending = {}

    async def call(self, rank, action, **payload):
        from sglang.srt.managers.io_struct import GetInternalStateReq

        rid = PREFIX + json.dumps(
            {"id": uuid4().hex, "rank": rank, "action": action, **payload},
            separators=(",", ":"),
        )
        future = asyncio.get_running_loop().create_future()
        self.pending[rid] = (rank, future)
        try:
            self.manager.auto_create_handle_loop()
            self.manager._dispatch_to_scheduler(GetInternalStateReq(rid=rid))
            async with asyncio.timeout(self.timeout):
                result = await future
            if not result["ok"]:
                # The worker reports type(error).__name__ (hooks.py). Anything
                # not named here collapses to SessionError, which silently
                # erases the one distinction recovery depends on: whether the
                # session is absent or merely busy. UnknownSessionError must be
                # mapped explicitly or _recover can never see it over the wire.
                error_type = {
                    "ValueError": ValueError,
                    "CapacityError": CapacityError,
                    "UnknownSessionError": UnknownSessionError,
                }.get(result.get("error_type"), SessionError)
                raise error_type(result["error"])
            return result["result"]
        finally:
            self.pending.pop(rid, None)

    def receive(self, message):
        pending = self.pending.get(message.rid)
        value = message.internal_state
        if pending and value["rank"] == pending[0] and not pending[1].done():
            pending[1].set_result(value)


class _MemTSessionLifecycleObserver:
    """Bind MemT state lifetime to explicitly tagged native SGLang sessions."""

    def __init__(self, sessions):
        self.sessions = sessions

    def on_session_open(self, native_session, context):
        if context.get("owner") == "memt":
            self.sessions.create(
                native_session.session_id,
                context.get("source"),
                memory_read=context.get("memory_read", True),
            )
            # Roll back only a slot this callback successfully created. A
            # duplicate-ID failure must never delete an existing Memory Session.
            context["_memt_state_created"] = True

    def on_session_open_rollback(self, native_session, context):
        if context.get("owner") == "memt" and context.pop(
            "_memt_state_created", False
        ):
            self.sessions.reset(native_session.session_id, close=True)

    def on_session_close(self, native_session, context):
        if context.get("owner") == "memt":
            self.sessions.reset(native_session.session_id, close=True)


class WorkerControl:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.runtime = scheduler.tp_worker.model_runner.model.memt_runtime
        self.sessions = self.runtime.worker_sessions
        observer = getattr(scheduler, "_memt_session_lifecycle_observer", None)
        if observer is None:
            observer = _MemTSessionLifecycleObserver(self.sessions)
            scheduler.session_controller.register_lifecycle_observer(observer)
            scheduler._memt_session_lifecycle_observer = observer

    def dispatch(self, envelope):
        handlers = {
            "create": "_create",
            "begin": "_begin",
            "prepare": "_prepare",
            "fence": "_fence",
            "publish": "_publish",
            "abort": "_abort",
            "status": "_status",
            "memory_read": "_memory_read",
            "kv_reset": "_kv_reset",
            "reset": "_reset",
            "close": "_close",
            "export": "_export",
            "import": "_import",
        }
        action = envelope["action"]
        if action not in handlers:
            raise ValueError("Unknown MemT control action")
        result = getattr(self, handlers[action])(envelope)
        if result is not None:
            return result
        if action == "close":
            return {"status": "closed"}
        session = envelope["session"]
        return {
            **self.sessions.status(session),
            "memory_read": self.sessions.memory_read[session],
        }

    def _create(self, envelope):
        from sglang.srt.managers.io_struct import OpenSessionReqInput

        session = envelope["session"]
        retain_kv = envelope.get("retain_kv", False)
        if retain_kv:
            # Validate StreamingSession availability before observer allocates
            # the MemT slot, so an unsupported configuration has no side effect.
            from .kv import _cache

            _cache(self.scheduler)
        result = self.scheduler.session_controller.open(
            OpenSessionReqInput(
                session_id=session,
                capacity_of_str_len=0,
                streaming=bool(retain_kv),
                timeout=None,
            ),
            lifecycle_context={
                "owner": "memt",
                "source": envelope.get("source"),
                "memory_read": envelope.get("memory_read", True),
            },
        )
        if not result.success:
            raise SessionError("Native SGLang session already exists")
        if retain_kv:
            self.runtime.kv_sessions.add(session)

    def _begin(self, envelope):
        session = envelope["session"]
        self.sessions.begin(session, envelope["transaction"])

    def _prepare(self, envelope):
        self.sessions.prepare(
            envelope["request_id"],
            envelope.get("transaction"),
            receipt=envelope.get("receipt"),
        )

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
        session = envelope["session"]
        memory_read = envelope.get("memory_read")
        # A memory version change invalidates native turn state regardless of
        # whether this session retained a StreamingSession KV record.
        self.sessions.validate_publish(session, envelope["transaction"])
        reset_kv(self.scheduler, session)
        self.sessions.publish(session, envelope["transaction"])
        if memory_read is not None:
            self.sessions.set_memory_read(session, memory_read)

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

    def _memory_read(self, envelope):
        session = envelope["session"]
        self.sessions.require(session)
        enabled = envelope["enabled"]
        if session in self.sessions.transactions or self.sessions.has_active_request(
            session
        ):
            raise SessionError("Reading policy requires an idle session")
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
        reset_kv(self.scheduler, session)
        self.sessions.reset(session)

    def _close(self, envelope):
        from sglang.srt.managers.io_struct import CloseSessionReqInput

        session = envelope["session"]
        if self.sessions.has_active_request(session):
            self._fence(envelope)
        native = self.scheduler.session_controller.get(session)
        if native is None:
            # Lost close acknowledgements are safe: the close observer already
            # released the MemT slot when the native session actually closed.
            self.runtime.kv_sessions.discard(session)
            return
        self.scheduler.session_controller.close(
            CloseSessionReqInput(session_id=session)
        )
        if self.scheduler.session_controller.get(session) is not None:
            return {"status": "closing"}
        self.runtime.kv_sessions.discard(session)

    def _snapshot_slot(self, envelope, *, require_transaction):
        session = envelope["session"]
        self.sessions.require(session)
        transaction = envelope.get("transaction")
        if transaction is not None:
            slot = self.sessions.transaction(session, transaction).slot
        elif require_transaction or session in self.sessions.transactions:
            raise SessionError("Import or pending writes require a transaction")
        else:
            slot = self.sessions.pool.sessions[session]
        if self.sessions.has_active_request(session):
            raise SessionError("Snapshot requires no active request")
        return slot

    @staticmethod
    def _snapshot_options(envelope):
        if envelope["encoding"] != os.environ["MEMT_MEMORY_ENCODING"]:
            raise ValueError("Snapshot codec does not match the server's HF identity")
        return {
            "directory": os.environ.get("MEMT_STATE_DIRECTORY"),
            "identity": os.environ["MEMT_HF_SNAPSHOT_IDENTITY"],
        }

    def _import(self, envelope):
        slot = self._snapshot_slot(envelope, require_transaction=True)
        result = load_snapshot(
            self.sessions.pool,
            slot,
            envelope["file"],
            **self._snapshot_options(envelope),
        )
        self.sessions.transaction(
            envelope["session"], envelope["transaction"]
        ).has_memory = result["has_memory"]
        return result

    def _export(self, envelope):
        slot = self._snapshot_slot(envelope, require_transaction=False)
        transaction = envelope.get("transaction")
        has_memory = (
            self.sessions.transaction(envelope["session"], transaction).has_memory
            if transaction is not None
            else self.sessions.has_memory[envelope["session"]]
        )
        if self.scheduler.ps.attn_tp_rank == 0:
            return save_snapshot(
                self.sessions.pool,
                slot,
                envelope["file"],
                overwrite=validate_boolean(
                    envelope.get("overwrite", False), "overwrite"
                ),
                has_memory=has_memory,
                **self._snapshot_options(envelope),
            )
        return {
            "snapshot_id": envelope["file"],
            "file": envelope["file"],
            "format": SNAPSHOT_FORMAT,
            "has_memory": has_memory,
        }


def worker_control(scheduler, envelope):
    return WorkerControl(scheduler).dispatch(envelope)
