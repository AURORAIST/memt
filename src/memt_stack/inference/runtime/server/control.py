# 借用 SGLang 的控制通道传送会话命令。前端关联请求与回执，工作进程执行事务、KV 和快照操作。

"""Correlated control messages on SGLang's existing typed control channel.

GetInternalStateReq.rid carries the versioned JSON envelope. Ordinary messages
retain native handling. There is no new pickle message, socket or global flush.
"""

import asyncio
import json
import os
from copy import deepcopy
from uuid import uuid4

from memt_stack.inference.protocol import (
    SNAPSHOT_FORMAT,
    CapacityError,
    GroupRecovering,
    MemoryRequest,
    SessionError,
    StaleSessionError,
    UnknownSessionError,
    validate_boolean,
)
from memt_stack.inference.runtime.config import (
    control_timeout_seconds,
    state_backend,
    state_directory,
)
from memt_stack.inference.runtime.rank.publish import publish_transaction
from memt_stack.inference.runtime.session import session_kv
from memt_stack.inference.runtime.session.kv import close_kv, kv_status, open_kv, reset_kv
from memt_stack.inference.runtime.state.registry import state_locked
from memt_stack.inference.runtime.state.safetensors import snapshot_path
from memt_stack.inference.runtime.state.snapshot import (
    export_state,
    fingerprint_state,
    import_state,
)
from memt_stack.inference.runtime.state_agent import StateAgent, WorkerSessionsBackend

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
                    # Cleanup may have failed after allocating real state.
                    # Preserve uncertain retirement rather than mapping it to
                    # a correlated refusal and releasing the admission permit.
                    "OSError": OSError,
                    "GroupRecovering": GroupRecovering,
                    "StaleSessionError": StaleSessionError,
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


class WorkerControl:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.runtime = scheduler.tp_worker.model_runner.model.memt_runtime
        self.runtime.residency.drain()
        self.runtime.worker_sessions.states.reclaimer.poll()
        self.sessions = self.runtime.worker_sessions
        self._state_lock = self.sessions._state_lock
        self.state_agent = StateAgent(
            WorkerSessionsBackend(
                self.sessions, self.runtime.pool, host_pool=self.runtime.host_pool
            )
        )

    @state_locked
    def state_signature(self, session):
        """Capture the addressed session's metadata before a control mutation."""
        sessions = self.sessions
        txn = sessions.transactions.get(session)
        handles = {
            sessions.sessions.get(session),
            None if txn is None else txn.candidate,
        }
        records = tuple(
            (handle, vars(sessions.states.records[handle]).copy())
            for handle in sorted(
                (h for h in handles if h is not None), key=lambda h: h.state_id
            )
            if handle in sessions.states.records
        )
        requests = tuple(
            (rid, vars(record).copy())
            for rid, record in sessions.requests.items()
            if record.request.session == session
        )
        return (
            records,
            requests,
            deepcopy(txn),
            deepcopy(sessions.latest.get(session)),
            sessions.sessions.get(session),
            sessions.incarnations.get(session),
            sessions.published_generations.get(session),
            sessions.memory_read.get(session),
            session in sessions.closing,
            session in self.runtime.kv_sessions,
        )

    @state_locked
    def dispatch(self, envelope):
        session = envelope.get("session")
        if session is not None:
            self.sessions.access(session)
        handlers = {
            "create": "_create",
            "begin": "_begin",
            "prepare": "_prepare",
            "fence": "_fence",
            "publish": "_publish",
            "abort": "_abort",
            "status": "_status",
            "state": "_state",
            "metrics": "_metrics",
            "memory_read": "_memory_read",
            "kv_reset": "_kv_reset",
            "reset": "_reset",
            "close": "_close",
            "export": "_export",
            "import": "_import",
            "snapshot_delete": "_snapshot_delete",
            "evict": "_evict",
        }
        action = envelope["action"]
        if action not in handlers:
            raise ValueError("Unknown MemT control action")
        if action not in ("create", "metrics") and not (
            action == "close" and envelope["session"] not in self.sessions.sessions
        ):
            self.sessions.validate_incarnation(
                envelope["session"], envelope.get("incarnation")
            )
        if (
            action == "prepare"
            and MemoryRequest.from_rid(envelope["request_id"]).session
            != envelope["session"]
        ):
            raise SessionError("Prepared request refers to a different session")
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

    def _metrics(self, envelope):
        snapshot = self.runtime.metrics_snapshot()
        from memt_stack.inference.runtime.features import enabled

        if enabled("NATIVE_RADIX_CACHE"):
            cache = self.scheduler.tree_cache
            pool = self.scheduler.req_to_token_pool
            snapshot["native_prefix_cache"] = dict(
                kind=type(cache).__name__,
                supports_mamba=cache.supports_mamba(),
                checkpoint_chunk_tokens=self.scheduler.server_args.mamba_cache_chunk_size,
                decode_track_interval=self.scheduler.server_args.mamba_track_interval,
                tracking_strategy=self.scheduler.server_args.mamba_radix_cache_strategy,
                cached_tokens=cache.full_evictable_size() + cache.full_protected_size(),
                cached_mamba_states=cache.mamba_evictable_size()
                + cache.mamba_protected_size(),
                mamba_slots_free=pool.mamba_allocator.available_size(),
                mamba_slots_total=pool.mamba_allocator.size,
            )
            native = snapshot["native_prefix_cache"]
            snapshot["gauges"].update(
                memt_native_prefix_cached_tokens=native["cached_tokens"],
                memt_native_mamba_slots_cached=native["cached_mamba_states"],
                memt_native_mamba_slots_free=native["mamba_slots_free"],
                memt_native_mamba_slots_total=native["mamba_slots_total"],
            )
        return snapshot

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

    def _persistence_options(self):
        return {
            "directory": state_directory(),
            "identity": os.environ.get("MEMT_HF_SNAPSHOT_IDENTITY"),
            "backend": state_backend(),
        }

    def _restore_snapshot(self, session):
        """Load this rank's snapshot for ``session`` if one exists."""
        options = self._persistence_options()
        directory, identity = options["directory"], options["identity"]
        if not directory or not identity:
            return False
        snapshot_id = f"{session}.safetensors"
        if not os.path.isfile(os.path.join(directory, snapshot_id)):
            return False
        try:
            import_state(
                self.sessions.states,
                self.sessions.sessions[session],
                snapshot_id,
                **options,
            )
        except (OSError, ValueError):
            # The snapshot vanished or does not match this server; the session
            # itself was created successfully, so serve it without memory.
            return False
        return True

    def _restore_kv(self, session):
        """Rebuild this rank's KV for ``session`` from an evicted copy."""
        options = self._persistence_options()
        if not options["directory"] or not options["identity"]:
            return False
        try:
            return session_kv.restore(
                self.scheduler,
                session,
                directory=options["directory"],
                identity=options["identity"],
                rank=self.scheduler.ps.attn_tp_rank,
            )
        except (OSError, ValueError):
            # A corrupt or vanished copy is a cache miss: the session was
            # created successfully and simply starts without KV.
            return False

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

    def _snapshot_handle(self, envelope, *, require_transaction):
        session = envelope["session"]
        self.sessions.require(session)
        transaction = envelope.get("transaction")
        if transaction is not None:
            handle = self.sessions.transaction(session, transaction).candidate
        elif require_transaction or session in self.sessions.transactions:
            raise SessionError("Import or pending writes require a transaction")
        else:
            handle = self.sessions.sessions[session]
        if self.sessions.has_active_request(session):
            raise SessionError("Snapshot requires no active request")
        return handle

    @staticmethod
    def _snapshot_options(envelope):
        if envelope["encoding"] != os.environ["MEMT_MEMORY_ENCODING"]:
            raise ValueError("Snapshot codec does not match the server's HF identity")
        return {
            "directory": os.environ.get("MEMT_STATE_DIRECTORY"),
            "identity": os.environ["MEMT_HF_SNAPSHOT_IDENTITY"],
        }

    def _import(self, envelope):
        options = self._snapshot_options(envelope)
        expected_hash = envelope.get("content_hash")
        if expected_hash is not None:
            if not isinstance(expected_hash, str) or not expected_hash:
                raise ValueError("content_hash must be a nonempty string")
            options["expected_hash"] = expected_hash

        def prepare():
            return self._snapshot_handle(envelope, require_transaction=True), options

        handle, options = self.runtime.ranks.run("prepare snapshot import", prepare)
        if self.runtime.ranks.size == 1:
            return import_state(
                self.sessions.states, handle, envelope["file"], **options
            )
        from memt_stack.inference.runtime.rank.recovery import import_replica_snapshot

        return import_replica_snapshot(self.runtime, handle, envelope["file"], options)

    def _export(self, envelope):
        handle = self._snapshot_handle(envelope, require_transaction=False)
        record = self.sessions.states.resolve(handle)
        has_memory = record.has_memory
        if self.scheduler.ps.attn_tp_rank == 0:
            return export_state(
                self.sessions.states,
                handle,
                envelope["file"],
                overwrite=validate_boolean(
                    envelope.get("overwrite", False), "overwrite"
                ),
                **self._snapshot_options(envelope),
            )
        # Non-writer replicas agree with rank 0's result from local payload
        # metadata, so the group never disagrees on the cataloged identity.
        size, digest = fingerprint_state(self.sessions.states, handle)
        return {
            "snapshot_id": envelope["file"],
            "file": envelope["file"],
            "format": SNAPSHOT_FORMAT,
            "has_memory": has_memory,
            "bytes": size,
            "content_hash": digest,
            "version": record.content_version,
        }

    def _snapshot_delete(self, envelope):
        """Remove a locally written snapshot that the catalog rejected."""
        if self.scheduler.ps.attn_tp_rank == 0:
            path = snapshot_path(
                os.environ.get("MEMT_STATE_DIRECTORY"), envelope["file"]
            )
            path.unlink(missing_ok=True)
        return {"deleted": True, "file": envelope["file"]}


def worker_control(scheduler, envelope):
    return WorkerControl(scheduler).dispatch(envelope)
