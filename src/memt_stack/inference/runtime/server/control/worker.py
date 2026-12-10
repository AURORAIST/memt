# 工作进程控制入口：命令分派、状态签名与指标快照。

"""Worker-side control dispatcher."""

from copy import deepcopy

from memt_stack.inference.protocol import MemoryRequest, SessionError
from memt_stack.inference.runtime.server.control.eviction import EvictionControlMixin
from memt_stack.inference.runtime.server.control.sessions import SessionControlMixin
from memt_stack.inference.runtime.server.control.snapshots import SnapshotControlMixin
from memt_stack.inference.runtime.state.registry import state_locked
from memt_stack.inference.runtime.state_agent import StateAgent, WorkerSessionsBackend


class WorkerControl(SessionControlMixin, EvictionControlMixin, SnapshotControlMixin):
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


def worker_control(scheduler, envelope):
    return WorkerControl(scheduler).dispatch(envelope)
