# 服务端核心：配置、指标、能力声明、控制通道调用与会话查找。

"""Service construction, metrics and shared channel helpers."""

import os
from time import monotonic
from uuid import uuid4

from memt_stack.inference.protocol import (
    HTTP_PROTOCOL,
    SNAPSHOT_FORMAT,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
)
from memt_stack.inference.runtime.config import RuntimeConfig
from memt_stack.inference.runtime.server.fairness import FairAdmission
from memt_stack.inference.runtime.state_agent import (
    NODE_ENV,
    ControlPlaneClient,
    state_mode,
)


class SessionServiceBase:
    def __init__(
        self,
        channel,
        identity,
        *,
        dp_size,
        clock=monotonic,
        native_stream_incremental=None,
        control_plane=None,
    ):
        config = RuntimeConfig.from_hf_config(identity)
        self.channel = channel
        self.dp_size = dp_size
        self.state_mode = state_mode()
        self.state_control = (
            ControlPlaneClient.from_environment()
            if control_plane is None and self.state_mode == "service"
            else control_plane
        )
        self.node_id = os.environ.get(NODE_ENV)
        self.model_identity = (
            identity.get("model_identity")
            or identity.get("snapshot_identity")
            or "memt"
        )
        self.max_sessions = config.max_sessions_per_rank
        self.max_prefill_tokens = identity["max_prefill_tokens"]
        self.chunk_tokens = identity["chunk_tokens"]
        self.sessions = {}
        self.clock = clock
        self.native_stream_incremental = native_stream_incremental or (lambda: False)
        self.epoch = uuid4().hex
        self.snapshot_identity = identity.get("snapshot_identity")
        self.memory_encoding = identity.get("memory_encoding")
        self.fairness = (
            FairAdmission(
                capacity=config.max_sessions_per_rank if config.coordinated_native else 1
            )
            if config.tenants
            else None
        )
        self._tenant_sessions = dict(config.tenant_sessions)
        self._default_tenant = config.tenant_default_id
        self._admission_permits = {}

    async def metrics(self):
        """Collect one runtime snapshot per data-parallel rank."""
        snapshots = [
            await self.channel().call(rank, "metrics") for rank in range(self.dp_size)
        ]
        if self.fairness is not None and snapshots:
            state = self.fairness.snapshot()
            snapshots[0]["fair_admission"] = state
            fair = state["fairness"]
            snapshots[0]["gauges"].update(
                memt_fair_queued=state["queued"], memt_fair_active=state["active"],
                memt_fair_peak_active=state["peak_active"],
                memt_fair_uncertain_active=sum(
                    item.uncertain_admission is not None for item in self.sessions.values()
                ),
                memt_fair_normalized_service_gap=fair["normalized_service_gap"],
                memt_fair_blocked_time_seconds=fair["blocked_time_seconds"],
                memt_fair_blocked_coverage=fair["blocked_coverage"],
            )
            # 聚合值便于快速读取；按租户的标签化计数才是 U7 在线公平性
            # 快照的数据源（HTTP 端只做窗口差分，不重复推导服务量子）。
            snapshots[0]["counters"]["memt_fair_served_total"] = sum(
                state["served"].values()
            )
            snapshots[0]["counters"]["memt_fair_timeout_total"] = sum(
                state["timeouts"].values()
            )
            for tenant, count in state["served"].items():
                snapshots[0]["counters"][
                    f'memt_fair_served_total{{tenant="{tenant}"}}'
                ] = count
            for tenant, count in state["timeouts"].items():
                snapshots[0]["counters"][
                    f'memt_fair_timeout_total{{tenant="{tenant}"}}'
                ] = count
        return snapshots

    def capabilities(self):
        from memt_stack.inference.runtime.features import enabled

        return {
            "protocol": HTTP_PROTOCOL,
            "epoch": self.epoch,
            "memory_snapshot": SNAPSHOT_FORMAT,
            "continuation": "digest-v1",
            "chunk_tokens": self.chunk_tokens,
            "max_prefill_tokens": self.max_prefill_tokens,
            "snapshot_identity": self.snapshot_identity,
            "memory_encoding": self.memory_encoding,
            "memory_prefix_cache": {
                "enabled": enabled("NATIVE_RADIX_CACHE"),
                "backend": "native_resident",
                "scope": "server_owner_and_published_content",
            },
        }

    async def _call(self, state, action, session, **payload):
        try:
            return await self.channel().call(
                state.rank,
                action,
                session=session,
                incarnation=state.incarnation,
                **payload,
            )
        except BaseException as error:
            # A correlated negative reply is known. Transport loss/cancellation
            # leaves only this session uncertain until a new fence is acknowledged.
            if not isinstance(error, (ValueError, SessionError)):
                state.uncertain = True
            raise

    def _state(self, session):
        if session not in self.sessions:
            # Same class the worker uses, so a recovery path can tell "the
            # entry is gone" from "the entry is busy" without inspecting text.
            raise UnknownSessionError("Unknown session; create_session first")
        return self.sessions[session]

    def _owned(self, session, token, *, recovery=False):
        state = self._state(session)
        if not token or token != state.token:
            raise SessionError("A valid session lease is required")
        if state.busy:
            raise SessionError("Session has an active operation")
        if not recovery and (state.uncertain or self.clock() >= state.expires):
            raise SessionError(
                "Lease expired or result uncertain; recover before reuse"
            )
        return state

    def _release_admission(self, internal_id):
        permit = self._admission_permits.pop(internal_id, None)
        if permit is not None:
            self.fairness.release(permit)

    def _retire_uncertain_admission(self, state):
        if state.uncertain_admission is not None:
            self._release_admission(state.uncertain_admission)
            state.uncertain_admission = None

    async def _recover(self, state, session):
        try:
            result = await self._call(state, "fence", session)
        except UnknownSessionError:
            # Only this error proves the worker holds no such session, so the
            # lost reply belonged to a create that never took effect or to a
            # close that did. Either way there is nothing left to fence, and
            # keeping the tokenizer entry would reserve a session slot that no
            # worker holds.
            self._retire_uncertain_admission(state)
            del self.sessions[session]
            raise
        except SessionError:
            # Any other session error describes a session that still exists
            # (an active operation, a lease conflict, a worker that rejected
            # the fence for its own reason). The control channel maps unknown
            # worker errors onto SessionError too, so dropping the entry here
            # would destroy a live session -- and its memory slot -- on a
            # transient condition. Keep it and let the caller retry.
            raise
        if result["status"] == TransactionStatus.OPEN:
            result = await self._call(
                state, "abort", session, transaction=result["transaction"]
            )
        self._retire_uncertain_admission(state)
        state.uncertain = False
        if type(result.get("memory_read")) is bool:
            state.memory_read = result["memory_read"]
        return result
