# 在 HTTP 服务侧管理会话、独占租约和请求生命周期，通过控制通道等待工作进程确认事务结果。

"""Tokenizer-owned leases and worker-confirmed transactions on one server."""

import asyncio
import logging
import os
from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4

from memt_stack.inference.protocol import (
    DEFAULT_LEASE_SECONDS,
    HTTP_PROTOCOL,
    MAX_LEASE_SECONDS,
    SNAPSHOT_FORMAT,
    MemoryRequest,
    PrefixDigest,
    ReceiptStatus,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
    validate_boolean,
    validate_payload,
    validate_session_id,
)
from memt_stack.inference.runtime.config import (
    MAX_CONTROL_ARGUMENT_LENGTH,
    RETIRE_POLL_SECONDS,
    RETIRE_TIMEOUT_SECONDS,
    RuntimeConfig,
    state_directory,
)
from memt_stack.inference.runtime.server.fairness import FairAdmission
from memt_stack.inference.runtime.session import continuation
from memt_stack.inference.runtime.state_agent import (
    NODE_ENV,
    AgentError,
    ControlPlaneClient,
    ControlPlaneUnavailable,
    state_mode,
)

logger = logging.getLogger(__name__)


@dataclass
class Session:
    rank: int
    incarnation: str = field(default_factory=lambda: uuid4().hex)
    user_id: str | None = None
    control_lease: str | None = None
    control_degraded: bool = False
    token: str | None = None
    expires: float = 0
    busy: bool = False
    uncertain: bool = False
    retain_kv: bool = False
    memory_read: bool = True
    context_ids: list = field(default_factory=list)
    # Rolling digest of ``context_ids``, so a delta request is validated in
    # O(new tokens) rather than by re-hashing the prefix.
    context_digest: PrefixDigest | None = None
    # Whether the native session already holds ``context_ids``. A restored or
    # just-created native session starts empty even when the prefix is known.
    kv_primed: bool = False
    pending_input: list = field(default_factory=list)
    active_query: str | None = None
    active_internal: str | None = None
    last_query: str | None = None
    cancelled_query: str | None = None
    uncertain_admission: str | None = None


class SessionService:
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
            snapshots[0]["gauges"].update(
                memt_fair_queued=state["queued"], memt_fair_active=state["active"],
                memt_fair_peak_active=state["peak_active"],
                memt_fair_uncertain_active=sum(
                    item.uncertain_admission is not None for item in self.sessions.values()
                ),
            )
            snapshots[0]["counters"]["memt_fair_served_total"] = sum(
                state["served"].values()
            )
            snapshots[0]["counters"]["memt_fair_timeout_total"] = sum(
                state["timeouts"].values()
            )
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

    def _check_epoch(self, epoch):
        if epoch is not None and epoch != self.epoch:
            raise SessionError("Engine epoch changed; create a new session")

    @staticmethod
    def _digest_of(state):
        if state.context_digest is None:
            state.context_digest = PrefixDigest(state.context_ids)
        return state.context_digest.hexdigest()

    def _set_context(self, state, tokens, *, primed):
        """Replace the acknowledged prefix and its running digest."""
        state.context_ids = list(tokens)
        state.context_digest = PrefixDigest(tokens) if tokens else None
        state.kv_primed = bool(primed) and state.retain_kv

    def _persist_context(self, session):
        """Write a victim's acknowledged prefix before its mirror is dropped."""
        state = self.sessions.get(session)
        directory = state_directory()
        if state is None or not directory or not state.context_ids:
            return
        continuation.save(directory, session, state.context_ids)

    def _restore_context(self, session, state):
        """Re-adopt a persisted prefix after a create restored this id."""
        directory = state_directory()
        if not directory:
            return False
        tokens = continuation.load(directory, session)
        if not tokens:
            return False
        # The native session was reopened, so KV (if any) starts unprimed: the
        # next query must carry or reconstruct the full prefix.
        self._set_context(state, tokens, primed=False)
        return True

    def _discard_context(self, session):
        directory = state_directory()
        if directory:
            continuation.remove(directory, session)

    def _check_append(self, state, append):
        """Validate a delta proof against the service's acknowledged prefix."""
        if (
            append["context_len"] != len(state.context_ids)
            or append["prefix_hash"] != self._digest_of(state)
        ):
            raise SessionError(
                "Continuation prefix mismatch; resend the full acknowledged history"
            )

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

    def _delete_control_session(self, session):
        if self.state_control is None:
            return
        try:
            self.state_control.delete_session(session, force=True)
        except AgentError as error:
            logger.warning(
                "State catalog cleanup failed for session %s: %s", session, error
            )

    def _release_control_lease(self, session, state):
        token, state.control_lease = state.control_lease, None
        if self.state_control is None or token is None:
            return
        try:
            self.state_control.lease(session, "release", token=token)
        except AgentError as error:
            logger.warning(
                "State control-plane lease release failed for session %s: %s",
                session,
                error,
            )

    def _acquire_control_lease(self, session, ttl):
        try:
            return self.state_control.lease(
                session, "acquire", ttl=ttl, holder=self.node_id
            )["token"]
        except AgentError as error:
            if error.status != 409:
                raise
            # A restarted control plane can still hold this node's orphan lease.
            # The local service is authoritative and holds no active writer here.
            return self.state_control.lease(
                session,
                "acquire",
                ttl=ttl,
                holder=self.node_id,
                force=True,
            )["token"]

    def _require_control_lease(self, session, state):
        if self.state_control is None or state.control_lease is not None:
            return
        if state.control_degraded:
            raise SessionError(
                "State control plane is unavailable; writes are disabled "
                "until it recovers"
            )
        raise SessionError("State control plane lease is required")

    def _abort_control_transaction(self, session, state, transaction):
        if (
            self.state_control is None
            or state.control_lease is None
            or transaction is None
        ):
            return
        try:
            self.state_control.transaction(
                session, "abort", state.control_lease, transaction_id=transaction
            )
        except AgentError as error:
            logger.warning(
                "State control-plane abort failed for %s/%s: %s",
                session,
                transaction,
                error,
            )

    async def _report_state(self, session, state):
        if self.state_control is None or state.control_lease is None:
            return
        try:
            # Telemetry must not mark a committed session uncertain on failure.
            observation = await self.channel().call(
                state.rank, "state", session=session, incarnation=state.incarnation
            )
            self.state_control.report_state(
                session,
                int(observation.get("resident_bytes", 0)),
                node_id=self.node_id,
                lease=state.control_lease,
            )
        except Exception as error:
            logger.warning("State report failed for session %s: %s", session, error)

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

    async def _acquire(self, session, state, ttl):
        if state.busy or (state.token and self.clock() < state.expires):
            raise SessionError("Session lease is held by another operation")
        control_token = None
        if self.state_control is not None:
            try:
                control_token = self._acquire_control_lease(session, ttl)
            except ControlPlaneUnavailable as error:
                # Already admitted sessions keep working on the local lease.
                state.control_degraded = True
                logger.warning(
                    "State control plane unavailable; serving local lease for %s: %s",
                    session,
                    error,
                )
            except (AgentError, KeyError, TypeError) as error:
                raise SessionError(
                    f"State control plane rejected lease: {error}"
                ) from error
        state.busy = True
        try:
            # Expiration is reclaimed lazily, always after a worker fence.
            if state.token or state.uncertain:
                await self._recover(state, session)
            state.token = uuid4().hex
            state.expires = self.clock() + ttl
            state.control_lease = control_token
            state.control_degraded = (
                control_token is None and self.state_control is not None
            )
            return {"lease": state.token, "ttl": ttl}
        except BaseException:
            if control_token is not None and self.state_control is not None:
                try:
                    self.state_control.lease(session, "release", token=control_token)
                except AgentError as error:
                    logger.warning(
                        "State control-plane lease rollback failed for %s: %s",
                        session,
                        error,
                    )
            raise
        finally:
            state.busy = False

    async def _renew(self, session, state, ttl):
        if self.state_control is not None and state.control_lease is not None:
            try:
                self.state_control.lease(
                    session, "renew", ttl=ttl, token=state.control_lease
                )
            except AgentError as error:
                # The local lease stays authoritative for admitted work; the
                # control-plane copy expires and can be reacquired later.
                logger.warning(
                    "State control-plane lease renew failed for %s: %s", session, error
                )
        state.expires = self.clock() + ttl
        return {"ttl": ttl}

    async def _release(self, session, state):
        result = await self._recover(state, session)
        state.token = None
        self._release_control_lease(session, state)
        return result

    async def _recover_control(self, session, state, ttl):
        result = await self._recover(state, session)
        state.expires = self.clock() + ttl
        return result

    @staticmethod
    def _string_arguments(**arguments):
        if any(
            not isinstance(value, str)
            or not value
            or len(value) > MAX_CONTROL_ARGUMENT_LENGTH
            for value in arguments.values()
        ):
            raise ValueError("Control arguments must be nonempty bounded strings")
        return arguments

    @staticmethod
    def _clear_context(state):
        # Even a lost acknowledgement may follow native KV invalidation.
        state.context_ids.clear()
        state.context_digest = None
        state.kv_primed = False
        state.last_query = None
        state.cancelled_query = None

    async def _reset_native_context(self, state, operation):
        """Clear acknowledged context only after the worker confirms the reset.

        A correlated SessionError/ValueError means the worker rejected the
        action before touching native KV, so the acknowledged prefix stays
        valid. A transport failure may follow a real KV reset, so it is treated
        as uncertain and the next turn must replay from an empty context.
        """
        try:
            result = await operation()
        except (ValueError, SessionError):
            raise
        except BaseException:
            self._clear_context(state)
            raise
        self._clear_context(state)
        return result

    async def _begin(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        if self.state_control is not None:
            self._require_control_lease(session, state)
            try:
                self.state_control.transaction(
                    session,
                    "begin",
                    state.control_lease,
                    transaction_id=arguments["transaction"],
                )
            except ControlPlaneUnavailable as error:
                raise SessionError(
                    "State control plane is unavailable; writes are disabled "
                    "until it recovers"
                ) from error
            except AgentError as error:
                raise SessionError(
                    f"State control plane rejected transaction: {error}"
                ) from error
        try:
            return await self._call(state, "begin", session, **arguments)
        except (SessionError, ValueError):
            self._abort_control_transaction(session, state, arguments["transaction"])
            raise

    async def _publish(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        if "memory_read" in payload:
            arguments["memory_read"] = validate_boolean(
                payload["memory_read"], "memory_read"
            )
        if self.state_control is not None:
            self._require_control_lease(session, state)
            try:
                # The catalog version gates local publication: a rejected CAS
                # must leave the Candidate unpublished.
                self.state_control.transaction(
                    session,
                    "publish",
                    state.control_lease,
                    transaction_id=arguments["transaction"],
                )
            except ControlPlaneUnavailable as error:
                # Leave the Candidate open: the client may retry after recovery.
                raise SessionError(
                    "State control plane is unavailable; publication is disabled "
                    "until it recovers"
                ) from error
            except AgentError as error:
                try:
                    await self._call(
                        state, "abort", session, transaction=arguments["transaction"]
                    )
                except Exception as cleanup:
                    logger.warning(
                        "Local abort after catalog rejection failed for %s: %s",
                        session,
                        cleanup,
                    )
                raise SessionError(
                    f"State control plane rejected publication: {error}"
                ) from error
        result = await self._reset_native_context(
            state,
            lambda: self._call(state, "publish", session, **arguments),
        )
        if "memory_read" in arguments:
            state.memory_read = arguments["memory_read"]
        await self._report_state(session, state)
        return result

    async def _abort(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        result = await self._call(state, "abort", session, **arguments)
        self._abort_control_transaction(session, state, arguments["transaction"])
        return result

    async def _status(self, session, state):
        return await self._call(state, "status", session)

    async def _reset(self, session, state):
        result = await self._reset_native_context(
            state, lambda: self._call(state, "reset", session)
        )
        self._discard_context(session)
        return result

    async def _close(self, session, state):
        result = await self._call(state, "close", session)
        del self.sessions[session]
        self._discard_context(session)
        self._delete_control_session(session)
        state.control_lease = None
        return result

    async def _kv_reset(self, session, state):
        return await self._reset_native_context(
            state, lambda: self._call(state, "kv_reset", session)
        )

    async def _export(self, payload, session, state):
        arguments = {
            "file": uuid4().hex + ".safetensors"
            if payload.get("file") is None
            else payload["file"],
            "encoding": payload.get("encoding"),
        }
        if payload.get("transaction") is not None:
            arguments["transaction"] = payload["transaction"]
        arguments = self._string_arguments(**arguments)
        overwrite = validate_boolean(payload.get("overwrite", False), "overwrite")
        transaction = arguments.get("transaction")
        try:
            if self.state_control is not None:
                self._require_control_lease(session, state)
            result = await self._call(
                state,
                "export",
                session,
                **arguments,
                overwrite=overwrite,
            )
            if self.state_control is not None:
                await self._catalog_snapshot(session, state, result)
            return result
        except (SessionError, ValueError):
            # A failed export must not leave the catalog transaction open: the
            # client rolls the local Candidate back and would retry `begin`.
            if self.state_control is not None:
                self._abort_control_transaction(session, state, transaction)
            raise

    async def _catalog_snapshot(self, session, state, result):
        """Register the worker-written file so later imports are authorized."""
        snapshot_id = result.get("snapshot_id")
        digest = result.get("content_hash")
        if not isinstance(snapshot_id, str) or not isinstance(digest, str):
            raise SessionError("Worker did not report the snapshot content identity")
        try:
            self.state_control.create_snapshot(
                session,
                snapshot_id=snapshot_id,
                size=int(result.get("bytes", 0)),
                content_hash=digest,
                lease=state.control_lease,
                version=result.get("version"),
            )
        except ControlPlaneUnavailable as error:
            # The file is written but the reply was lost. Keep it: a later
            # export retry with the same name reconciles through the 409 path.
            raise SessionError(
                "State control plane is unavailable; the snapshot is not cataloged"
            ) from error
        except AgentError as error:
            if error.status == 409 and self._snapshot_matches(
                session, snapshot_id, result
            ):
                return
            await self._discard_snapshot(state, session, snapshot_id)
            raise SessionError(
                f"State control plane rejected the snapshot: {error}"
            ) from error

    def _snapshot_matches(self, session, snapshot_id, result):
        try:
            record = self.state_control.get_snapshot(session, snapshot_id)
        except AgentError:
            return False
        return (
            record.get("content_hash") == result.get("content_hash")
            and int(record.get("bytes", -1)) == int(result.get("bytes", -2))
        )

    async def _discard_snapshot(self, state, session, snapshot_id):
        try:
            await self._call(state, "snapshot_delete", session, file=snapshot_id)
        except Exception as error:
            logger.warning(
                "Snapshot cleanup failed for %s/%s: %s", session, snapshot_id, error
            )

    async def _import(self, payload, session, state):
        arguments = self._string_arguments(
            **{key: payload.get(key) for key in ("transaction", "file", "encoding")}
        )
        if self.state_control is None:
            return await self._call(state, "import", session, **arguments)
        transaction = arguments.get("transaction")
        try:
            self._require_control_lease(session, state)
            try:
                record = self.state_control.get_snapshot(session, arguments["file"])
            except ControlPlaneUnavailable as error:
                raise SessionError(
                    "State control plane is unavailable; imports are disabled "
                    "until it recovers"
                ) from error
            except AgentError as error:
                raise SessionError(
                    f"State control plane has no such snapshot: {error}"
                ) from error
            digest = record.get("content_hash")
            if not isinstance(digest, str) or not digest:
                raise SessionError("Cataloged snapshot has no content hash")
            return await self._call(
                state, "import", session, **arguments, content_hash=digest
            )
        except (SessionError, ValueError):
            self._abort_control_transaction(session, state, transaction)
            raise

    async def _memory_read(self, payload, session, state):
        enabled = validate_boolean(payload.get("enabled"), "enabled")
        result = await self._reset_native_context(
            state,
            lambda: self._call(state, "memory_read", session, enabled=enabled),
        )
        state.memory_read = enabled
        return result

    async def prepare(self, payload):
        self._check_epoch(payload.get("memt_epoch"))
        request = validate_payload(payload, max_prefill_tokens=self.max_prefill_tokens)
        from memt_stack.inference.runtime.features import enabled

        native_radix = enabled("NATIVE_RADIX_CACHE")
        if native_radix and any(
            payload.get(name) is not None
            for name in (
                "positional_embed_overrides",
                "token_type_ids",
                "lora_path",
                "lora_id",
                "extra_key",
            )
        ):
            raise ValueError(
                "Memory prefix namespaces require fixed model inputs and server-assigned extra_key"
            )
        state = self._owned(request.session, payload.get("memt_lease"))
        if payload.get("session_params") and not state.retain_kv:
            raise SessionError("Session was not created with retain_kv")
        ids = payload["input_ids"]
        append = payload.get("memt_append")
        forwarded_ids = None
        if request.operation == "query" and append is not None:
            if not state.retain_kv:
                raise SessionError("Delta continuation requires a retained-KV session")
            self._check_append(state, append)
            full = state.context_ids + list(ids)
            if len(full) > self.max_prefill_tokens:
                raise ValueError(
                    "Continuation exceeds max_prefill_tokens when reconstructing "
                    "the acknowledged prefix"
                )
            state.pending_input = full
            # A primed native session holds the prefix, so only the tail is
            # native work. A restored/reopened one must receive the whole
            # prefix or its positions and restored KV would not line up.
            forwarded_ids = list(ids) if state.kv_primed else full
        elif request.operation == "query" and state.retain_kv:
            prefix = state.context_ids
            if ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
                raise SessionError(
                    "KV continuation requires the exact acknowledged token prefix"
                )
            state.pending_input = list(ids)
            # After a restore the native session was reopened, so it must adopt
            # the whole prefix even though the service already knows it.
            forwarded_ids = list(ids[len(prefix) :]) if state.kv_primed else list(ids)
        permit = None
        if self.fairness is not None:
            permit = await self.fairness.acquire(
                self._tenant_sessions.get(request.session, self._default_tenant)
            )
            try:
                state = self._owned(request.session, payload.get("memt_lease"))
            except BaseException:
                self.fairness.release(permit)
                raise
        state.busy = True
        # Never let reused public RIDs authorize an old, still-retiring request.
        internal = MemoryRequest(
            request.session, request.operation, uuid4().hex, length=request.length
        )
        if permit is not None:
            self._admission_permits[internal.rid] = permit
        if request.operation == "query":
            state.active_query = request.rid
            state.active_internal = internal.rid
            state.cancelled_query = None
        try:
            prepared = await self._call(
                state,
                "prepare",
                request.session,
                request_id=internal.rid,
                transaction=payload.get("memt_transaction"),
                receipt=request.nonce,
            )
            cache_key = None
            if native_radix:
                from memt_stack.inference.runtime.session.prefix_cache import cache_namespace

                # Only server-configured tenants may share across sessions.
                # Unassigned sessions receive isolated incarnation namespaces.
                owner = self._tenant_sessions.get(request.session) or (
                    "session:" + request.session + ":" + state.incarnation
                )
                try:
                    cache_key = cache_namespace(
                        self.epoch,
                        state.rank,
                        prepared.get("prefix_cache_identity"),
                        owner=owner,
                        write_nonce=internal.nonce
                        if request.operation == "commit"
                        else None,
                    )
                except (ValueError, AttributeError):
                    await self._call(
                        state, "fence", request.session, request_id=internal.rid
                    )
                    raise SessionError(
                        "Worker did not confirm a valid prefix-cache identity"
                    )
        except BaseException:
            state.busy = False
            state.active_query = state.active_internal = None
            if permit is not None:
                if state.uncertain:
                    state.uncertain_admission = internal.rid
                else:
                    self._release_admission(internal.rid)
            raise
        forwarded = dict(payload)
        forwarded.pop("memt_lease", None)
        forwarded.pop("memt_transaction", None)
        forwarded.pop("memt_epoch", None)
        forwarded.pop("memt_append", None)
        forwarded.update(rid=internal.rid, routed_dp_rank=state.rank)
        if cache_key is not None:
            forwarded["extra_key"] = cache_key
        if forwarded_ids is not None:
            forwarded["input_ids"] = forwarded_ids
        if request.operation == "query" and state.retain_kv:
            forwarded["session_params"] = {"id": request.session}
        return request, internal, state, forwarded

    async def finish(self, request, internal, state, *, success, result=None):
        fenced = False
        try:
            status = await self._call(
                state, "fence", request.session, request_id=internal.rid
            )
            fenced = True
            if (
                success
                and request.operation == "commit"
                and status.get("receipts", {}).get(request.nonce)
                != ReceiptStatus.APPLIED
            ):
                raise SessionError("Commit did not finish; abort this transaction")
            if request.operation == "query" and state.retain_kv:
                # A memory fence retires authorization; native abort cleanup may
                # need another scheduler iteration before releasing KV/Mamba.
                deadline = self.clock() + RETIRE_TIMEOUT_SECONDS
                while True:
                    observation = await self._call(state, "status", request.session)
                    if not observation["kv"]["inflight"]:
                        break
                    if self.clock() >= deadline:
                        state.uncertain = True
                        raise TimeoutError("Native KV retirement timed out")
                    await asyncio.sleep(RETIRE_POLL_SECONDS)
                if success and state.cancelled_query != request.rid:
                    output = (
                        result.get("output_ids") if isinstance(result, dict) else None
                    )
                    if not isinstance(output, list) or any(
                        type(output_token) is not int for output_token in output
                    ):
                        state.uncertain = True
                        raise SessionError("Missing authoritative output token IDs")
                    self._set_context(state, state.pending_input + output, primed=True)
                    result["memt_kv"] = observation["kv"]
                else:
                    # Native abort drops KV and retains old token arrays. Reset
                    # that internal cache context explicitly before full replay,
                    # but keep the pre-turn prefix authoritative so a retry can
                    # still use the delta form.
                    await self._call(state, "kv_reset", request.session)
                    state.kv_primed = False
                state.pending_input.clear()
            if request.operation == "query":
                state.last_query = request.rid
                if state.cancelled_query == request.rid:
                    raise SessionError("Query cancelled by its lease owner")
            return status
        finally:
            state.active_query = state.active_internal = None
            state.busy = False
            if not fenced:
                # Even a correlated refusal is not a retirement receipt.
                state.uncertain = True
            if internal.rid in self._admission_permits:
                if state.uncertain:
                    state.uncertain_admission = internal.rid
                else:
                    self._release_admission(internal.rid)
