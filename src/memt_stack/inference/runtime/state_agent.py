# 把控制面的会话/租约/事务元数据与本机 WorkerSessions 数据面组合成同进程状态 Agent。

"""Control-plane metadata around the local state data plane.

State bytes never leave the inference node. The control plane only sees session,
lease and transaction metadata plus resident-byte reports. ``MEMT_STATE_MODE``
selects the deployment: ``embedded`` (default) keeps existing behaviour and
``service`` enables the control plane.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol

from memt_stack.inference.protocol import ReceiptStatus, SessionError

MODE_ENV = "MEMT_STATE_MODE"
URL_ENV = "MEMT_STATE_URL"
API_KEY_ENV = "MEMT_STATE_API_KEY"
NODE_ENV = "MEMT_STATE_NODE_ID"


class AgentError(RuntimeError):
    """The control plane or the local backend rejected an operation."""

    def __init__(self, message, *, status=None):
        super().__init__(message)
        self.status = status


class ControlPlaneUnavailable(AgentError):
    """The control plane could not be reached or failed internally."""


def state_mode(*, environment=None):
    environment = os.environ if environment is None else environment
    mode = environment.get(MODE_ENV, "embedded")
    if mode not in ("embedded", "service"):
        raise ValueError(f"{MODE_ENV} must be embedded or service")
    return mode


class ControlPlaneClient:
    """Control-plane HTTP/JSON client (standard library only)."""

    def __init__(self, base_url, api_key, *, timeout=10.0, transport=None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

    @classmethod
    def from_environment(cls, *, environment=None):
        environment = os.environ if environment is None else environment
        url = environment.get(URL_ENV, "").strip()
        key = environment.get(API_KEY_ENV, "").strip()
        if not url or not key:
            raise ValueError(
                f"{MODE_ENV}=service requires {URL_ENV} and {API_KEY_ENV}"
            )
        return cls(url, key)

    def _call(self, method, path, payload=None):
        if self._transport is not None:
            return self._transport(method, path, payload)
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            body = error.read().decode(errors="replace")
            message = f"{method} {path} failed: {error.code} {body}"
            # 5xx is the control plane failing, not a decision about this call.
            if error.code >= 500:
                raise ControlPlaneUnavailable(message, status=error.code) from error
            raise AgentError(message, status=error.code) from error
        except (OSError, ValueError) as error:
            raise ControlPlaneUnavailable(f"{method} {path} failed: {error}") from error

    def create_session(self, user_id, model_identity, *, session_id=None, node_id=None):
        payload = {"model_identity": model_identity}
        if session_id is not None:
            payload["session_id"] = session_id
        if node_id is not None:
            payload["node_id"] = node_id
        return self._call("POST", f"/v1/users/{user_id}/sessions", payload)

    def delete_session(self, session_id, *, force=False):
        suffix = "?force=true" if force else ""
        return self._call("DELETE", f"/v1/sessions/{session_id}{suffix}")

    def lease(
        self, session_id, action, *, ttl=30.0, token=None, holder=None, force=False
    ):
        payload = {"action": action, "ttl": ttl}
        if token is not None:
            payload["token"] = token
        if holder is not None:
            payload["holder"] = holder
        if force:
            payload["force"] = True
        return self._call("POST", f"/v1/sessions/{session_id}/lease", payload)

    def transaction(self, session_id, action, lease, *, transaction_id=None):
        payload = {"action": action, "lease": lease}
        if transaction_id is not None:
            payload["transaction_id"] = transaction_id
        return self._call("POST", f"/v1/sessions/{session_id}/transactions", payload)

    def report_state(self, session_id, resident_bytes, *, node_id=None, lease=None):
        payload = {"resident_bytes": resident_bytes}
        if node_id is not None:
            payload["node_id"] = node_id
        if lease is not None:
            payload["lease"] = lease
        return self._call("POST", f"/v1/sessions/{session_id}/state", payload)

    def create_snapshot(
        self,
        session_id,
        *,
        snapshot_id,
        size,
        content_hash,
        lease,
        version=None,
        tier="cold",
        ttl=None,
    ):
        payload = {
            "snapshot_id": snapshot_id,
            "bytes": size,
            "content_hash": content_hash,
            "tier": tier,
            "lease": lease,
        }
        if version is not None:
            payload["version"] = version
        if ttl is not None:
            payload["ttl"] = ttl
        return self._call("POST", f"/v1/sessions/{session_id}/snapshots", payload)

    def get_snapshot(self, session_id, snapshot_id):
        return self._call(
            "GET", f"/v1/sessions/{session_id}/snapshots/{snapshot_id}"
        )


class StateBackend(Protocol):
    """Local data-plane operations implemented by the MemT runtime."""

    def pin(self, session_id, version):
        """Admit local state and return a backend handle."""

    def unpin(self, handle):
        """Release the local admission."""

    def prepare_commit(self, session_id, transaction_id):
        """Verify the Candidate is ready for publication."""

    def abort_commit(self, session_id, transaction_id):
        """Discard an unpublished Candidate."""

    def prefetch(self, session_id, version):
        """Warm a cold version before first use."""

    def evict(self, session_id, tier):
        """Move state to the requested tier."""

    def capacity(self):
        """Return local capacity and queue watermarks."""


class WorkerSessionsBackend:
    """Bind WorkerSessions and its pools to :class:`StateAgent` operations.

    P0 owns no cold tier: ``prefetch`` and ``evict`` only validate the session.
    Whole-state Host/GPU migration stays with the residency manager so the agent
    cannot fight the layer-level admission path.
    """

    def __init__(self, sessions, pool=None, *, host_pool=None):
        self.sessions = sessions
        self.pool = pool if pool is not None else getattr(sessions, "pool", None)
        self.host_pool = host_pool

    def pin(self, session_id, version):
        self.sessions.require(session_id)
        record = self.sessions.states.inspect(self.sessions.sessions[session_id])
        if version is not None and version != record.content_version:
            raise AgentError(
                f"Session {session_id} has content version {record.content_version}, "
                f"not {version}"
            )
        return {
            "session_id": session_id,
            "state_id": record.handle.state_id,
            "version": record.content_version,
            "resident_bytes": self.resident_bytes(session_id),
        }

    def unpin(self, handle):
        return None

    def prepare_commit(self, session_id, transaction_id):
        try:
            transaction = self.sessions.transaction(session_id, transaction_id)
        except SessionError as error:
            raise AgentError(str(error)) from error
        if any(
            status != ReceiptStatus.APPLIED for status in transaction.receipts.values()
        ):
            raise AgentError("Transaction has incomplete or aborted requests")
        return self.sessions.publish_decision(session_id, transaction_id)

    def abort_commit(self, session_id, transaction_id):
        return None

    def prefetch(self, session_id, version):
        self.sessions.require(session_id)
        return {"session_id": session_id, "version": version}

    def evict(self, session_id, tier):
        self.sessions.require(session_id)
        return {"session_id": session_id, "tier": tier}

    def capacity(self):
        return {
            "sessions": len(self.sessions.sessions),
            "transactions": len(self.sessions.transactions),
            "requests": len(self.sessions.requests),
            "gpu_slots_total": getattr(self.pool, "capacity", 0),
            "gpu_slots_free": getattr(self.pool, "free_slots", 0),
            "gpu_state_bytes": getattr(self.pool, "nbytes", 0),
            "host_slots_total": getattr(self.host_pool, "capacity", 0),
            "host_slots_free": getattr(self.host_pool, "free_slots", 0),
        }

    def resident_bytes(self, session_id):
        """Approximate one session's resident bytes from its occupied slots."""
        self.sessions.require(session_id)
        record = self.sessions.states.inspect(self.sessions.sessions[session_id])
        # One logical state occupies at most one GPU, Host and external slot.
        gpu_bytes = 0
        capacity = getattr(self.pool, "capacity", 0)
        if capacity:
            gpu_bytes = getattr(self.pool, "nbytes", 0) // capacity
        host_bytes = 0
        host_capacity = getattr(self.host_pool, "capacity", 0)
        if host_capacity:
            host_bytes = getattr(self.host_pool, "nbytes", 0) // host_capacity
        total = 0
        if record.gpu_slot is not None or record.external_slot is not None:
            total += gpu_bytes
        if record.host_slot is not None:
            total += host_bytes
        return total


class StateAgent:
    """Same-process agent: local state operations plus capacity reporting."""

    def __init__(self, backend: StateBackend):
        self.backend = backend

    def pin(self, session_id, version):
        return self.backend.pin(session_id, version)

    def unpin(self, handle):
        return self.backend.unpin(handle)

    def prepare_commit(self, session_id, transaction_id):
        return self.backend.prepare_commit(session_id, transaction_id)

    def abort_commit(self, session_id, transaction_id):
        return self.backend.abort_commit(session_id, transaction_id)

    def prefetch(self, session_id, version):
        return self.backend.prefetch(session_id, version)

    def evict(self, session_id, tier):
        return self.backend.evict(session_id, tier)

    def capacity(self):
        return self.backend.capacity()

    def resident_bytes(self, session_id):
        return self.backend.resident_bytes(session_id)
