"""同进程 Agent 接口测试（假控制面 + 内存后端）。"""

import pytest

from memt_stack.state_service.agent import (
    AgentError,
    ControlPlaneClient,
    InMemoryBackend,
    StateAgent,
)


class FakeControl:
    def __init__(self):
        self.calls = []
        self.fail_publish = False

    def lease(self, session_id, action, *, ttl=30.0, token=None, holder=None):
        self.calls.append(("lease", action, session_id))
        return {"token": token or "tok-1", "epoch": 1, "expires_at": 1.0}

    def transaction(self, session_id, action, lease, *, transaction_id=None):
        self.calls.append(("tx", action, transaction_id))
        if action == "publish" and self.fail_publish:
            raise AgentError("publish failed")
        status = "published" if action == "publish" else "open"
        return {"id": transaction_id, "status": status, "result_version": 1}

    def report_state(self, session_id, resident_bytes, *, node_id=None, lease=None):
        self.calls.append(("state", resident_bytes, node_id))
        return {"session_id": session_id, "resident_bytes": resident_bytes}


def test_lease_context_acquires_and_releases():
    control, backend = FakeControl(), InMemoryBackend()
    agent = StateAgent(control, backend, node_id="node-1")
    with agent.lease("s-1", ttl=15) as token:
        assert token == "tok-1"
    assert ("lease", "acquire", "s-1") in control.calls
    assert ("lease", "release", "s-1") in control.calls


def test_commit_prepares_then_publishes():
    control, backend = FakeControl(), InMemoryBackend()
    agent = StateAgent(control, backend, node_id="node-1")
    result = agent.commit("s-1", "tok-1", "tx-1")
    assert result["status"] == "published"
    assert backend.prepared["tx-1"] == "s-1"
    assert ("tx", "publish", "tx-1") in control.calls


def test_commit_failure_aborts_candidate():
    control, backend = FakeControl(), InMemoryBackend()
    control.fail_publish = True
    agent = StateAgent(control, backend, node_id="node-1")
    with pytest.raises(AgentError):
        agent.commit("s-1", "tok-1", "tx-1")
    assert "tx-1" not in backend.prepared


def test_pin_reports_resident_bytes():
    control, backend = FakeControl(), InMemoryBackend()
    backend.resident_bytes = 8192
    agent = StateAgent(control, backend, node_id="node-1")
    handle = agent.pin("s-1", "tok-1", version=3)
    assert handle == {"session_id": "s-1", "version": 3}
    assert ("state", 8192, "node-1") in control.calls


def test_abort_clears_backend_candidate():
    control, backend = FakeControl(), InMemoryBackend()
    agent = StateAgent(control, backend, node_id="node-1")
    backend.prepare_commit("s-1", "tx-1")
    agent.abort("s-1", "tok-1", "tx-1")
    assert "tx-1" not in backend.prepared
    assert ("tx", "abort", "tx-1") in control.calls


def test_control_client_builds_paths():
    seen = []

    def transport(method, path, payload):
        seen.append((method, path, payload))
        return {"ok": True}

    client = ControlPlaneClient("http://state", "key", transport=transport)
    client.create_session("u-1", "memt-nano", session_id="s-1", node_id="node-1")
    client.lease("s-1", "acquire", ttl=20, holder="node-1")
    client.transaction("s-1", "begin", "tok", transaction_id="tx-1")
    client.report_state("s-1", 1024, node_id="node-1", lease="tok")

    assert seen[0] == (
        "POST",
        "/v1/users/u-1/sessions",
        {"model_identity": "memt-nano", "session_id": "s-1", "node_id": "node-1"},
    )
    assert seen[1][1] == "/v1/sessions/s-1/lease"
    assert seen[2][1] == "/v1/sessions/s-1/transactions"
    assert seen[3][1] == "/v1/sessions/s-1/state"
