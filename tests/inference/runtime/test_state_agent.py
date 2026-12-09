import asyncio
import io
import urllib.error

import pytest

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.server.service import SessionService
from memt_stack.inference.runtime.session.worker_sessions import WorkerSessions
from memt_stack.inference.runtime.state_agent import (
    AgentError,
    ControlPlaneClient,
    ControlPlaneUnavailable,
    StateAgent,
    WorkerSessionsBackend,
)
from tests.inference.fixtures.state_fixtures import pool


def test_backend_binds_worker_sessions_and_transactions():
    sessions = WorkerSessions(pool())
    agent = StateAgent(WorkerSessionsBackend(sessions))
    sessions.create("s")
    sessions.states.mark_commit_applied(sessions.sessions["s"])

    handle = agent.pin("s", 1)
    assert handle["session_id"] == "s"
    assert handle["resident_bytes"] > 0
    assert agent.capacity()["gpu_slots_total"] == sessions.pool.capacity
    assert agent.capacity()["sessions"] == 1

    with pytest.raises(AgentError, match="content version"):
        agent.pin("s", 0)
    with pytest.raises(AgentError, match="Unknown transaction"):
        agent.prepare_commit("s", "missing")

    sessions.begin("s", "t")
    decision = agent.prepare_commit("s", "t")
    assert decision["base_version"] == 1
    assert decision["receipts"] == []
    agent.abort_commit("s", "t")
    sessions.abort("s", "t")
    sessions.reset("s", close=True)


def test_control_plane_client_shapes_metadata_calls():
    calls = []

    def transport(method, path, payload):
        calls.append((method, path, payload))
        if path.endswith("/lease"):
            return {"token": "t"}
        return {"ok": True}

    client = ControlPlaneClient("http://state", "key", transport=transport)
    assert client.lease("s", "acquire", ttl=5, holder="n")["token"] == "t"
    client.transaction("s", "publish", "t", transaction_id="x")
    client.report_state("s", 10, node_id="n", lease="t")
    client.delete_session("s", force=True)

    assert calls[0] == (
        "POST",
        "/v1/sessions/s/lease",
        {"action": "acquire", "ttl": 5, "holder": "n"},
    )
    assert calls[1] == (
        "POST",
        "/v1/sessions/s/transactions",
        {"action": "publish", "lease": "t", "transaction_id": "x"},
    )
    assert calls[2] == (
        "POST",
        "/v1/sessions/s/state",
        {"resident_bytes": 10, "node_id": "n", "lease": "t"},
    )
    assert calls[3] == ("DELETE", "/v1/sessions/s?force=true", None)


def test_client_distinguishes_unavailable_from_rejection(monkeypatch):
    def down(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", down)
    client = ControlPlaneClient("http://state", "key")
    with pytest.raises(ControlPlaneUnavailable):
        client.delete_session("s")

    def conflict(*args, **kwargs):
        raise urllib.error.HTTPError(
            "http://state/v1/sessions/s",
            409,
            "conflict",
            hdrs=None,
            fp=io.BytesIO(b"already leased"),
        )

    monkeypatch.setattr("urllib.request.urlopen", conflict)
    with pytest.raises(AgentError) as error:
        client.lease("s", "acquire")
    assert not isinstance(error.value, ControlPlaneUnavailable)
    assert error.value.status == 409


class FakeChannel:
    def __init__(self, events=None):
        self.calls = []
        self.events = events

    async def call(self, rank, action, **payload):
        self.calls.append((action, payload))
        if self.events is not None:
            self.events.append(("worker", action))
        if action == "state":
            return {"capacity": {}, "resident_bytes": 4096}
        return {"status": "idle"}


class FakeControl:
    def __init__(self, events):
        self.events = events
        self.lease_token = None
        self.snapshots = {}

    def create_session(self, user_id, model_identity, *, session_id=None, node_id=None):
        self.events.append(("create_session", user_id, session_id))
        return {}

    def delete_session(self, session_id, *, force=False):
        self.events.append(("delete_session", session_id, force))

    def lease(
        self, session_id, action, *, ttl=30.0, token=None, holder=None, force=False
    ):
        self.events.append(("lease", action, session_id))
        if action == "acquire":
            self.lease_token = "ctl-token"
            return {"token": self.lease_token}
        return {"token": token}

    def transaction(self, session_id, action, lease, *, transaction_id=None):
        self.events.append(("transaction", action, session_id, transaction_id))

    def report_state(self, session_id, resident_bytes, *, node_id=None, lease=None):
        self.events.append(("report_state", session_id, resident_bytes))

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
        self.events.append(
            ("create_snapshot", session_id, snapshot_id, version, content_hash)
        )
        self.snapshots[(session_id, snapshot_id)] = {
            "version": version,
            "bytes": size,
            "content_hash": content_hash,
        }
        return self.snapshots[(session_id, snapshot_id)]

    def get_snapshot(self, session_id, snapshot_id):
        self.events.append(("get_snapshot", session_id, snapshot_id))
        record = self.snapshots.get((session_id, snapshot_id))
        if record is None:
            raise AgentError("snapshot not found", status=404)
        return record


def identity():
    return dict(
        chunk_tokens=64,
        max_prefill_tokens=72,
        snapshot_identity="memt-test",
        memt_runtime=dict(
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            min_kv_tokens=1,
        ),
    )


def test_session_service_mirrors_catalog_leases_and_transactions(monkeypatch):
    monkeypatch.setenv("MEMT_STATE_MODE", "service")
    events = []
    channel = FakeChannel(events)
    control = FakeControl(events)
    service = SessionService(
        lambda: channel, identity(), dp_size=1, control_plane=control
    )

    async def scenario():
        await service.control(
            {"action": "create", "session": "a", "user_id": "u1"}
        )
        await service.control({"action": "acquire", "session": "a", "ttl": 30})
        lease = service.sessions["a"].token
        await service.control(
            {"action": "begin", "session": "a", "lease": lease, "transaction": "t"}
        )
        await service.control(
            {"action": "publish", "session": "a", "lease": lease, "transaction": "t"}
        )
        await service.control({"action": "release", "session": "a", "lease": lease})
        await service.control({"action": "acquire", "session": "a", "ttl": 30})
        lease = service.sessions["a"].token
        await service.control({"action": "close", "session": "a", "lease": lease})

    asyncio.run(scenario())

    assert events[0] == ("create_session", "u1", "a")
    assert ("lease", "acquire", "a") in events
    begin = events.index(("transaction", "begin", "a", "t"))
    publish = events.index(("transaction", "publish", "a", "t"))
    local_publish = events.index(("worker", "publish"))
    report = events.index(("report_state", "a", 4096))
    assert begin < publish < local_publish < report
    assert ("lease", "release", "a") in events
    assert events[-1] == ("delete_session", "a", True)
    assert "a" not in service.sessions


def test_service_mode_requires_user_identity(monkeypatch):
    monkeypatch.setenv("MEMT_STATE_MODE", "service")
    service = SessionService(
        lambda: FakeChannel(), identity(), dp_size=1, control_plane=FakeControl([])
    )
    with pytest.raises(ValueError, match="user_id"):
        asyncio.run(service.control({"action": "create", "session": "a"}))


class UnavailableControl(FakeControl):
    def lease(self, session_id, action, *, ttl=30.0, token=None, holder=None, force=False):
        raise ControlPlaneUnavailable("connection refused")

    def transaction(self, session_id, action, lease, *, transaction_id=None):
        raise ControlPlaneUnavailable("connection refused")


def test_service_mode_degrades_reads_and_blocks_writes(monkeypatch):
    monkeypatch.setenv("MEMT_STATE_MODE", "service")
    events = []
    service = SessionService(
        lambda: FakeChannel(events),
        identity(),
        dp_size=1,
        control_plane=UnavailableControl(events),
    )

    async def scenario():
        await service.control({"action": "create", "session": "a", "user_id": "u1"})
        lease = (await service.control({"action": "acquire", "session": "a"}))["lease"]
        # Reads keep their local lease even though the catalog is unreachable.
        assert service.sessions["a"].control_lease is None
        with pytest.raises(SessionError, match="writes are disabled"):
            await service.control(
                {"action": "begin", "session": "a", "lease": lease, "transaction": "t"}
            )
        with pytest.raises(SessionError, match="writes are disabled"):
            await service.control(
                {
                    "action": "publish",
                    "session": "a",
                    "lease": lease,
                    "transaction": "t",
                }
            )
        await service.control({"action": "release", "session": "a", "lease": lease})
        await service.control({"action": "acquire", "session": "a"})
        lease = service.sessions["a"].token
        await service.control({"action": "close", "session": "a", "lease": lease})

    asyncio.run(scenario())
    assert ("worker", "begin") not in events
    assert ("worker", "publish") not in events
    assert "a" not in service.sessions


class AttachedControl(FakeControl):
    def create_session(self, user_id, model_identity, *, session_id=None, node_id=None):
        self.events.append(("create_session", user_id, session_id))
        return {
            "id": session_id,
            "user_id": user_id,
            "model_identity": model_identity,
            "attached": True,
        }


class FailingCreateChannel(FakeChannel):
    async def call(self, rank, action, **payload):
        if action == "create":
            raise SessionError("worker rejected create")
        return await super().call(rank, action, **payload)


def test_reattach_failure_keeps_catalog_session(monkeypatch):
    monkeypatch.setenv("MEMT_STATE_MODE", "service")
    events = []
    service = SessionService(
        lambda: FailingCreateChannel(events),
        identity(),
        dp_size=1,
        control_plane=AttachedControl(events),
    )

    with pytest.raises(SessionError):
        asyncio.run(service.control({"action": "create", "session": "a", "user_id": "u1"}))

    assert events[0] == ("create_session", "u1", "a")
    # 重附着复用既有目录记录，本地建会话失败时不能级联删除它。
    assert ("delete_session", "a", True) not in events
    assert "a" not in service.sessions


class StaleLeaseControl(FakeControl):
    def lease(
        self, session_id, action, *, ttl=30.0, token=None, holder=None, force=False
    ):
        self.events.append(("lease", action, session_id, "force" if force else "normal"))
        if action == "acquire" and not force:
            raise AgentError("session already has an active lease", status=409)
        if action == "acquire":
            return {"token": "forced-token"}
        return {"token": token}


class SnapshotChannel(FakeChannel):
    def __init__(self, events=None):
        super().__init__(events)
        self.deleted = []
        self.import_hash = None

    async def call(self, rank, action, **payload):
        self.calls.append((action, payload))
        if self.events is not None:
            self.events.append(("worker", action))
        if action == "export":
            file = payload["file"]
            return {
                "snapshot_id": file,
                "file": file,
                "format": "memt-safetensors-v1",
                "has_memory": True,
                "bytes": 8,
                "content_hash": "digest",
                "version": 1,
            }
        if action == "import":
            self.import_hash = payload.get("content_hash")
            return {
                "snapshot_id": payload["file"],
                "file": payload["file"],
                "format": "memt-safetensors-v1",
                "has_memory": True,
                "bytes": 8,
                "content_hash": "digest",
            }
        if action == "snapshot_delete":
            self.deleted.append(payload["file"])
            return {"deleted": True}
        return await super().call(rank, action, **payload)


def test_service_mode_catalogs_export_and_requires_cataloged_import(monkeypatch):
    monkeypatch.setenv("MEMT_STATE_MODE", "service")
    events = []
    channel = SnapshotChannel(events)
    control = FakeControl(events)
    service = SessionService(
        lambda: channel, identity(), dp_size=1, control_plane=control
    )

    async def scenario():
        await service.control({"action": "create", "session": "a", "user_id": "u1"})
        await service.control({"action": "acquire", "session": "a"})
        lease = service.sessions["a"].token
        exported = await service.control(
            {
                "action": "export",
                "session": "a",
                "lease": lease,
                "file": "snap.safetensors",
                "encoding": "test",
            }
        )
        assert exported["content_hash"] == "digest"
        assert (
            "create_snapshot",
            "a",
            "snap.safetensors",
            1,
            "digest",
        ) in events
        imported = await service.control(
            {
                "action": "import",
                "session": "a",
                "lease": lease,
                "file": "snap.safetensors",
                "encoding": "test",
                "transaction": "t",
            }
        )
        assert imported["has_memory"] is True
        assert channel.import_hash == "digest"
        with pytest.raises(SessionError, match="no such snapshot"):
            await service.control(
                {
                    "action": "import",
                    "session": "a",
                    "lease": lease,
                    "file": "unknown.safetensors",
                    "encoding": "test",
                    "transaction": "t",
                }
            )
        await service.control({"action": "close", "session": "a", "lease": lease})

    asyncio.run(scenario())


class RejectingControl(FakeControl):
    def create_snapshot(self, session_id, **payload):
        raise AgentError("snapshot count quota exceeded", status=429)


def test_service_mode_discards_snapshot_rejected_by_the_catalog(monkeypatch):
    monkeypatch.setenv("MEMT_STATE_MODE", "service")
    events = []
    channel = SnapshotChannel(events)
    service = SessionService(
        lambda: channel, identity(), dp_size=1, control_plane=RejectingControl(events)
    )

    async def scenario():
        await service.control({"action": "create", "session": "a", "user_id": "u1"})
        await service.control({"action": "acquire", "session": "a"})
        lease = service.sessions["a"].token
        with pytest.raises(SessionError, match="rejected the snapshot"):
            await service.control(
                {
                    "action": "export",
                    "session": "a",
                    "lease": lease,
                    "file": "snap.safetensors",
                    "encoding": "test",
                }
            )
        await service.control({"action": "close", "session": "a", "lease": lease})

    asyncio.run(scenario())
    assert channel.deleted == ["snap.safetensors"]


def test_service_mode_force_reacquires_orphan_lease(monkeypatch):
    monkeypatch.setenv("MEMT_STATE_MODE", "service")
    events = []
    service = SessionService(
        lambda: FakeChannel(events),
        identity(),
        dp_size=1,
        control_plane=StaleLeaseControl(events),
    )

    async def scenario():
        await service.control({"action": "create", "session": "a", "user_id": "u1"})
        await service.control({"action": "acquire", "session": "a"})
        assert service.sessions["a"].control_lease == "forced-token"
        lease = service.sessions["a"].token
        await service.control({"action": "close", "session": "a", "lease": lease})

    asyncio.run(scenario())
    assert ("lease", "acquire", "a", "normal") in events
    assert ("lease", "acquire", "a", "force") in events
