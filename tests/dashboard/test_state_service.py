"""控制面 P0 回归测试（FastAPI TestClient + 临时 SQLite）。"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from memt_stack.state_service.app import create_app

KEYS = {
    "admin-key": {"id": "admin", "role": "admin"},
    "alice-key": {"id": "alice", "role": "user"},
    "bob-key": {"id": "bob", "role": "user"},
}


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def auth(key):
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def env(tmp_path):
    clock = Clock()
    app = create_app(db_path=tmp_path / "state.db", api_keys=KEYS, clock=clock)
    return SimpleNamespace(client=TestClient(app), clock=clock)


def create_user(env, user_id, **quotas):
    response = env.client.post(
        "/v1/users", json={"user_id": user_id, **quotas}, headers=auth("admin-key")
    )
    assert response.status_code == 201, response.text
    return response.json()


def create_session(env, user_id, session_id, as_key=None, **extra):
    response = env.client.post(
        f"/v1/users/{user_id}/sessions",
        json={"session_id": session_id, "model_identity": "memt-test", **extra},
        headers=auth(as_key or "admin-key"),
    )
    return response


def acquire(env, session_id, key="alice-key", ttl=30):
    return env.client.post(
        f"/v1/sessions/{session_id}/lease",
        json={"action": "acquire", "ttl": ttl, "holder": "agent-1"},
        headers=auth(key),
    )


def test_health_and_auth(env):
    assert env.client.get("/healthz").status_code == 200
    assert env.client.get("/v1/me").status_code == 401
    me = env.client.get("/v1/me", headers=auth("alice-key"))
    assert me.status_code == 200
    assert me.json() == {"id": "alice", "role": "user"}


def test_user_and_session_ownership(env):
    create_user(env, "alice", max_sessions=1)
    create_user(env, "bob", max_sessions=2)

    first = create_session(env, "alice", "s-1", as_key="alice-key")
    assert first.status_code == 201, first.text

    # 配额：alice 只允许 1 个活跃会话
    second = create_session(env, "alice", "s-2", as_key="alice-key")
    assert second.status_code == 429

    # bob 不能读取或创建 alice 的会话
    assert env.client.get("/v1/sessions/s-1", headers=auth("bob-key")).status_code == 403
    assert create_session(env, "alice", "s-3", as_key="bob-key").status_code == 403
    assert env.client.get("/v1/sessions/s-1", headers=auth("alice-key")).status_code == 200


def test_lease_force_replaces_orphan_after_restart(env):
    create_user(env, "alice")
    create_session(env, "alice", "s-1", as_key="alice-key")

    first = acquire(env, "s-1")
    assert first.status_code == 200, first.text
    assert acquire(env, "s-1").status_code == 409

    forced = env.client.post(
        "/v1/sessions/s-1/lease",
        json={
            "action": "acquire",
            "ttl": 30,
            "holder": "agent-2",
            "force": True,
        },
        headers=auth("alice-key"),
    )
    assert forced.status_code == 200, forced.text
    assert forced.json()["token"] != first.json()["token"]
    assert forced.json()["epoch"] == first.json()["epoch"] + 1


def test_lease_lifecycle_and_expiry(env):
    create_user(env, "alice")
    create_session(env, "alice", "s-1", as_key="alice-key")

    lease = acquire(env, "s-1")
    assert lease.status_code == 200, lease.text
    token = lease.json()["token"]
    epoch = lease.json()["epoch"]
    assert epoch == 1

    assert acquire(env, "s-1").status_code == 409
    renew_bad = env.client.post(
        "/v1/sessions/s-1/lease",
        json={"action": "renew", "ttl": 30, "token": "wrong"},
        headers=auth("alice-key"),
    )
    assert renew_bad.status_code == 409

    env.clock.advance(5)
    renew = env.client.post(
        "/v1/sessions/s-1/lease",
        json={"action": "renew", "ttl": 30, "token": token},
        headers=auth("alice-key"),
    )
    assert renew.status_code == 200
    assert renew.json()["expires_at"] > lease.json()["expires_at"]

    release = env.client.post(
        "/v1/sessions/s-1/lease",
        json={"action": "release", "token": token},
        headers=auth("alice-key"),
    )
    assert release.status_code == 200
    token2 = acquire(env, "s-1").json()
    assert token2["epoch"] == 2

    env.clock.advance(31)
    expired = env.client.post(
        "/v1/sessions/s-1/lease",
        json={"action": "renew", "ttl": 30, "token": token2["token"]},
        headers=auth("alice-key"),
    )
    assert expired.status_code == 409


def test_transaction_publish_and_conflict(env):
    create_user(env, "alice")
    create_session(env, "alice", "s-1", as_key="alice-key")
    token = acquire(env, "s-1").json()["token"]

    begin = env.client.post(
        "/v1/sessions/s-1/transactions",
        json={"action": "begin", "transaction_id": "tx-1", "lease": token},
        headers=auth("alice-key"),
    )
    assert begin.status_code == 200, begin.text
    assert begin.json()["status"] == "open"
    assert begin.json()["base_version"] == 0

    # 同一会话只允许一个 open 事务
    again = env.client.post(
        "/v1/sessions/s-1/transactions",
        json={"action": "begin", "transaction_id": "tx-2", "lease": token},
        headers=auth("alice-key"),
    )
    assert again.status_code == 409

    publish = env.client.post(
        "/v1/sessions/s-1/transactions",
        json={"action": "publish", "transaction_id": "tx-1", "lease": token},
        headers=auth("alice-key"),
    )
    assert publish.status_code == 200
    assert publish.json()["status"] == "published"
    assert publish.json()["result_version"] == 1
    session = env.client.get("/v1/sessions/s-1", headers=auth("alice-key")).json()
    assert session["version"] == 1

    # 幂等重放
    replay = env.client.post(
        "/v1/sessions/s-1/transactions",
        json={"action": "publish", "transaction_id": "tx-1", "lease": token},
        headers=auth("alice-key"),
    )
    assert replay.status_code == 200
    assert replay.json()["result_version"] == 1

    # 已发布事务不能再 abort
    abort = env.client.post(
        "/v1/sessions/s-1/transactions",
        json={"action": "abort", "transaction_id": "tx-1", "lease": token},
        headers=auth("alice-key"),
    )
    assert abort.status_code == 409

    # 第二个事务从版本 1 开始
    begin2 = env.client.post(
        "/v1/sessions/s-1/transactions",
        json={"action": "begin", "transaction_id": "tx-3", "lease": token},
        headers=auth("alice-key"),
    )
    assert begin2.json()["base_version"] == 1


def test_snapshot_quota_and_lease(env):
    create_user(env, "alice", max_snapshots=1, max_snapshot_bytes=1024)
    create_session(env, "alice", "s-1", as_key="alice-key")
    token = acquire(env, "s-1").json()["token"]

    payload = {
        "snapshot_id": "snap-1",
        "bytes": 512,
        "content_hash": "abc",
        "tier": "cold",
        "lease": token,
    }
    created = env.client.post("/v1/sessions/s-1/snapshots", json=payload, headers=auth("alice-key"))
    assert created.status_code == 201, created.text

    second = dict(payload, snapshot_id="snap-2")
    assert (
        env.client.post(
            "/v1/sessions/s-1/snapshots", json=second, headers=auth("alice-key")
        ).status_code
        == 429
    )

    listed = env.client.get("/v1/sessions/s-1/snapshots", headers=auth("alice-key")).json()
    assert [s["id"] for s in listed["snapshots"]] == ["snap-1"]

    deleted = env.client.delete(
        f"/v1/sessions/s-1/snapshots/snap-1?lease={token}",
        headers=auth("alice-key"),
    )
    assert deleted.status_code == 200


def release(env, session_id, token, key="alice-key"):
    return env.client.post(
        f"/v1/sessions/{session_id}/lease",
        json={"action": "release", "token": token},
        headers=auth(key),
    )


def test_snapshot_identity_and_safe_prune(env):
    create_user(env, "alice", max_snapshots=10)
    create_session(env, "alice", "s-1", as_key="alice-key")
    token = acquire(env, "s-1").json()["token"]

    def create(snapshot_id, version, ttl=5):
        response = env.client.post(
            "/v1/sessions/s-1/snapshots",
            json={
                "snapshot_id": snapshot_id,
                "version": version,
                "bytes": 16,
                "content_hash": f"hash-{snapshot_id}",
                "tier": "cold",
                "lease": token,
                "ttl": ttl,
            },
            headers=auth("alice-key"),
        )
        assert response.status_code == 201, response.text
        return response.json()

    old = create("snap-old", 1)
    assert old["expires_at"] == env.clock.now + 5
    current = create("snap-current", 0)
    assert current["expires_at"] is not None

    fetched = env.client.get("/v1/sessions/s-1/snapshots/snap-old", headers=auth("alice-key"))
    assert fetched.status_code == 200
    assert fetched.json()["content_hash"] == "hash-snap-old"
    missing = env.client.get("/v1/sessions/s-1/snapshots/unknown", headers=auth("alice-key"))
    assert missing.status_code == 404

    env.clock.advance(10)
    # An active lease protects every snapshot of its session.
    assert env.client.post("/v1/admin/prune", headers=auth("admin-key")).json()["count"] == 0
    release(env, "s-1", token)
    pruned = env.client.post("/v1/admin/prune", headers=auth("admin-key")).json()
    # The current session version stays recoverable; the older one is reclaimed.
    assert [item["id"] for item in pruned["deleted"]] == ["snap-old"]
    listed = env.client.get("/v1/sessions/s-1/snapshots", headers=auth("alice-key")).json()[
        "snapshots"
    ]
    assert [item["id"] for item in listed] == ["snap-current"]
    usage = env.client.get("/v1/users/alice/usage", headers=auth("alice-key")).json()
    assert usage["usage"]["snapshots"] == 1


def test_prune_requires_admin(env):
    create_user(env, "alice")
    response = env.client.post("/v1/admin/prune", headers=auth("alice-key"))
    assert response.status_code == 403


def test_state_report_and_usage(env):
    create_user(env, "alice")
    create_session(env, "alice", "s-1", as_key="alice-key")
    token = acquire(env, "s-1").json()["token"]

    report = env.client.post(
        "/v1/sessions/s-1/state",
        json={"resident_bytes": 4096, "node_id": "node-1", "lease": token},
        headers=auth("alice-key"),
    )
    assert report.status_code == 200

    usage = env.client.get("/v1/users/alice/usage", headers=auth("alice-key")).json()
    assert usage["usage"]["resident_bytes"] == 4096
    assert usage["usage"]["active_leases"] == 1
    assert usage["quotas"]["max_sessions"] == 8


def test_user_delete_requires_force(env):
    create_user(env, "alice")
    create_session(env, "alice", "s-1", as_key="alice-key")
    acquire(env, "s-1", key="alice-key")

    blocked = env.client.delete("/v1/users/alice", headers=auth("admin-key"))
    assert blocked.status_code == 409

    forced = env.client.delete("/v1/users/alice?force=true", headers=auth("admin-key"))
    assert forced.status_code == 200
    assert env.client.get("/v1/sessions/s-1", headers=auth("admin-key")).status_code == 404


def test_admin_only_endpoints(env):
    create_user(env, "alice")
    assert env.client.get("/v1/admin/stats", headers=auth("alice-key")).status_code == 403
    stats = env.client.get("/v1/admin/stats", headers=auth("admin-key"))
    assert stats.status_code == 200
    assert stats.json()["counts"]["users"] >= 1
    audit = env.client.get("/v1/admin/audit", headers=auth("admin-key"))
    assert audit.status_code == 200
    assert audit.json()["events"]


def test_session_reattach_reuses_existing_record(env):
    create_user(env, "alice", max_sessions=1)
    first = create_session(env, "alice", "s-1", as_key="alice-key")
    assert first.status_code == 201, first.text

    # 配额已满，但重附着不新建会话，因此不应被 429 拦住
    again = create_session(env, "alice", "s-1", as_key="alice-key")
    assert again.status_code == 201, again.text
    assert again.json()["attached"] is True
    assert first.json()["attached"] is False
    for key in ("id", "user_id", "model_identity", "version"):
        assert again.json()[key] == first.json()[key]

    events = env.client.get("/v1/admin/audit", headers=auth("admin-key")).json()
    assert any(item["action"] == "session.attach" for item in events["events"])


def test_session_reattach_rejects_identity_conflict(env):
    create_user(env, "alice")
    create_user(env, "bob")
    create_session(env, "alice", "s-1", as_key="alice-key")

    # 同一 id 换模型
    conflict = env.client.post(
        "/v1/users/alice/sessions",
        json={"session_id": "s-1", "model_identity": "another-model"},
        headers=auth("alice-key"),
    )
    assert conflict.status_code == 409

    # 同一 id 归属另一个用户
    stolen = create_session(env, "bob", "s-1", as_key="admin-key")
    assert stolen.status_code == 409


def test_session_reattach_requires_free_lease(env):
    create_user(env, "alice")
    create_session(env, "alice", "s-1", as_key="alice-key")
    lease = acquire(env, "s-1")
    assert lease.status_code == 200, lease.text

    blocked = create_session(env, "alice", "s-1", as_key="alice-key")
    assert blocked.status_code == 409

    assert release(env, "s-1", lease.json()["token"]).status_code == 200
    attached = create_session(env, "alice", "s-1", as_key="alice-key")
    assert attached.status_code == 201, attached.text

    # 租约过期等同于没有活跃租约
    assert acquire(env, "s-1").status_code == 200
    env.clock.advance(31)
    assert create_session(env, "alice", "s-1", as_key="alice-key").status_code == 201


def test_session_reattach_after_restart_takes_over_same_node_lease(env):
    create_user(env, "alice")
    create_session(env, "alice", "s-1", as_key="alice-key", node_id="node-1")
    # 进程被 kill 后，控制面仍保留 TTL 内的孤儿租约
    orphan = env.client.post(
        "/v1/sessions/s-1/lease",
        json={"action": "acquire", "ttl": 30, "holder": "node-1"},
        headers=auth("alice-key"),
    )
    assert orphan.status_code == 200, orphan.text

    attached = create_session(env, "alice", "s-1", as_key="alice-key", node_id="node-1")
    assert attached.status_code == 201, attached.text
    assert attached.json()["attached"] is True

    # 别的节点不能借用这条孤儿租约附着
    other_node = create_session(env, "alice", "s-1", as_key="alice-key", node_id="node-2")
    assert other_node.status_code == 409
