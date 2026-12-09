"""Clients cannot forge native prefix namespaces or leave failed prepares live."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.server.admission import MemoryRequestMiddleware
from memt_stack.inference.runtime.server.service import Session, SessionService
from memt_stack.inference.runtime.session.prefix_cache import cache_namespace


@pytest.mark.parametrize(
    "extra_key",
    ["memt-query:forged", "memt-write:forged", ["ordinary", "memt-query:forged"]],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_non_memory_requests_cannot_enter_reserved_namespaces(
    monkeypatch, extra_key, enabled
):
    monkeypatch.setenv("MEMT_EXPERIMENT_NATIVE_RADIX_CACHE", str(int(enabled)))
    forwarded = []
    messages = []

    async def app(scope, receive, send):
        forwarded.append(True)

    async def receive():
        return dict(
            type="http.request",
            body=json.dumps(dict(input_ids=[1, 2], extra_key=extra_key)).encode(),
        )

    async def send(message):
        messages.append(message)

    middleware = MemoryRequestMiddleware(app, service=SimpleNamespace())
    asyncio.run(
        middleware(dict(type="http", path="/generate", method="POST"), receive, send)
    )
    assert bool(forwarded) != enabled
    if enabled:
        assert messages[0]["status"] == 400


def service(identity):
    calls = []

    async def call(rank, action, **payload):
        calls.append(action)
        return dict(prefix_cache_identity=identity) if action == "prepare" else {}

    svc = SessionService(
        lambda: SimpleNamespace(call=call),
        dict(
            chunk_tokens=64,
            max_prefill_tokens=72,
            memt_runtime=dict(
                max_sessions_per_rank=2,
                max_inflight_commits_per_rank=1,
                min_kv_tokens=1,
            ),
        ),
        dp_size=1,
    )
    svc.sessions["a"] = Session(0, token="lease", expires=1e30)
    return svc, calls


def test_prepared_identity_is_scoped_by_server_owned_session(monkeypatch):
    monkeypatch.setenv("MEMT_EXPERIMENT_NATIVE_RADIX_CACHE", "1")
    identity = dict(origin=[1, 7], memory_read=True)
    svc, calls = service(identity)
    *_, payload = asyncio.run(
        svc.prepare(
            dict(
                rid="memt|a|query|test",
                input_ids=[1, 2],
                sampling_params={"max_new_tokens": 1},
                memt_lease="lease",
            )
        )
    )
    expected = cache_namespace(
        svc.epoch, 0, identity, owner="session:a:" + svc.sessions["a"].incarnation
    )
    assert payload["extra_key"] == expected and calls == ["prepare"]


def test_missing_worker_identity_fences_before_releasing_busy_state(monkeypatch):
    monkeypatch.setenv("MEMT_EXPERIMENT_NATIVE_RADIX_CACHE", "1")
    svc, calls = service(None)
    with pytest.raises(SessionError, match="prefix-cache identity"):
        asyncio.run(
            svc.prepare(
                dict(
                    rid="memt|a|query|test",
                    input_ids=[1, 2],
                    sampling_params={"max_new_tokens": 1},
                    memt_lease="lease",
                )
            )
        )
    assert calls == ["prepare", "fence"]
    assert not svc.sessions["a"].busy and svc.sessions["a"].active_internal is None


@pytest.mark.parametrize("lost_at", ["prepare", "fence"])
def test_unknown_retirement_keeps_admission_until_recovery(monkeypatch, lost_at):
    from memt_stack.inference.runtime.server.fairness import FairAdmission

    monkeypatch.setenv("MEMT_EXPERIMENT_NATIVE_RADIX_CACHE", "0")
    svc, _ = service(None)
    svc.fairness = FairAdmission(capacity=2, timeout=1)
    svc._default_tenant = "tenant-a"
    state = svc.sessions["a"]
    failed = False

    async def call(rank, action, **payload):
        nonlocal failed
        if action == lost_at and not failed:
            failed = True
            raise TimeoutError("injected lost acknowledgement")
        return {"status": "idle", "receipts": {}}

    svc.channel = lambda: SimpleNamespace(call=call)

    async def scenario():
        payload = dict(rid="memt|a|query|test", input_ids=[1, 2],
                       sampling_params={"max_new_tokens": 1}, memt_lease="lease")
        if lost_at == "prepare":
            with pytest.raises(TimeoutError):
                await svc.prepare(payload)
        else:
            request, internal, prepared, _ = await svc.prepare(payload)
            with pytest.raises(TimeoutError):
                await svc.finish(request, internal, prepared, success=False)
        assert state.uncertain and not state.busy
        assert state.uncertain_admission in svc._admission_permits
        assert svc.fairness.snapshot()["active"] == 1
        # The other tenant can still use its free permit.
        peer = await svc.fairness.acquire("tenant-b")
        assert svc.fairness.snapshot()["active"] == 2
        svc.fairness.release(peer)
        await svc._recover(state, "a")
        assert not state.uncertain and state.uncertain_admission is None
        assert svc.fairness.snapshot()["active"] == 0
        assert not svc._admission_permits

    asyncio.run(scenario())
