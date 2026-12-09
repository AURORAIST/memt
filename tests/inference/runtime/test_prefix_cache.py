"""Prefix reuse follows published content, never candidates or recycled slots."""

from memt_stack.inference.runtime.session.prefix_cache import cache_identity, cache_namespace
from memt_stack.inference.runtime.session.worker_sessions import WorkerSessions
from tests.inference.fixtures.state_fixtures import pool


def query_identity(worker, session):
    rid = f"memt|{session}|query|inspect"
    worker.prepare(rid)
    value = cache_identity(worker, rid)
    worker.fence(session, rid)
    return value


def test_clone_shares_cache_identity_until_either_content_is_written():
    worker = WorkerSessions(pool())
    worker.create("a")
    worker.states.mark_commit_applied(worker.sessions["a"])
    worker.create("b", source="a")
    before = query_identity(worker, "a")
    assert before == query_identity(worker, "b")
    worker.states.mark_commit_applied(worker.sessions["b"])
    assert before == query_identity(worker, "a")
    assert before != query_identity(worker, "b")
    worker.reset("a", close=True)
    worker.reset("b", close=True)


def test_disabled_memory_read_has_no_content_dependency():
    worker = WorkerSessions(pool())
    worker.create("a")
    worker.set_memory_read("a", False)
    before = query_identity(worker, "a")
    worker.states.mark_commit_applied(worker.sessions["a"])
    assert query_identity(worker, "a") == before
    worker.set_memory_read("a", True)
    assert query_identity(worker, "a") != before
    worker.reset("a", close=True)


def test_candidate_import_abort_and_publish_obey_cache_visibility():
    worker = WorkerSessions(pool())
    worker.create("a")
    before = query_identity(worker, "a")
    worker.begin("a", "aborted")
    worker.states.mark_commit_applied(worker.transactions["a"].candidate)
    assert query_identity(worker, "a") == before
    worker.abort("a", "aborted")
    assert query_identity(worker, "a") == before
    worker.begin("a", "published")
    worker.states.mark_commit_applied(worker.transactions["a"].candidate)
    worker.publish("a", "published")
    assert query_identity(worker, "a") != before
    worker.reset("a", close=True)


def test_reset_read_mask_epoch_and_worker_namespace_prevent_stale_hits():
    worker = WorkerSessions(pool())
    worker.create("a")
    identity = query_identity(worker, "a")
    original = cache_namespace("epoch-a", 0, identity)
    worker.set_memory_read("a", False)
    assert cache_namespace("epoch-a", 0, query_identity(worker, "a")) != original
    assert cache_namespace("epoch-b", 0, identity) != original
    assert cache_namespace("epoch-a", 1, identity) != original
    worker.set_memory_read("a", True)
    worker.reset("a")
    assert cache_namespace("epoch-a", 0, query_identity(worker, "a")) != original
    worker.reset("a", close=True)


def test_write_namespace_is_private_to_the_attempt_and_cannot_equal_a_query():
    identity = {"origin": [1, 2], "memory_read": True}
    assert cache_namespace("epoch", 0, None, write_nonce="a") != cache_namespace(
        "epoch", 0, None, write_nonce="b"
    )
    assert cache_namespace("epoch", 0, identity).startswith("memt-query:")
    assert cache_namespace("epoch", 0, None, write_nonce="a").startswith("memt-write:")


def test_prefix_cache_rejects_request_modifiers_before_worker_admission(monkeypatch):
    import asyncio

    import pytest

    from memt_stack.inference.runtime.server.service import SessionService

    monkeypatch.setenv("MEMT_EXPERIMENT_NATIVE_RADIX_CACHE", "1")
    service = SessionService(
        lambda: pytest.fail("admitted modifier to worker"),
        dict(
            chunk_tokens=64,
            max_prefill_tokens=72,
            memt_runtime=dict(
                max_sessions_per_rank=1,
                max_inflight_commits_per_rank=1,
                min_kv_tokens=1,
            ),
        ),
        dp_size=1,
    )
    for field in [
        "positional_embed_overrides",
        "token_type_ids",
        "lora_path",
        "lora_id",
    ]:
        payload = dict(
            rid="memt|a|query|modifier",
            input_ids=[1, 2],
            sampling_params={"max_new_tokens": 1},
            **{field: [1]},
        )
        with pytest.raises(ValueError, match="server-assigned extra_key"):
            asyncio.run(service.prepare(payload))


def test_prefix_cache_rejects_client_extra_key_only_when_enabled(monkeypatch):
    import asyncio

    import pytest

    from memt_stack.inference.protocol import SessionError
    from memt_stack.inference.runtime.server.service import SessionService

    service = SessionService(
        lambda: pytest.fail("admitted extra_key to worker"),
        dict(
            chunk_tokens=64,
            max_prefill_tokens=72,
            memt_runtime=dict(
                max_sessions_per_rank=1,
                max_inflight_commits_per_rank=1,
                min_kv_tokens=1,
            ),
        ),
        dp_size=1,
    )
    payload = dict(
        rid="memt|a|query|namespace",
        input_ids=[1, 2],
        sampling_params={"max_new_tokens": 1},
        extra_key="user-namespace",
    )
    monkeypatch.setenv("MEMT_EXPERIMENT_NATIVE_RADIX_CACHE", "1")
    with pytest.raises(ValueError, match="server-assigned extra_key"):
        asyncio.run(service.prepare(payload))
    # Without HiCache the field still reaches the native request unchanged, so
    # validation continues past the namespace check and stops at session lookup.
    monkeypatch.delenv("MEMT_EXPERIMENT_NATIVE_RADIX_CACHE")
    with pytest.raises(SessionError):
        asyncio.run(service.prepare(payload))
