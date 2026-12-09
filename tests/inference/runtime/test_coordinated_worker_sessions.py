"""Real backing ownership across worker session and candidate lifecycle."""

import pytest

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state.paged import PagedStatePool
from memt_stack.inference.runtime.state_coordination import CostProfile, StateCoordinator
from memt_stack.inference.runtime.tenancy import TenantQuota
from memt_stack.matrix_memory import ResourceBudget, Runtime


def test_worker_sessions_preserve_trusted_tenant_across_state_lifetimes():
    budget = ResourceBudget(device_bytes=4096, host_payload_bytes=16384,
                            pinned_bytes=0, storage_bytes=4096)
    with Runtime.open(device="cpu", budget=budget) as matrix:
        host = matrix.page_store.cache.capacity_bytes
        c = StateCoordinator(
            {"hbm": 4096, "host": host, "ssd": 4096},
            [TenantQuota("a", (("ssd", 2048),)), TenantQuota("b", (("ssd", 2048),))],
            CostProfile("worker", (1,) * 8), quantum=16, max_cost=256,
        )
        pool = PagedStatePool(
            {0: (1, 1, 2, 2)}, max_sessions_per_rank=3,
            max_inflight_commits_per_rank=1, device="cpu", external_storage=True,
        )
        identities = {"alice": "a", "alice-copy": "a", "bob": "b"}
        runtime = MemoryRuntime(
            pool, gmmr_runtime=matrix, gmmr_page_bytes=16,
            backing_coordinator=c, tenant_resolver=identities.get,
        )
        sessions = runtime.worker_sessions
        registry = sessions.states
        try:
            with pytest.raises(SessionError, match="trusted tenant"):
                sessions.create("unknown")
            sessions.create("alice")
            a = sessions.sessions["alice"]
            assert registry.inspect(a).tenant_id == "a"
            registry.materialize(a)
            slot = registry.inspect(a).external_slot
            assert runtime._matrix_bridge._slot(slot.slot_id).tenant_id == "a"
            with pytest.raises(SessionError, match="Cross-tenant"):
                sessions.create("bob", source="alice")
            sessions.create("bob")
            registry.materialize(sessions.sessions["bob"])
            sessions.create("alice-copy", source="alice")
            clone = sessions.sessions["alice-copy"]
            assert registry.inspect(clone).tenant_id == "a"
            sessions.begin("alice", "txn")
            candidate = sessions.transactions["alice"].candidate
            assert registry.inspect(candidate).tenant_id == "a"
            registry.materialize_destination(candidate)
            candidate_slot = registry.inspect(candidate).external_slot
            assert runtime._matrix_bridge._slot(candidate_slot.slot_id).tenant_id == "a"
            sessions.abort("alice", "txn")
            registry.reclaimer.poll(raise_errors=True)
            sessions.reset("alice")
            assert registry.inspect(sessions.sessions["alice"]).tenant_id == "a"
            registry.materialize(sessions.sessions["alice"])
            observed = matrix.backing_accounting()["tenants"]["ssd"]
            assert observed["a"]["used_bytes"] > 0
            assert observed["b"]["used_bytes"] > 0
            assert sum(x["used_bytes"] + x["reserved_bytes"] for x in observed.values()) == (
                c.physical.snapshot()["backing_commitments"]["ssd"]
            )
        finally:
            runtime.close()
        assert pool.free_slots == pool.capacity
        assert not any(c.physical.snapshot()["backing_commitments"].values())
