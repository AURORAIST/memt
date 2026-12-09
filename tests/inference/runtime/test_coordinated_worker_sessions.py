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


def test_native_service_automatically_grants_query_and_update_cuda():
    import torch

    from tests.inference.fixtures.state_fixtures import batch

    if not torch.cuda.is_available():
        pytest.skip("requires real CUDA")
    budget = ResourceBudget(device_bytes=4096, host_payload_bytes=16384,
                            pinned_bytes=0, storage_bytes=4096)
    with Runtime.open(device="cuda:0", budget=budget) as matrix:
        host = matrix.page_store.cache.capacity_bytes
        c = StateCoordinator(
            {"hbm": 4096, "host": host, "ssd": 4096},
            [TenantQuota("a", (("hbm", 2048), ("ssd", 2048))),
             TenantQuota("b", (("hbm", 2048), ("ssd", 2048)))],
            CostProfile("worker-native", (1,) * 8), quantum=128, max_cost=1024,
        )
        pool = PagedStatePool(
            {0: (1, 1, 2, 2), 1: (1, 1, 2, 2)}, max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1, device="cuda:0", external_storage=True,
        )
        runtime = MemoryRuntime(
            pool, gmmr_runtime=matrix, gmmr_page_bytes=16, gmmr_native=True,
            backing_coordinator=c, tenant_resolver={"alice": "a", "bob": "b"}.get,
        )
        sessions = runtime.worker_sessions

        class Adapter:
            def __init__(self, layer):
                self.layer = layer
                self._tiled_enabled = False

            def execute_gmmr_native(self, bindings, request, **kwargs):
                from memt_stack.inference.models.common.matrix_memory_forward import _query_head

                mid = f"layer.{self.layer}.head.0"
                stream = torch.cuda.current_stream()
                residual = torch.empty_like(request.hidden)

                def consume(state):
                    assert c.snapshot()["state"] == "started"
                    assert c.physical.snapshot()["pools"]["hbm"]["active"] == matrix.device_pool.stats().allocated_bytes
                    residual.fill_(0)
                    residual.add_(state.mean())

                if request.commit:
                    def launch(operands, source, output):
                        torch.add(source, 1, out=output)

                    writer = bindings.writers[0]
                    writer.write_native_heads(
                        (mid,), lambda index: index, lambda index, state: consume(state),
                        stream=stream, launch_fn=launch,
                    )
                else:
                    _query_head(bindings.readers[0], mid, consume, stream)
                return residual, None

        # Use real service entry points and actual CUDA views, substituting
        # only the model's recurrence and projection for deterministic math.
        from unittest.mock import patch

        hidden = torch.zeros((1, 1), device="cuda:0", dtype=torch.bfloat16)
        out = torch.empty_like(hidden)

        def forward(rid, txn=None):
            sessions.prepare(rid, txn)
            runtime.begin(batch([rid]))
            try:
                with patch.object(runtime, "matrix_adapter", side_effect=lambda layer, block: Adapter(layer)):
                    for layer in (0, 1):
                        runtime.run_layer(layer, hidden, out, object())
                        assert c.snapshot()["state"] == "idle"
                        assert matrix.device_pool.stats().allocated_bytes == 0
                runtime.finish(True)
            except BaseException:
                if runtime.plan is not None:
                    runtime.finish(False)
                raise
            sessions.fence(rid.split("|")[1])

        try:
            for session in ("alice", "bob"):
                sessions.create(session)
                forward(f"memt|{session}|query|before")
                torch.testing.assert_close(out, torch.zeros_like(out))
                sessions.begin(session, "t")
                forward(f"memt|{session}|commit:1|write", "t")
                sessions.publish(session, "t")
                forward(f"memt|{session}|query|after")
                torch.testing.assert_close(out, torch.ones_like(out))
        finally:
            runtime.close()
        assert not any(c.physical.snapshot()["backing_commitments"].values())
