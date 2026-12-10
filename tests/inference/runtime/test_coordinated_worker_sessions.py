"""Real backing ownership across worker session and candidate lifecycle."""

import pytest

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state.paged import PagedStatePool
from memt_stack.inference.runtime.state_coordination import CostProfile, StateCoordinator
from memt_stack.inference.runtime.tenancy import TenantQuota
from memt_stack.matrix_memory import ResourceBudget, Runtime


def test_worker_sessions_preserve_trusted_tenant_across_state_lifetimes():
    budget = ResourceBudget(
        device_bytes=4096, host_payload_bytes=16384, pinned_bytes=0, storage_bytes=4096
    )
    with Runtime.open(device="cpu", budget=budget) as matrix:
        host = matrix.page_store.cache.capacity_bytes
        c = StateCoordinator(
            {"hbm": 4096, "host": host, "ssd": 4096},
            [TenantQuota("a", (("ssd", 2048),)), TenantQuota("b", (("ssd", 2048),))],
            CostProfile("worker", (1,) * 8),
            quantum=16,
            max_cost=256,
        )
        pool = PagedStatePool(
            {0: (1, 1, 2, 2)},
            max_sessions_per_rank=3,
            max_inflight_commits_per_rank=1,
            device="cpu",
            external_storage=True,
        )
        identities = {"alice": "a", "alice-copy": "a", "bob": "b"}
        runtime = MemoryRuntime(
            pool,
            gmmr_runtime=matrix,
            gmmr_page_bytes=16,
            backing_coordinator=c,
            tenant_resolver=identities.get,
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
            assert (
                sum(x["used_bytes"] + x["reserved_bytes"] for x in observed.values())
                == (c.physical.snapshot()["backing_commitments"]["ssd"])
            )
        finally:
            runtime.close()
        assert pool.free_slots == pool.capacity
        assert not any(c.physical.snapshot()["backing_commitments"].values())


@pytest.mark.parametrize("batched,resident", [(False, False), (True, False), (False, True)])
def test_native_service_automatically_grants_query_and_update_cuda(batched, resident):
    import torch

    from tests.inference.fixtures.state_fixtures import batch

    if not torch.cuda.is_available():
        pytest.skip("requires real CUDA")
    budget = ResourceBudget(
        device_bytes=4096, host_payload_bytes=16384, pinned_bytes=0, storage_bytes=4096
    )
    with Runtime.open(device="cuda:0", budget=budget) as matrix:
        host = matrix.page_store.cache.capacity_bytes
        c = StateCoordinator(
            {"hbm": 4096, "host": host, "ssd": 4096},
            [
                TenantQuota("a", (("hbm", 2048), ("ssd", 96))),
                TenantQuota("b", (("hbm", 2048), ("ssd", 2048))),
            ],
            CostProfile("worker-native", (1,) * 8),
            quantum=128,
            max_cost=1024,
        )
        pool = PagedStatePool(
            {0: (1, 1, 2, 2), 1: (1, 1, 2, 2)},
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=2 if batched else 1,
            device="cuda:0",
            external_storage=True,
        )
        runtime = MemoryRuntime(
            pool,
            gmmr_runtime=matrix,
            gmmr_page_bytes=16,
            gmmr_native=True,
            backing_coordinator=c,
            tenant_resolver={"alice": "a", "bob": "b"}.get,
            coordinated_batch=batched,
            coordinated_resident_query=resident,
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
                    assert (
                        c.physical.snapshot()["pools"]["hbm"]["active"]
                        == matrix.device_pool.stats().allocated_bytes
                    )
                    residual.fill_(0)
                    residual.add_(state.mean())

                if request.commit:

                    def launch(operands, source, output):
                        torch.add(source, float(request.hidden[0, 0].item()) + 1, out=output)

                    writer = bindings.writers[0]
                    writer.write_native_heads(
                        (mid,),
                        lambda index: index,
                        lambda index, state: consume(state),
                        stream=stream,
                        launch_fn=launch,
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
            runtime.prepare_coordinated_request(rid)
            runtime.begin(batch([rid]))
            try:
                with patch.object(
                    runtime, "matrix_adapter", side_effect=lambda layer, block: Adapter(layer)
                ):
                    for layer in (0, 1):
                        runtime.run_layer(layer, hidden, out, object())
                        assert c.snapshot()["state"] == "idle"
                        if resident:
                            matrix.device_residency._residency_authority.assert_tracked()
                            if "|query|" in rid:
                                assert matrix.device_pool.stats().allocated_bytes > 0
                        else:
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
                if resident:
                    tenant = "a" if session == "alice" else "b"
                    h2d_before_update = c.snapshot()["raw"][tenant][1]
                    upload_before_update = matrix.device_residency.stats().upload_bytes
                forward(f"memt|{session}|commit:1|write", "t")
                if resident:
                    # Both input Heads are already resident from the query.
                    assert c.snapshot()["raw"][tenant][1] == h2d_before_update
                    assert matrix.device_residency.stats().upload_bytes == upload_before_update
                sessions.publish(session, "t")
                forward(f"memt|{session}|query|after")
                torch.testing.assert_close(out, torch.ones_like(out))
                if resident:
                    tenant = "a" if session == "alice" else "b"
                    upload = matrix.device_residency.stats().upload_bytes
                    h2d = c.snapshot()["raw"][tenant][1]
                    assert upload > 0 and h2d > 0
                    forward(f"memt|{session}|query|warm")
                    torch.testing.assert_close(out, torch.ones_like(out))
                    assert matrix.device_residency.stats().upload_bytes == upload
                    assert c.snapshot()["raw"][tenant][1] == h2d
            if batched:

                def multi(rids, txns, values, *, fail=False):
                    for rid, txn in zip(rids, txns, strict=True):
                        sessions.prepare(rid, txn)
                        runtime.prepare_coordinated_request(rid)
                    runtime.begin(batch(rids, [1] * len(rids)))
                    values = torch.tensor(values, device="cuda:0", dtype=torch.bfloat16).view(-1, 1)
                    result = torch.empty_like(values)
                    try:
                        with patch.object(
                            runtime,
                            "matrix_adapter",
                            side_effect=lambda layer, block: Adapter(layer),
                        ):
                            runtime.run_layer(0, values, result, object())
                            if not fail:
                                runtime.run_layer(1, values, result, object())
                        runtime.finish(not fail)
                    finally:
                        if runtime.plan is not None:
                            runtime.finish(False)
                    for rid in rids:
                        sessions.fence(rid.split("|")[1], rid)
                    assert c.snapshot()["state"] == "idle"
                    assert matrix.device_pool.stats().allocated_bytes == 0
                    return result

                # A owns 32 bytes of published state. Another real 32-byte
                # object leaves insufficient room for its destination AND
                # staged output, while Bob can still run independently.
                extra = matrix.create_matrix(runtime._matrix_bridge.descriptor, tenant_id="a")
                sessions.begin("alice", "pressure")
                blocked = "memt|alice|commit:1|pressure"
                sessions.prepare(blocked, "pressure")
                with pytest.raises(CapacityError, match="state capacity exhausted"):
                    runtime.prepare_coordinated_request(blocked)
                assert blocked not in sessions.requests
                assert not runtime._prepared_matrix_steps
                assert matrix.device_pool.stats().allocated_bytes == 0
                forward("memt|bob|query|while-blocked")
                torch.testing.assert_close(out, torch.ones_like(out))
                sessions.abort("alice", "pressure")
                matrix.delete_matrix(extra)
                matrix.collect_garbage()

                # Cancellation of an admitted but not yet launched write
                # must release the exact reserved bytes without a GPU grant.
                sessions.begin("alice", "queued-cancel")
                queued = "memt|alice|commit:1|queued-cancel"
                sessions.prepare(queued, "queued-cancel")
                runtime.prepare_coordinated_request(queued)
                assert queued in runtime._prepared_matrix_steps
                assert matrix.disk_store.reserved_payload_bytes == 32
                sessions.fence("alice", queued)
                assert matrix.disk_store.reserved_payload_bytes == 0
                assert not runtime._prepared_matrix_steps
                sessions.abort("alice", "queued-cancel")

                # Both writes stage separately, use the shared pool sequentially,
                # and must remain invisible until each session publishes.
                sessions.begin("alice", "batch")
                sessions.begin("bob", "batch")
                multi(
                    ["memt|alice|commit:1|batch", "memt|bob|commit:1|batch"],
                    ["batch", "batch"],
                    [1, 3],
                )
                sessions.publish("alice", "batch")
                sessions.publish("bob", "batch")
                result = multi(
                    ["memt|bob|query|joint", "memt|alice|query|joint"], [None, None], [0, 0]
                )
                torch.testing.assert_close(
                    result, torch.tensor([[5], [3]], device="cuda:0", dtype=torch.bfloat16)
                )
                # A commit can coexist with a different tenant's read.
                sessions.begin("alice", "mixed")
                result = multi(
                    ["memt|bob|query|mixed", "memt|alice|commit:1|mixed"], [None, "mixed"], [0, 0]
                )
                torch.testing.assert_close(
                    result[0], torch.tensor([5], device="cuda:0", dtype=torch.bfloat16)
                )
                sessions.publish("alice", "mixed")
                # Fail the whole forward after one completed layer; no private
                # writer may become visible and both reservations must unwind.
                sessions.begin("alice", "fail")
                sessions.begin("bob", "fail")
                multi(
                    ["memt|alice|commit:1|fail", "memt|bob|commit:1|fail"],
                    ["fail", "fail"],
                    [9, 9],
                    fail=True,
                )
                sessions.abort("alice", "fail")
                sessions.abort("bob", "fail")
                result = multi(
                    ["memt|alice|query|afterfail", "memt|bob|query|afterfail"], [None, None], [0, 0]
                )
                torch.testing.assert_close(
                    result, torch.tensor([[4], [5]], device="cuda:0", dtype=torch.bfloat16)
                )

                # Fail after the first private candidate's acknowledgement:
                # neither receipt can be replayed or published afterwards.
                sessions.begin("alice", "ack-fail")
                sessions.begin("bob", "ack-fail")
                rids = ["memt|alice|commit:1|ack-fail", "memt|bob|commit:1|ack-fail"]
                original_advance = sessions.advance
                acknowledged = []

                def fail_second(rid, count, *, operation=None):
                    if acknowledged:
                        raise RuntimeError("injected second acknowledgement failure")
                    original_advance(rid, count, operation=operation)
                    acknowledged.append(rid)

                with patch.object(sessions, "advance", side_effect=fail_second):
                    with pytest.raises(RuntimeError, match="second acknowledgement"):
                        multi(rids, ["ack-fail", "ack-fail"], [10, 10])
                assert len(acknowledged) == 1
                assert runtime.plan is None
                for name, rid in zip(("alice", "bob"), rids, strict=True):
                    sessions.fence(name, rid)
                    with pytest.raises(SessionError, match="incomplete/aborted"):
                        sessions.publish(name, "ack-fail")
                    sessions.abort(name, "ack-fail")
                result = multi(
                    ["memt|alice|query|afterackfail", "memt|bob|query|afterackfail"],
                    [None, None],
                    [0, 0],
                )
                torch.testing.assert_close(
                    result, torch.tensor([[4], [5]], device="cuda:0", dtype=torch.bfloat16)
                )
        finally:
            runtime.close()
        assert not any(c.physical.snapshot()["backing_commitments"].values())


def test_u4_host_ready_observes_exact_pinned_versions_without_touching_lru():
    from types import SimpleNamespace

    from memt_stack.inference.runtime.matrix.host_ready import choose_host_ready, missing_host_bytes
    from memt_stack.inference.runtime.matrix.plans import AccessPlan

    budget = ResourceBudget(
        device_bytes=4096, host_payload_bytes=16384, pinned_bytes=0, storage_bytes=4096
    )
    with Runtime.open(device="cpu", budget=budget) as matrix:
        c = StateCoordinator(
            {"hbm": 4096, "host": matrix.page_store.cache.capacity_bytes, "ssd": 4096},
            [
                TenantQuota(
                    name, (("ssd", 2048), ("host", matrix.page_store.cache.capacity_bytes // 2))
                )
                for name in ("a", "b")
            ],
            CostProfile("worker", (1,) * 8),
            quantum=16,
            max_cost=256,
        )
        pool = PagedStatePool(
            {0: (1, 1, 2, 2)},
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1,
            device="cpu",
            external_storage=True,
        )
        runtime = MemoryRuntime(
            pool,
            gmmr_runtime=matrix,
            gmmr_page_bytes=16,
            backing_coordinator=c,
            tenant_resolver={"alice": "a", "bob": "b"}.get,
        )
        sessions = runtime.worker_sessions
        backend = runtime._matrix_bridge
        cache = matrix.page_store.cache
        children, bindings, samples = {}, {}, []
        try:
            for name, tenant in (("alice", "a"), ("bob", "b")):
                sessions.create(name)
                handle = sessions.sessions[name]
                sessions.states.materialize(handle)
                slot = sessions.states.inspect(handle).external_slot.slot_id
                step = backend.step(AccessPlan(tuple(d.region for d in backend.contract.matrices)))
                children[name] = step
                step.add_reader(slot, tenant_id=tenant)
                bindings[name] = SimpleNamespace(slot_id=slot)
                samples.append(SimpleNamespace(request=SimpleNamespace(rid=name)))
                reader = step._readers[slot]
                obj = backend._slot(slot).handle
                with obj.lease_page((0,), snapshot=reader.snapshot) as lease:
                    lease.read()
                assert missing_host_bytes(reader, 0) == 0
            # Remove exactly Alice's pinned version's optional Host replica.
            a = children["alice"]._readers[bindings["alice"].slot_id]
            obj = backend._slot(a.object_id).handle
            with matrix._metadata_lock:
                version_id = obj._resolve_page_version((0,), a.snapshot).page_version_id
            cache.discard_page_version(version_id, force=True)
            stats = (cache.hit_count, cache.miss_count, tuple(cache._resident))
            batch = SimpleNamespace(child=children.__getitem__)
            assert choose_host_ready(samples, 0, batch, bindings) == (1, 0)
            assert missing_host_bytes(a, 0) == 16
            assert (cache.hit_count, cache.miss_count, tuple(cache._resident)) == stats
            # Read repopulates the exact version: deterministic rotation wins ties.
            with obj.lease_page((0,), snapshot=a.snapshot) as lease:
                lease.read()
            assert choose_host_ready(samples, 0, batch, bindings) == (0, 0)
        finally:
            for child in children.values():
                child.close()
            runtime.close()
