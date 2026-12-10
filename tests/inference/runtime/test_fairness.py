"""Admission queue guarantees under continuous and long-running tenants."""

import asyncio

import pytest

from memt_stack.inference.runtime.server.fairness import FairAdmission


def test_per_tenant_fifo_and_round_robin_prevent_large_tenant_starvation():
    async def scenario():
        queue = FairAdmission(timeout=1)
        first = await queue.acquire("big")
        jobs = [
            (t, i, asyncio.create_task(queue.acquire(t)))
            for t, i in [("big", 1), ("big", 2), ("small", 1), ("small", 2), ("big", 3)]
        ]
        await asyncio.sleep(0)
        order = []
        for _ in range(len(jobs)):
            queue.release(first)
            done, _ = await asyncio.wait([j[2] for j in jobs], return_when=asyncio.FIRST_COMPLETED)
            selected = next(j for j in jobs if j[2] in done)
            jobs.remove(selected)
            order.append(selected[:2])
            first = selected[2].result()
        queue.release(first)
        assert order == [("small", 1), ("big", 1), ("small", 2), ("big", 2), ("big", 3)]
        assert queue.snapshot()["queued"] == queue.snapshot()["active"] == 0

    asyncio.run(scenario())


def test_timeout_and_cancel_return_every_permit():
    async def scenario():
        queue = FairAdmission(timeout=0.02)
        first = await queue.acquire("a")
        with pytest.raises(TimeoutError):
            await queue.acquire("b")
        cancelled = asyncio.create_task(queue.acquire("c"))
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        queue.release(first)
        assert not queue.queues and not queue.active
        assert queue.timeouts["b"] == 1

    asyncio.run(scenario())


def test_aging_promotes_oldest_head_at_next_safe_boundary():
    async def scenario():
        time = [0.0]
        queue = FairAdmission(timeout=1, aging=1, clock=lambda: time[0])
        first = await queue.acquire("a")
        old = asyncio.create_task(queue.acquire("a"))
        await asyncio.sleep(0)
        time[0] = 2
        young = asyncio.create_task(queue.acquire("b"))
        await asyncio.sleep(0)
        queue.release(first)
        permit = await old
        assert not young.done()
        queue.release(permit)
        queue.release(await young)

    asyncio.run(scenario())


def test_large_tenant_cannot_consume_other_tenants_queue_slots():
    from memt_stack.inference.protocol import CapacityError

    async def scenario():
        queue = FairAdmission(timeout=1, max_per_tenant=2)
        active = await queue.acquire("big")
        big = [asyncio.create_task(queue.acquire("big")) for _ in range(2)]
        await asyncio.sleep(0)
        with pytest.raises(CapacityError):
            await queue.acquire("big")
        small = asyncio.create_task(queue.acquire("small"))
        await asyncio.sleep(0)
        queue.release(active)
        queue.release(await small)
        for job in big:
            queue.release(await job)
        assert not queue.queues and not queue.active

    asyncio.run(scenario())


def test_coordinated_ready_scheduler_is_fifo_per_tenant_and_round_robin():
    from types import SimpleNamespace

    from memt_stack.inference.runtime.server.fairness import TenantReadyScheduler

    ready = TenantReadyScheduler()
    requests = [
        SimpleNamespace(rid="memt|a1|query|n1"),
        SimpleNamespace(rid="memt|a2|query|n2"),
        SimpleNamespace(rid="memt|b1|query|n3"),
        SimpleNamespace(rid="memt|c1|query|n4"),
    ]
    owners = {
        "memt|a1|query|n1": "a",
        "memt|a2|query|n2": "a",
        "memt|b1|query|n3": "b",
        "memt|c1|query|n4": "c",
    }
    order = []
    pending = list(requests)
    for _ in range(4):
        selected = ready.select(pending, lambda req: owners[req.rid])
        assert selected is not None
        tenant, request = selected
        order.append(request.rid)
        pending.remove(request)
        ready.mark_scheduled(tenant)
    assert order == [
        "memt|a1|query|n1",
        "memt|b1|query|n3",
        "memt|c1|query|n4",
        "memt|a2|query|n2",
    ]
    assert ready.snapshot()["scheduled"] == {"a": 2, "b": 1, "c": 1}


def test_coordinated_ready_scheduler_advances_only_after_actual_schedule():
    from types import SimpleNamespace

    from memt_stack.inference.runtime.server.fairness import (
        install_tenant_ready_scheduler,
    )

    class Request:
        def __init__(self, rid):
            self.rid = rid

        def finished(self):
            return False

    class Metrics:
        def __init__(self):
            self.events = []

        def increment(self, name, value=1, **labels):
            self.events.append((name, value, labels))

    class States:
        def inspect(self, handle):
            return SimpleNamespace(tenant_id=handle)

    class Sessions:
        def __init__(self, requests):
            self.requests = requests
            self.states = States()

    class FakeScheduler:
        def get_new_batch_prefill(self, running_batch):
            if not self.waiting_queue:
                return SimpleNamespace(batch_to_run=None, running_batch=running_batch)
            selected = self.waiting_queue.pop(0)
            return SimpleNamespace(
                batch_to_run=SimpleNamespace(reqs=[selected]),
                running_batch=running_batch,
            )

    a1, a2, b1 = (
        Request("memt|a1|query|n1"),
        Request("memt|a2|query|n2"),
        Request("memt|b1|query|n3"),
    )
    prepared = {
        req.rid: SimpleNamespace(complete=False, state_handle=tenant)
        for req, tenant in ((a1, "a"), (a2, "a"), (b1, "b"))
    }
    runtime = SimpleNamespace(
        coordinated_native=True,
        worker_sessions=Sessions(prepared),
        metrics=Metrics(),
    )
    model = SimpleNamespace(memt_runtime=runtime)
    runner = SimpleNamespace(model=model)
    worker = SimpleNamespace(model_runner=runner)
    scheduler = FakeScheduler()
    scheduler.tp_worker = worker
    scheduler.waiting_queue = [a1, a2, b1]
    install_tenant_ready_scheduler(FakeScheduler)
    empty = SimpleNamespace(reqs=[])

    order = []
    for _ in range(3):
        result = scheduler.get_new_batch_prefill(empty)
        order.append(result.batch_to_run.reqs[0].rid)
    assert order == [a1.rid, b1.rid, a2.rid]
    assert scheduler.waiting_queue == []
    assert [event[2]["tenant"] for event in runtime.metrics.events] == ["a", "b", "a"]


def test_coordinated_ready_scheduler_defers_memory_requests_while_one_is_running():
    from types import SimpleNamespace

    from memt_stack.inference.runtime.server.fairness import install_tenant_ready_scheduler

    class Request:
        def __init__(self, rid):
            self.rid = rid

        def finished(self):
            return False

    class FakeScheduler:
        def get_new_batch_prefill(self, running_batch):
            if not self.waiting_queue:
                return SimpleNamespace(batch_to_run=None, running_batch=running_batch)
            selected = self.waiting_queue.pop(0)
            return SimpleNamespace(
                batch_to_run=SimpleNamespace(reqs=[selected]), running_batch=running_batch
            )

    class States:
        def inspect(self, handle):
            return SimpleNamespace(tenant_id=handle)

    waiting = Request("memt|waiting|query|n1")
    normal = Request("ordinary-request")
    running = Request("memt|running|query|n2")
    runtime = SimpleNamespace(
        coordinated_native=True,
        worker_sessions=SimpleNamespace(
            requests={waiting.rid: SimpleNamespace(complete=False, state_handle="tenant")},
            states=States(),
        ),
        metrics=SimpleNamespace(increment=lambda *args, **kwargs: None),
    )
    scheduler = FakeScheduler()
    scheduler.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
    )
    scheduler.waiting_queue = [waiting, normal]
    install_tenant_ready_scheduler(FakeScheduler)
    result = scheduler.get_new_batch_prefill(SimpleNamespace(reqs=[running]))
    assert result.batch_to_run.reqs == [normal]
    assert scheduler.waiting_queue == [waiting]


def test_fair_admission_can_buffer_multiple_ready_sessions():
    async def scenario():
        queue = FairAdmission(capacity=2, timeout=1)
        first = await queue.acquire("tenant-a")
        second = await queue.acquire("tenant-b")
        assert queue.snapshot()["active"] == 2
        queue.release(first)
        queue.release(second)
        assert queue.snapshot()["active"] == 0

    asyncio.run(scenario())


def test_tenant_ready_scheduler_skips_blocked_head_without_charging_service():
    from types import SimpleNamespace

    from memt_stack.inference.runtime.server.fairness import TenantReadyScheduler

    ready = TenantReadyScheduler()
    a = SimpleNamespace(rid="memt|a|query|n1")
    b = SimpleNamespace(rid="memt|b|query|n2")
    owner = {a.rid: "a", b.rid: "b"}
    selected = ready.select([a, b], lambda req: owner[req.rid])
    assert selected == ("a", a)
    ready.mark_deferred("a")
    assert ready.select([a, b], lambda req: owner[req.rid]) == ("b", b)
    assert ready.snapshot()["scheduled"] == {}


def test_deferred_head_keeps_original_fifo_position():
    from types import SimpleNamespace

    from memt_stack.inference.runtime.server.fairness import install_tenant_ready_scheduler

    class Scheduler:
        def get_new_batch_prefill(self, running_batch):
            if not self.waiting_queue or self.waiting_queue[0].rid.endswith("|blocked"):
                return SimpleNamespace(batch_to_run=None, running_batch=running_batch)
            req = self.waiting_queue.pop(0)
            return SimpleNamespace(
                batch_to_run=SimpleNamespace(reqs=[req]), running_batch=running_batch
            )

    a1 = SimpleNamespace(rid="memt|a1|query|blocked")
    a2 = SimpleNamespace(rid="memt|a2|query|next")
    b = SimpleNamespace(rid="memt|b|query|ok")
    requests = {
        req.rid: SimpleNamespace(complete=False, state_handle=tenant)
        for req, tenant in ((a1, "a"), (a2, "a"), (b, "b"))
    }
    runtime = SimpleNamespace(
        coordinated_native=True,
        worker_sessions=SimpleNamespace(
            requests=requests,
            states=SimpleNamespace(inspect=lambda tenant: SimpleNamespace(tenant_id=tenant)),
        ),
        metrics=SimpleNamespace(increment=lambda *args, **kwargs: None),
    )
    scheduler = Scheduler()
    scheduler.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
    )
    scheduler.waiting_queue = [a1, a2, b]
    install_tenant_ready_scheduler(Scheduler)
    empty = SimpleNamespace(reqs=[])
    assert scheduler.get_new_batch_prefill(empty).batch_to_run is None
    assert scheduler.waiting_queue == [a1, a2, b]
    assert scheduler.get_new_batch_prefill(empty).batch_to_run.reqs == [b]
    assert scheduler.waiting_queue == [a1, a2]
    state = runtime._tenant_ready_scheduler.snapshot()
    assert state["scheduled"] == {"b": 1}
    assert state["peak_waiting_tenants"] == 2
    assert state["peak_waiting_requests"] == 3


def test_ready_batch_offers_distinct_tenant_heads_without_charging():
    from types import SimpleNamespace

    from memt_stack.inference.runtime.server.fairness import TenantReadyScheduler

    ready = TenantReadyScheduler()
    a1, a2, b = [SimpleNamespace(rid=f"memt|{name}|query|ready") for name in ("a1", "a2", "b")]
    owners = {a1.rid: "a", a2.rid: "a", b.rid: "b"}
    assert ready.select_batch([a1, a2, b], lambda req: owners[req.rid], 2) == [("a", a1), ("b", b)]
    assert ready.snapshot()["scheduled"] == {}
    assert ready.last_tenant is None
    ready.mark_scheduled("a")
    assert ready.select_batch([a2, b], lambda req: owners[req.rid], 1) == [("b", b)]


def test_cancelled_and_timed_out_waiters_do_not_leak_permits():
    async def scenario():
        queue = FairAdmission(capacity=1, timeout=0.02)
        active = await queue.acquire("a")
        cancelled = asyncio.create_task(queue.acquire("a"))
        await asyncio.sleep(0)
        cancelled.cancel()
        try:
            await cancelled
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("expected cancellation")
        try:
            await queue.acquire("b")
        except TimeoutError:
            pass
        else:
            raise AssertionError("expected admission timeout")
        assert queue.snapshot()["queued"] == 0
        assert queue.snapshot()["active"] == 1
        assert queue.snapshot()["timeouts"] == {"b": 1}
        queue.release(active)
        for _ in range(20):
            for tenant in ("b", "a"):
                permit = await queue.acquire(tenant)
                queue.release(permit)
        assert queue.snapshot()["active"] == queue.snapshot()["queued"] == 0

    asyncio.run(scenario())


def test_ready_competition_includes_running_tenant_but_not_idle_peers():
    from types import SimpleNamespace

    from memt_stack.inference.runtime.server.fairness import TenantReadyScheduler

    ready = TenantReadyScheduler()
    a = SimpleNamespace(rid="memt|a|query|active")
    b = SimpleNamespace(rid="memt|b|query|waiting")
    owners = {a.rid: "a", b.rid: "b"}
    ready.observe([], lambda req: owners[req.rid], running=[a, b])
    assert ready.snapshot()["peak_competing_tenants"] == 0
    ready.observe([b], lambda req: owners[req.rid], running=[a])
    assert ready.snapshot()["peak_waiting_tenants"] == 1
    assert ready.snapshot()["peak_competing_tenants"] == 2
