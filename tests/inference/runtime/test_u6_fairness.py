"""U6 多租户公平与资源回收的压力/验收场景（纯 CPU，可进 unit CI）。

覆盖 2/4/8 租户的配额内竞争、借用与归还、乱序释放、协调器服务信用与
失败隔离；最小伤害回收由 ``test_residency_authority.py`` 的 CPU 参数化
用例提供（``reclaim_one(own_only=True)`` 只回收本租户候选并保留对端热页）。
"""

import asyncio

import pytest

from memt_stack.inference.runtime.server.fairness import (
    FairAdmission,
    TenantReadyScheduler,
    fairness_report,
    tenant_counter,
)
from memt_stack.inference.runtime.state_coordination import (
    AllocationKey,
    CostProfile,
    Operation,
    Owner,
    PreparedReceipt,
    RetirementReceipt,
    StateCoordinator,
)
from memt_stack.inference.runtime.tenancy import TenantPool, TenantQuota, TenantQuotaError

TENANT_COUNTS = (2, 4, 8)


def _tenants(count):
    return [f"t{index}" for index in range(count)]


@pytest.mark.parametrize("count", TENANT_COUNTS)
def test_ready_scheduler_is_fair_and_counts_deferred_turns(count):
    from types import SimpleNamespace

    ready = TenantReadyScheduler()
    tenants = _tenants(count)
    per_tenant = 3
    owner = {}
    pending = []
    for tenant in tenants:
        for index in range(per_tenant):
            rid = f"memt|{tenant}|query|{index}"
            owner[rid] = tenant
            pending.append(SimpleNamespace(rid=rid))

    deferred_once = set()
    while pending:
        selected = ready.select(pending, lambda req: owner[req.rid])
        assert selected is not None
        tenant, request = selected
        if tenant not in deferred_once:
            # 阻塞头只让出一轮，不扣服务量子，且保持本租户 FIFO 位置。
            deferred_once.add(tenant)
            ready.mark_deferred(tenant)
            assert request in pending
            continue
        ready.mark_scheduled(tenant)
        pending.remove(request)

    state = ready.snapshot()
    assert state["scheduled"] == {tenant: per_tenant for tenant in tenants}
    assert state["deferred"] == {tenant: 1 for tenant in tenants}
    assert state["deferred_total"] == count
    assert state["normalized_service_gap"] == 0.0


@pytest.mark.parametrize("count", TENANT_COUNTS)
def test_admission_service_gap_stays_bounded_under_competition(count):
    tenants = _tenants(count)

    async def scenario():
        queue = FairAdmission(timeout=5)
        first = await queue.acquire(tenants[0])
        pending = {
            asyncio.create_task(queue.acquire(tenant))
            for tenant in tenants
            for _ in range(4)
        }
        await asyncio.sleep(0)
        permit = first
        while pending:
            queue.release(permit)
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            assert len(done) == 1
            task = done.pop()
            pending.remove(task)
            permit = task.result()
        queue.release(permit)
        return queue.snapshot()

    state = asyncio.run(scenario())
    total = sum(state["served"].values())
    assert total == count * 4 + 1
    assert state["active"] == state["queued"] == 0
    # 首租户多服务一次；归一化差距不得超过 1/total（即最多一个量子）。
    assert state["fairness"]["normalized_service_gap"] <= 1 / total
    assert state["fairness"]["blocked_time_seconds"] > 0
    assert state["fairness"]["blocked_coverage"] > 0


def test_admission_failure_of_one_tenant_does_not_block_another():
    async def scenario():
        queue = FairAdmission(capacity=1, timeout=0.02)
        active = await queue.acquire("a")
        with pytest.raises(TimeoutError):
            await queue.acquire("b")
        pending = asyncio.create_task(queue.acquire("c"))
        await asyncio.sleep(0)
        queue.release(active)
        permit = await pending
        state = queue.snapshot()
        queue.release(permit)
        return state, queue.snapshot()

    state, drained = asyncio.run(scenario())
    assert state["served"] == {"a": 1, "c": 1}
    assert state["timeouts"] == {"b": 1}
    assert drained["active"] == drained["queued"] == 0


def test_fairness_report_differences_tenant_counters():
    before = {
        'memt_fair_served_total{tenant="a"}': 5.0,
        'memt_fair_served_total{tenant="b"}': 4.0,
        "memt_fair_served_total": 9.0,
        "memt_fair_blocked_time_seconds": 1.0,
    }
    after = {
        'memt_fair_served_total{tenant="a"}': 155.0,
        'memt_fair_served_total{tenant="b"}': 154.0,
        "memt_fair_served_total": 309.0,
        "memt_fair_blocked_time_seconds": 3.5,
        "memt_fair_normalized_service_gap": 1 / 309,
        "memt_fair_blocked_coverage": 0.5,
        "memt_fair_peak_active": 2.0,
        "memt_fair_peak_competing_tenants": 2.0,
        "memt_fair_queued": 0.0,
        "memt_fair_active": 0.0,
    }

    report = fairness_report(before, after)

    assert tenant_counter(after, "memt_fair_served_total") == {
        "a": 155.0,
        "b": 154.0,
    }
    assert report["served_by_tenant"] == {"a": 150.0, "b": 150.0}
    assert report["total_served"] == 300.0
    assert report["blocked_time_seconds_observed"] == 2.5
    assert report["normalized_service_gap_observed"] == 0.0
    assert report["drained"] is True
    assert report["passed"] is True


def test_fairness_report_normalizes_sessions_per_tenant():
    before = {
        'memt_fair_served_total{tenant="a"}': 0.0,
        'memt_fair_served_total{tenant="b"}': 0.0,
        "memt_fair_active": 0.0,
        "memt_fair_queued": 0.0,
    }
    after = {
        'memt_fair_served_total{tenant="a"}': 400.0,
        'memt_fair_served_total{tenant="b"}': 200.0,
        "memt_fair_active": 0.0,
        "memt_fair_queued": 0.0,
    }

    report = fairness_report(
        before, after, sessions_by_tenant={"a": 2, "b": 1}
    )

    # 原始计数相差一倍，但每会话服务量相等。
    assert report["normalized_service_gap_observed"] == pytest.approx(1 / 3)
    assert report["normalized_service_gap_per_session"] == 0.0
    assert report["passed"] is True


def test_fairness_report_rejects_missing_tenant_service():
    before = {
        'memt_fair_served_total{tenant="a"}': 0.0,
        'memt_fair_served_total{tenant="b"}': 0.0,
        "memt_fair_active": 0.0,
        "memt_fair_queued": 0.0,
    }
    after = {
        'memt_fair_served_total{tenant="a"}': 100.0,
        'memt_fair_served_total{tenant="b"}': 0.0,
        "memt_fair_active": 0.0,
        "memt_fair_queued": 0.0,
    }

    report = fairness_report(before, after)

    assert report["served_by_tenant"] == {"a": 100.0, "b": 0.0}
    assert report["passed"] is False


@pytest.mark.parametrize("count", TENANT_COUNTS)
def test_tenant_pool_borrow_return_and_unordered_release(count):
    tenants = _tenants(count)
    reserved = 20
    borrowed = 10
    budget = (reserved + borrowed) * count
    quotas = [
        TenantQuota(tenant, (("hbm", reserved),), borrow_limit_bytes=borrowed)
        for tenant in tenants
    ]
    pool = TenantPool({"hbm": budget}, quotas=quotas)

    tickets = {
        tenant: pool.admit(tenant, {"hbm": reserved + borrowed})
        for tenant in tenants
    }
    state = pool.snapshot()
    # 容量守恒：budget = allocated + free，且借用量不超过共享余量。
    assert state["totals"]["hbm"] == budget
    assert state["shared_used"]["hbm"] == borrowed * count
    assert all(state["borrowed"][tenant] == borrowed for tenant in tenants)
    with pytest.raises(TenantQuotaError):
        pool.admit(tenants[0], {"hbm": 1})

    # 忙时归还：一个租户整体归还后可立即重新借入。
    pool.release(tickets[tenants[0]])
    assert pool.snapshot()["totals"]["hbm"] == budget - (reserved + borrowed)
    tickets[tenants[0]] = pool.admit(tenants[0], {"hbm": reserved + borrowed})
    assert pool.snapshot()["totals"]["hbm"] == budget

    # 乱序释放：逆序归还全部票据，所有用量回到零。
    for tenant in reversed(tenants):
        pool.release(tickets[tenant])
    final = pool.snapshot()
    assert final["totals"].get("hbm", 0) == 0
    assert all(value == 0 for value in final["borrowed"].values())
    assert all(value == 0 for value in final["shared_used"].values())


def _coordinator(tenants, *, reserved=40, work=20):
    quotas = [
        TenantQuota(tenant, (("hbm", reserved), ("host", reserved), ("ssd", reserved)))
        for tenant in tenants
    ]
    budget = reserved * len(tenants) + 80
    return StateCoordinator(
        {"hbm": budget, "host": budget, "ssd": budget},
        quotas,
        CostProfile("u6", (1,) * 8),
        quantum=work,
        max_cost=1024,
    )


def _operation(tenant, sequence):
    owner = Owner(
        tenant,
        "session",
        "inc",
        f"tx-{tenant}-{sequence}",
        "worker",
        "native-update",
        "state",
        f"request-{sequence}",
    )
    # 只计 h2d 工作量，避免依赖 HBM 计算窗口。
    return Operation(
        owner,
        f"{tenant}:{sequence}",
        "v1",
        "tile",
        (0, 20, 0, 0, 0, 0, 0, 0),
        sequence,
    )


def _assert_capacity_conserved(ledger):
    snapshot = ledger.snapshot()
    entitlement = snapshot["entitlement"]["totals"]
    for tier, budget in ledger.budgets.items():
        pool = snapshot["pools"][tier]
        allocated, reserved, quarantined = (
            pool["active"],
            pool["reserved"],
            pool["quarantine"],
        )
        free = budget - allocated - reserved - quarantined
        assert free >= 0
        assert allocated + free + reserved + quarantined == budget
        assert entitlement.get(tier, 0) == allocated + reserved + quarantined


def _execute(coordinator, operation):
    ledger = coordinator.physical
    claim = ledger.reserve(operation.owner, "hbm", 20)
    key = AllocationKey("hbm", "epoch", str(claim), 1)
    ledger.begin_prepare(claim)
    ledger.materialize(PreparedReceipt(claim, operation.owner, key, 20))
    grant = coordinator.authorize(operation, [claim], revalidated=True)
    coordinator.start(grant)
    coordinator.submit(grant, 0, operation.upper)
    coordinator.confirm(grant, 0, operation.upper)
    _assert_capacity_conserved(ledger)
    coordinator.finish(grant, fenced=True)
    ledger.retire(RetirementReceipt(claim, operation.owner, key, True))
    coordinator.settle(grant)
    _assert_capacity_conserved(ledger)


@pytest.mark.parametrize("count", TENANT_COUNTS)
def test_coordinator_service_credits_are_equal_within_quota(count):
    tenants = _tenants(count)
    rounds = 3
    coordinator = _coordinator(tenants)
    operations = [
        _operation(tenant, round_index * count + index)
        for round_index in range(rounds)
        for index, tenant in enumerate(tenants)
    ]
    while operations:
        selected = coordinator.choose(operations)
        assert selected is not None
        operations.remove(selected)
        _execute(coordinator, selected)

    state = coordinator.snapshot()
    # 每轮每个租户获得一个 20 信用量子；这是 metrics 的
    # memt_coordinated_service_credits{tenant} 数据源。
    assert state["service"] == {tenant: rounds * 20 for tenant in tenants}
    assert state["deficit"] == {tenant: 0 for tenant in tenants}
    _assert_capacity_conserved(coordinator.physical)
    assert coordinator.physical.snapshot()["pools"]["hbm"]["active"] == 0


