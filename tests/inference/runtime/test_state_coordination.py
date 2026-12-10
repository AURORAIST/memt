import random
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from memt_stack.inference.runtime.state_coordination import (
    AllocationKey,
    CostProfile,
    Operation,
    Owner,
    PhysicalLedger,
    PreparedReceipt,
    RetirementReceipt,
    ReaderLease,
    StateCoordinator,
)
from memt_stack.inference.runtime.tenancy import TenantQuota


def owner(t="a", tx="tx"):
    return Owner(t, "session", "inc", tx, "worker", "provider", "state", "request")


def work(n=0, h2d=0, cleanup=0):
    return (n, h2d, 0, 0, 0, 0, 0, cleanup)


def coordinator(**kwargs):
    quotas = [
        TenantQuota(t, (("hbm", 40), ("host", 40), ("ssd", 40)), borrow_limit_bytes=180)
        for t in ("a", "b")
    ]
    return StateCoordinator(
        {"hbm": 200, "host": 200, "ssd": 200},
        quotas,
        CostProfile("test", (1,) * 8),
        quantum=20,
        max_cost=80,
        pinned_bytes=60,
        **kwargs,
    )


def prepared(p, o, n=20, pool="hbm", role="window", pinned=False):
    c = p.reserve(o, pool, n, role=role, pinned=pinned)
    key = AllocationKey(pool, "epoch", str(c), 1)
    p.begin_prepare(c)
    p.materialize(PreparedReceipt(c, o, key, n))
    return c, key


def op(t="a", seq=0, upper=work(70)):
    return Operation(owner(t, str(seq)), str(seq), "v1", "tile", upper, seq)


def grant(c, operation):
    assert c.choose([operation]) == operation
    claim, key = prepared(c.physical, operation.owner)
    return c.authorize(operation, [claim], revalidated=True), claim, key


def release(c, g, claim, key):
    c.physical.retire(RetirementReceipt(claim, g.operation.owner, key, True))
    return c.settle(g)


def test_physical_dedup_role_and_holders():
    p = coordinator().physical
    a = owner()
    k, key = prepared(p, a, role="candidate")
    p.hold(k, a)
    p.hold(k, owner(tx="reader"))
    p.hold(k, a)
    p.change_role(k, "resident")
    s = p.snapshot()
    assert s["pools"]["hbm"]["active"] == 20
    assert s["entitlement"]["totals"]["hbm"] == 20
    assert sum(s["holders"].values()) == 40
    assert s["roles"] == {("hbm", "resident"): 20}
    with pytest.raises(RuntimeError):
        p.hold(k, owner("b"))
    with pytest.raises(RuntimeError):
        p.request_retirement(k)
    p.unhold(k, a)
    p.unhold(k, owner(tx="reader"))
    p.request_retirement(k)
    assert p.snapshot()["pools"]["hbm"]["active"] == 20
    p.retire(RetirementReceipt(k, a, key, True))
    assert p.snapshot()["entitlement"]["totals"]["hbm"] == 0


def test_pinned_is_host_subset_and_budget():
    p = coordinator().physical
    a = owner()
    k, key = prepared(p, a, 50, "host", "staging", True)
    assert p.snapshot()["pinned"] == p.snapshot()["pools"]["host"]["active"] == 50
    with pytest.raises(RuntimeError, match="pinned subset"):
        p.reserve(a, "host", 11, pinned=True)
    p.request_retirement(k)
    p.retire(RetirementReceipt(k, a, key, True))
    assert p.snapshot()["pinned"] == 0


def test_reserve_prepare_cancel_requires_evidence():
    p = coordinator().physical
    k = p.reserve(owner(), "ssd", 60)
    p.begin_prepare(k)
    with pytest.raises(RuntimeError):
        p.cancel(k)
    assert p.snapshot()["pools"]["ssd"]["reserved"] == 60
    p.cancel(k, confirmed_no_allocation=True)
    assert p.snapshot()["pools"]["ssd"]["reserved"] == 0


def test_wrong_receipt_retirement_and_stale_id():
    p = coordinator().physical
    k, key = prepared(p, owner())
    p.request_retirement(k)
    for receipt in (
        RetirementReceipt(k, owner("b"), key, True),
        RetirementReceipt(k, owner(), AllocationKey("hbm", "epoch", "wrong", 1), True),
        RetirementReceipt(k, owner(), key, False),
    ):
        with pytest.raises(RuntimeError):
            p.retire(receipt)
    r = RetirementReceipt(k, owner(), key, True)
    p.retire(r)
    with pytest.raises(KeyError):
        p.retire(r)


def test_duplicate_allocation_freezes_and_preserves_claim():
    p = coordinator().physical
    k, key = prepared(p, owner())
    other = p.reserve(owner(), "hbm", 20)
    p.begin_prepare(other)
    with pytest.raises(RuntimeError):
        p.materialize(PreparedReceipt(other, owner(), key, 20))
    s = p.snapshot()
    assert s["frozen"] and s["pools"]["hbm"]["quarantine"] == 20
    assert s["entitlement"]["totals"]["hbm"] == 40
    with pytest.raises(RuntimeError):
        p.reserve(owner(), "hbm", 1)


def test_active_byte_ns_counts_once():
    now = [0]
    p = PhysicalLedger({"hbm": 100}, [TenantQuota("a", (("hbm", 100),))], clock=lambda: now[0])
    k, key = prepared(p, owner(), 20, role="resident")
    p.hold(k, owner())
    now[0] = 5
    assert p.snapshot()["pools"]["hbm"]["physical_byte_ns"] == 100
    p.unhold(k, owner())
    p.request_retirement(k)
    now[0] = 8
    p.retire(RetirementReceipt(k, owner(), key, True))
    now[0] = 10
    assert p.snapshot()["pools"]["hbm"]["physical_byte_ns"] == 160


def test_grant_predebit_actual_cost_and_no_retirement_before_fence():
    c = coordinator()
    g, claim, key = grant(c, op())
    assert c.snapshot()["effective"]["a"] == -50
    with pytest.raises(RuntimeError):
        c.physical.request_retirement(claim)
    with pytest.raises(RuntimeError):
        c.choose([op("b")])
    c.start(g)
    with pytest.raises(RuntimeError):
        c.start(g)
    assert c.submit(g, 0, work(60)) is True
    assert c.submit(g, 0, work(60)) is False
    c.confirm(g, 0, work(35))
    c.confirm(g, 0, work(35))
    c.finish(g, fenced=True)
    with pytest.raises(RuntimeError):
        c.settle(g)
    r = release(c, g, claim, key)
    assert r.credits == 35 and c.snapshot()["deficit"]["a"] == -15
    assert c.snapshot()["service"] == {"a": 35}
    with pytest.raises(RuntimeError):
        c.settle(g)


def test_aggregate_rounding_and_out_of_order_confirm():
    c = coordinator()
    # Direct profile sanity: two bytes in one dimension, round once.
    p = CostProfile("fraction", (1,) * 8, scale=3)
    assert p.cost(work(2)) == 1
    g, k, key = grant(c, op(upper=work(10, 10)))
    c.start(g)
    c.submit(g, 0, work(5, 5))
    c.submit(g, 1, work(5, 5))
    c.confirm(g, 1, work(1, 3))
    with pytest.raises(RuntimeError, match="unconfirmed"):
        c.finish(g, fenced=True)
    c.confirm(g, 0, work(2, 2))
    c.finish(g, fenced=True)
    assert release(c, g, k, key).work == work(3, 5)


def test_start_cancel_race():
    c = coordinator()
    g, k, key = grant(c, op())
    barrier = Barrier(2)

    def start():
        barrier.wait()
        try:
            c.start(g)
            return True
        except RuntimeError:
            return False

    def cancel():
        barrier.wait()
        return c.cancel(g)

    with ThreadPoolExecutor(2) as executor:
        a = executor.submit(start)
        b = executor.submit(cancel)
        started, cancelled_before = a.result(), b.result()
    assert started != cancelled_before
    if started:
        c.finish(g, fenced=True)
    assert release(c, g, k, key).cancelled


def test_cancel_after_start_charges_and_allows_bounded_cleanup():
    c = coordinator()
    g, k, key = grant(c, op(upper=work(50, cleanup=3)))
    c.start(g)
    c.submit(g, 0, work(50))
    assert c.cancel(g) is False
    with pytest.raises(RuntimeError):
        c.submit(g, 1, work(0, cleanup=3))
    c.submit(g, 1, work(0, cleanup=3), cleanup=True)
    c.confirm(g, 0, work(20))
    c.confirm(g, 1, work(0, cleanup=2))
    c.finish(g, fenced=True)
    assert release(c, g, k, key).credits == 22


def test_unknown_completion_retains_debt_and_window():
    c = coordinator()
    g, k, key = grant(c, op())
    c.start(g)
    c.submit(g, 0, work(20))
    with pytest.raises(RuntimeError):
        c.finish(g, fenced=False)
    assert c.snapshot()["effective"]["a"] == -50 and c.snapshot()["unknown"]
    assert c.physical.snapshot()["pools"]["hbm"]["quarantine"] == 20
    with pytest.raises(RuntimeError):
        c.physical.retire(RetirementReceipt(k, g.operation.owner, key, True))
    with pytest.raises(RuntimeError):
        c.choose([op("b")])


def test_over_bound_records_actual_and_freezes():
    c = coordinator()
    g, k, key = grant(c, op(upper=work(10)))
    c.start(g)
    c.submit(g, 0, work(10))
    c.confirm(g, 0, work(30))
    assert c.snapshot()["frozen"]
    c.finish(g, fenced=True)
    receipt = release(c, g, k, key)
    assert receipt.credits == 30 and receipt.over_bound
    assert c.snapshot()["deficit"]["a"] == -10


def test_owner_and_readiness_checks():
    c = coordinator()
    a = op()
    c.choose([a])
    k, key = prepared(c.physical, owner("b"))
    with pytest.raises(RuntimeError):
        c.authorize(a, [k], revalidated=True)
    with pytest.raises(RuntimeError):
        c.authorize(a, [], revalidated=False)
    with pytest.raises(RuntimeError, match="HBM window"):
        c.authorize(a, [], revalidated=True)
    c.abandon(a)


def test_fairness_all_intervals_and_fast_refill():
    rng = random.Random(19)
    c = coordinator()
    extrema = [0, 0]
    for i in range(300):
        ops = [op(t, i * 2 + j, work(80)) for j, t in enumerate(("a", "b"))]
        selected = c.choose(ops)
        k, key = prepared(c.physical, selected.owner)
        g = c.authorize(selected, [k], revalidated=True)
        c.start(g)
        c.submit(g, 0, work(80))
        c.confirm(g, 0, work(rng.randint(1, 80)))
        c.finish(g, fenced=True)
        release(c, g, k, key)
        s = c.snapshot()
        assert all(-79 <= d <= 20 for d in s["deficit"].values())
        diff = s["service"].get("a", 0) - s["service"].get("b", 0)
        extrema = [min(extrema[0], diff), max(extrema[1], diff)]
        assert extrema[1] - extrema[0] <= 2 * (20 + 80 - 1)


def test_debt_survives_inactive_and_refill():
    c = coordinator()
    g, k, key = grant(c, op(upper=work(80)))
    c.start(g)
    c.submit(g, 0, work(80))
    c.confirm(g, 0, work(80))
    c.finish(g, fenced=True)
    release(c, g, k, key)
    assert c.snapshot()["deficit"]["a"] == -60
    assert c.choose([]) is None
    assert c.snapshot()["deficit"]["a"] == -60
    a = op(seq=2)
    c.choose([a])
    assert c.snapshot()["deficit"]["a"] == 20
    c.abandon(a)


def test_repeated_abandon_bounded():
    c = coordinator(max_zero=2)
    a = op()
    for _ in range(2):
        c.choose([a])
        c.abandon(a)
    with pytest.raises(RuntimeError):
        c.choose([a])


def test_abandon_requires_compensation_and_never_debits():
    c = coordinator()
    a = op()
    c.choose([a])
    k, key = prepared(c.physical, a.owner)
    with pytest.raises(RuntimeError, match="compensate"):
        c.abandon(a)
    c.physical.request_retirement(k)
    c.physical.retire(RetirementReceipt(k, a.owner, key, True))
    c.abandon(a)
    assert c.snapshot()["deficit"]["a"] == 20 and not c.snapshot()["service"]


def test_event_bound_and_conflicting_receipt_are_not_refunded():
    c = coordinator(max_events=1)
    g, k, key = grant(c, op())
    c.start(g)
    assert c.submit(g, 0, work(50))
    with pytest.raises(RuntimeError, match="event budget"):
        c.submit(g, 1, work(1))
    c.confirm(g, 0, work(25))
    with pytest.raises(RuntimeError, match="conflicting completion"):
        c.confirm(g, 0, work(26))
    assert c.snapshot()["unknown"] and c.snapshot()["frozen"]
    assert c.snapshot()["pending_events"][0][1] == work(25)


def test_u2_backing_tickets_follow_actual_pack_lifetime():
    import numpy as np

    from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
    from memt_stack.matrix_memory.errors import ResourceBudgetExceeded

    desc = MatrixDescriptor("float32", (4,), (2,), LayoutDescriptor("c", (0,)))
    budget = ResourceBudget(
        device_bytes=512,
        host_payload_bytes=4096,
        pinned_bytes=0,
        storage_bytes=128,
        cached_metadata_entries=1024,
    )
    with Runtime.open(device="cpu", budget=budget) as rt:
        host = rt.page_store.cache.capacity_bytes
        c = StateCoordinator(
            {"hbm": 512, "host": host, "ssd": 128},
            [
                TenantQuota("a", (("ssd", 32), ("host", 16))),
                TenantQuota("b", (("ssd", 32), ("host", 16))),
            ],
            CostProfile("backing", (1,) * 8),
            quantum=16,
            max_cost=128,
        )
        rt.configure_backing_tenants(
            {tenant: {"host": host, "ssd": 128} for tenant in ("a", "b")},
            authority=c.physical,
        )
        a = rt.create_matrix(desc, np.arange(4, dtype=np.float32), tenant_id="a")
        b = rt.create_matrix(desc, tenant_id="b")
        assert c.physical.snapshot()["backing_commitments"]["ssd"] == 32
        with a.snapshot() as old:
            with a.begin_transaction() as tx:
                tx.reserve_update_pages(((0,), (1,)))
                assert c.physical.snapshot()["backing_commitments"]["ssd"] == 48
                tx.write(desc.page_valid_region((0,)), np.ones(2, dtype=np.float32))
                tx.write(desc.page_valid_region((1,)), np.ones(2, dtype=np.float32))
                assert tx.commit().committed
            with a.begin_transaction() as tx:
                with pytest.raises(ResourceBudgetExceeded, match="U2 tenant SSD"):
                    tx.reserve_update_pages(((0,), (1,)))
            np.testing.assert_array_equal(a.read(snapshot=old), np.arange(4, dtype=np.float32))
            assert c.backing_snapshot(rt)["tenant_backing_enforced"]
            assert c.physical.snapshot()["backing_commitments"]["host"] <= 16
        rt.collect_garbage()
        assert c.physical.snapshot()["backing_commitments"]["ssd"] == 32
        with a.begin_transaction() as tx:
            tx.reserve_update_pages(((0,), (1,)))
            tx.write(desc.page_valid_region((0,)), np.ones(2, dtype=np.float32))
        assert c.physical.snapshot()["backing_commitments"]["ssd"] == 32
        rt.delete_matrix(a)
        rt.delete_matrix(b)
        assert c.physical.snapshot()["backing_commitments"]["ssd"] == 0
    assert not any(c.physical.snapshot()["backing_commitments"].values())


def test_frozen_backing_refuses_new_cache_ticket_without_blocking_read_fallback():
    p = coordinator().physical
    p.freeze_backing()
    assert p.admit_backing("a", "host", 8) is None
    with pytest.raises(RuntimeError, match="backing admission blocked"):
        p.admit_backing("a", "ssd", 8)
    assert not any(p.snapshot()["backing_commitments"].values())


def test_resident_query_grant_keeps_claim_and_rejects_foreign_tenant():
    c = coordinator()
    p = c.physical
    backing = Owner("a", "residency", "1", "immutable-page", "worker", "page-residency", "pv", "pv")
    claim, key = prepared(p, backing, role="resident")
    for tenant in ("b", "a"):
        reader = Owner(
            tenant, "session", "1", "query", "worker", "native-query-resident", "state", "request"
        )
        request = Operation(reader, tenant, "manifest", "pv", work(4), 0)
        c.choose((request,))
        if tenant == "b":
            with pytest.raises(RuntimeError, match="resident grant binding"):
                c.authorize_resident(request, claim, version_id="pv", revalidated=True)
            c.abandon(request)
            continue
        with pytest.raises(RuntimeError, match="resident grant binding"):
            c.authorize_resident(request, claim, version_id="wrong", revalidated=True)
        g = c.authorize_resident(request, claim, version_id="pv", revalidated=True)
        with pytest.raises(RuntimeError, match="still in use"):
            p.request_retirement(claim)
        c.start(g)
        c.submit(g, 0, work(4))
        c.confirm(g, 0, work(4))
        c.finish(g, fenced=True)
        assert c.settle(g).work == work(4)
    assert p.snapshot()["roles"][("hbm", "resident")] == 20
    p.request_retirement(claim)
    p.retire(RetirementReceipt(claim, backing, key, True))
    assert p.snapshot()["pools"]["hbm"]["active"] == 0



def test_resident_query_grant_uses_reader_lease_and_releases_after_fence():
    c = coordinator()
    claim, _ = resident_claim(c.physical)
    request_owner = Owner(
        "a", "query-session", "1", "query-tx", "worker",
        "native-query-resident", "query-state", "query-request"
    )
    request = Operation(request_owner, "query-reader", "manifest", "pv", work(4), 0)
    c.choose((request,))
    grant = c.authorize_resident(
        request, claim, version_id="pv", revalidated=True
    )
    lease_id = c._reader_leases[grant.grant_id]
    assert c.physical._claims[claim].grant is None
    assert c.physical._claims[claim].readers[lease_id][1] == "AUTHORIZED"
    c.start(grant)
    assert c.physical._claims[claim].readers[lease_id][1] == "ACTIVE"
    c.submit(grant, 0, work(4))
    c.confirm(grant, 0, work(4))
    c.finish(grant, fenced=True)
    assert lease_id not in c.physical._reader_index
    assert c.physical._claims[claim].state == "active"
    assert c.settle(grant).work == work(4)


def test_resident_query_cancel_before_start_releases_authorized_reader():
    c = coordinator()
    claim, _ = resident_claim(c.physical)
    request_owner = Owner(
        "a", "query-session", "1", "query-tx", "worker",
        "native-query-resident", "query-state", "query-request"
    )
    request = Operation(request_owner, "query-reader", "manifest", "pv", work(4), 0)
    c.choose((request,))
    grant = c.authorize_resident(
        request, claim, version_id="pv", revalidated=True
    )
    lease_id = c._reader_leases[grant.grant_id]
    assert c.cancel(grant) is True
    assert lease_id not in c.physical._reader_index
    assert c.settle(grant).cancelled


def test_unknown_resident_query_quarantines_reader_without_releasing_it():
    c = coordinator()
    claim, _ = resident_claim(c.physical)
    request_owner = Owner(
        "a", "query-session", "1", "query-tx", "worker",
        "native-query-resident", "query-state", "query-request"
    )
    request = Operation(request_owner, "query-reader", "manifest", "pv", work(4), 0)
    c.choose((request,))
    grant = c.authorize_resident(
        request, claim, version_id="pv", revalidated=True
    )
    lease_id = c._reader_leases[grant.grant_id]
    c.start(grant)
    with pytest.raises(RuntimeError, match="completion not confirmed"):
        c.finish(grant, fenced=False)
    assert c.physical._claims[claim].state == "quarantine"
    assert c.physical._claims[claim].readers[lease_id][1] == "UNKNOWN"
    assert lease_id in c.physical._reader_index
    with pytest.raises(RuntimeError):
        c.physical.request_retirement(claim)


def test_update_grant_detaches_resident_input_but_retires_window():
    c = coordinator()
    p = c.physical
    backing = Owner("a", "residency", "1", "immutable-page", "worker", "page-residency", "pv", "pv")
    resident, resident_key = prepared(p, backing, role="resident")
    update = Owner("a", "session", "1", "tx", "worker", "native-update", "state", "request")
    request = Operation(update, "update", "manifest", "tile", work(4, 16), 0)
    c.choose((request,))
    window, window_key = prepared(p, update)
    with pytest.raises(RuntimeError, match="invalid update resident input"):
        c.authorize(request, (window,), revalidated=True, resident_inputs=(("wrong", resident),))
    g = c.authorize(request, (window,), revalidated=True, resident_inputs=(("pv", resident),))
    c.start(g)
    c.submit(g, 0, work(4, 16))
    c.confirm(g, 0, work(4))
    c.finish(g, fenced=True)
    p.retire(RetirementReceipt(window, update, window_key, True))
    assert c.settle(g).work == work(4)
    assert p.snapshot()["roles"][("hbm", "resident")] == 20
    p.request_retirement(resident)
    p.retire(RetirementReceipt(resident, backing, resident_key, True))
    assert p.snapshot()["pools"]["hbm"]["active"] == 0


def group_op(tenant, tx, sequence):
    o = Owner(
        tenant,
        "session-" + tx,
        "inc",
        tx,
        "worker",
        "native-update",
        "state-" + tx,
        "request-" + tx,
    )
    return Operation(o, tx, "snapshot-" + tx, "tile", work(12), sequence)


def prepare_group(c):
    a, b = group_op("a", "tx-a", 0), group_op("b", "tx-b", 1)
    group = c.choose_group((a, b))
    assert group.operations == (a, b)
    x, xkey = prepared(c.physical, a.owner)
    y, ykey = prepared(c.physical, b.owner)
    grants = group.authorize({a: ((x,), (), (), True), b: ((y,), (), (), True)})
    return group, grants, ((x, xkey), (y, ykey))


def test_two_grants_independent_events_and_shared_ledger():
    c = coordinator()
    group, (a, b), ((x, xkey), (y, ykey)) = prepare_group(c)
    assert a.grant_id != b.grant_id
    assert c.snapshot()["effective"] == {"a": 8, "b": 8}
    assert c.physical.snapshot()["pools"]["hbm"]["active"] == 40
    with pytest.raises(RuntimeError):
        c.choose([op()])
    with pytest.raises(RuntimeError):
        c.start(a)
    group.start()
    group.submit(a, 0, work(12))
    group.submit(b, 0, work(12))
    group.confirm(b, 0, work(7))
    group.finish(b, fenced=True)
    c.physical.retire(RetirementReceipt(y, b.operation.owner, ykey, True))
    assert group.settle(b).credits == 7
    assert c.snapshot()["group"]["tx-a"]["state"] == "started"
    assert c.snapshot()["group"]["tx-a"]["pending_events"][0][1] is None
    assert c.physical.snapshot()["pools"]["hbm"]["active"] == 20
    group.confirm(a, 0, work(3))
    group.finish(a, fenced=True)
    c.physical.retire(RetirementReceipt(x, a.operation.owner, xkey, True))
    assert group.settle(a).credits == 3
    assert c.snapshot()["state"] == "idle"
    assert c.snapshot()["service"] == {"a": 3, "b": 7}
    assert c.physical.snapshot()["pools"]["hbm"]["active"] == 0
    with pytest.raises(RuntimeError):
        group.settle(a)



def test_group_lanes_share_resident_reader_set_and_release_independently():
    c = coordinator()
    resident, _ = resident_claim(c.physical)
    a = group_op("a", "shared-a", 0)
    b_owner = Owner(
        "a", "session-shared-b", "inc", "shared-b", "worker",
        "native-update", "state-shared-b", "request-shared-b"
    )
    b = Operation(b_owner, "shared-b", "snapshot-shared-b", "tile", work(12), 1)
    group = c.choose_group((a, b))
    assert group.operations == (a, b)
    aw, awk = prepared(c.physical, a.owner)
    bw, bwk = prepared(c.physical, b.owner)
    grants = group.authorize({
        a: ((aw,), (("pv", resident),), (), True),
        b: ((bw,), (("pv", resident),), (), True),
    })
    ga, gb = grants
    assert len(c.physical._claims[resident].readers) == 2
    assert c.physical._claims[resident].grant is None
    group.start()
    assert all(
        state == "ACTIVE"
        for _, state in c.physical._claims[resident].readers.values()
    )
    group.submit(ga, 0, work(12))
    group.submit(gb, 0, work(12))
    group.confirm(ga, 0, work(5))
    group.finish(ga, fenced=True)
    c.physical.retire(RetirementReceipt(aw, a.owner, awk, True))
    assert group.settle(ga).work == work(5)
    assert len(c.physical._claims[resident].readers) == 1
    assert next(iter(c.physical._claims[resident].readers.values()))[1] == "ACTIVE"
    group.confirm(gb, 0, work(7))
    group.finish(gb, fenced=True)
    c.physical.retire(RetirementReceipt(bw, b.owner, bwk, True))
    assert group.settle(gb).work == work(7)
    assert not c.physical._claims[resident].readers
    assert c.snapshot()["state"] == "idle"


def test_group_authorization_is_atomic_and_compensates():
    c = coordinator()
    a, b = group_op("a", "tx-a", 0), group_op("b", "tx-b", 1)
    group = c.choose_group((a, b))
    x, xkey = prepared(c.physical, a.owner)
    y, ykey = prepared(c.physical, b.owner)
    with pytest.raises(RuntimeError):
        group.authorize({a: ((x,), (), (), True), b: ((x,), (), (), True)})
    with pytest.raises(RuntimeError):
        group.authorize({a: ((x,), (), (), True), b: ((y,), (), (), False)})
    assert c.physical._claims[x].grant is None
    assert c.physical._claims[y].grant is None
    with pytest.raises(RuntimeError):
        group.start()
    with pytest.raises(RuntimeError):
        group.abandon()
    for o, key, allocation in ((a.owner, x, xkey), (b.owner, y, ykey)):
        c.physical.request_retirement(key)
        c.physical.retire(RetirementReceipt(key, o, allocation, True))
    group.abandon()
    assert c.snapshot()["state"] == "idle"


def test_group_unknown_work_quarantines_both_lanes():
    c = coordinator()
    group, (a, b), ((x, xkey), (y, ykey)) = prepare_group(c)
    group.start()
    group.submit(a, 0, work(12))
    group.submit(b, 0, work(12))
    with pytest.raises(RuntimeError, match="completion not confirmed"):
        group.finish(a, fenced=False)
    assert c.snapshot()["unknown"] and c.snapshot()["frozen"]
    assert c.physical.snapshot()["pools"]["hbm"]["quarantine"] == 40
    assert c.physical._claims[x].grant == a.grant_id
    assert c.physical._claims[y].grant == b.grant_id
    with pytest.raises(RuntimeError):
        group.submit(b, 1, work(1))
    with pytest.raises(RuntimeError):
        c.physical.retire(RetirementReceipt(y, b.operation.owner, ykey, True))
    with pytest.raises(RuntimeError):
        c.choose([op()])


def test_group_cancel_one_started_lane_and_settle_other():
    c = coordinator()
    group, (a, b), ((x, xkey), (y, ykey)) = prepare_group(c)
    group.start()
    group.submit(a, 0, work(12))
    assert not group.cancel(a)
    with pytest.raises(RuntimeError):
        group.submit(a, 1, work(1))
    group.submit(b, 0, work(12))
    group.confirm(a, 0, work(2))
    group.finish(a, fenced=True)
    c.physical.retire(RetirementReceipt(x, a.operation.owner, xkey, True))
    assert group.settle(a).cancelled
    group.confirm(b, 0, work(12))
    group.finish(b, fenced=True)
    c.physical.retire(RetirementReceipt(y, b.operation.owner, ykey, True))
    assert not group.settle(b).cancelled
    assert c.snapshot()["service"] == {"a": 2, "b": 12}


def test_group_selection_respects_same_tenant_predebit_and_transaction_identity():
    c = coordinator()
    a, b, d = (group_op("a", "tx-a", 0), group_op("a", "tx-b", 1), group_op("b", "tx-a", 2))
    # Distinct operations may refer to the same transaction; the test must
    # not accidentally exercise the separate duplicate operation-ID guard.
    with pytest.raises(ValueError, match="duplicate group operation"):
        c.choose_group((a, b, d))
    d = Operation(d.owner, "other-op-same-transaction", d.snapshot, d.scope, d.upper, d.sequence)
    group = c.choose_group((a, b, d))
    assert group.operations == (a, b)
    assert c.snapshot()["effective"]["a"] == -4
    group.abandon()


def test_group_candidate_authorization_is_exact_and_lane_local():
    c = coordinator()
    a, b = group_op("a", "tx-a", 0), group_op("b", "tx-b", 1)
    group = c.choose_group((a, b))
    x, xkey = prepared(c.physical, a.owner)
    y, ykey = prepared(c.physical, b.owner)
    ax, axkey = prepared(c.physical, a.owner, role="candidate")
    by, bykey = prepared(c.physical, b.owner, role="candidate")
    ga, gb = group.authorize({a: ((x,), (), (ax,), True), b: ((y,), (), (by,), True)})
    assert not c.candidate_is_authorized(ax, a.owner)
    group.start()
    assert c.candidate_is_authorized(ax, a.owner)
    assert c.candidate_is_authorized(by, b.owner)
    assert not c.candidate_is_authorized(ax, b.owner)
    assert not c.candidate_is_authorized(x, a.owner)
    group.submit(ga, 0, work(12))
    group.confirm(ga, 0, work(12))
    group.finish(ga, fenced=True)
    assert not c.candidate_is_authorized(ax, a.owner)
    assert c.candidate_is_authorized(by, b.owner)
    c.physical.retire(RetirementReceipt(x, a.owner, xkey, True))
    c.physical.request_retirement(ax)
    c.physical.retire(RetirementReceipt(ax, a.owner, axkey, True))
    group.settle(ga)
    group.submit(gb, 0, work(12))
    group.confirm(gb, 0, work(12))
    group.finish(gb, fenced=True)
    assert not c.candidate_is_authorized(by, b.owner)
    c.physical.retire(RetirementReceipt(y, b.owner, ykey, True))
    c.physical.request_retirement(by)
    c.physical.retire(RetirementReceipt(by, b.owner, bykey, True))
    group.settle(gb)
    assert c.snapshot()["state"] == "idle"
    assert c.physical.snapshot()["pools"]["hbm"]["active"] == 0


def test_group_candidate_authorization_rejects_unknown_lane():
    c = coordinator()
    a = group_op("a", "tx-a", 0)
    group = c.choose_group((a,))
    x, _ = prepared(c.physical, a.owner)
    ax, _ = prepared(c.physical, a.owner, role="candidate")
    (ga,) = group.authorize({a: ((x,), (), (ax,), True)})
    group.start()
    assert c.candidate_is_authorized(ax, a.owner)
    group.submit(ga, 0, work(12))
    group.unknown(ga)
    assert not c.candidate_is_authorized(ax, a.owner)



def resident_claim(p, tenant="a", version="pv"):
    backing = Owner(tenant, "residency", "1", "immutable-page", "worker",
                    "page-residency", version, version)
    return prepared(p, backing, role="resident")


def test_reader_leases_share_resident_and_release_independently():
    p = coordinator().physical
    claim, _ = resident_claim(p)
    a = Owner("a", "s-a", "1", "tx-a", "worker", "native-query-resident", "state-a", "r-a")
    b = Owner("a", "s-b", "1", "tx-b", "worker", "native-query-resident", "state-b", "r-b")
    leases = (
        ReaderLease("lease-a", claim, 101, a, "pv"),
        ReaderLease("lease-b", claim, 102, b, "pv"),
    )
    p.register_readers(leases)
    assert p.snapshot()["readers"][("hbm", "resident", "a")] == 2
    p.activate_reader("lease-a")
    p.activate_reader("lease-b")
    p.release_reader("lease-a", fence_confirmed=True)
    assert p.snapshot()["readers"][("hbm", "resident", "a")] == 1
    with pytest.raises(RuntimeError, match="still in use"):
        p.request_retirement(claim)
    p.release_reader("lease-b", fence_confirmed=True)
    assert p.snapshot()["readers"][("hbm", "resident", "a")] == 0


def test_reader_lease_batch_is_atomic_and_fence_protected():
    p = coordinator().physical
    claim, _ = resident_claim(p)
    a = Owner("a", "s-a", "1", "tx-a", "worker", "native-query-resident", "state-a", "r-a")
    good = ReaderLease("lease-good", claim, 201, a, "pv")
    wrong = ReaderLease("lease-wrong", claim, 202, owner("b"), "pv")
    with pytest.raises(RuntimeError, match="invalid resident reader binding"):
        p.register_readers((good, wrong))
    assert not p._claims[claim].readers
    p.register_readers((good,))
    with pytest.raises(RuntimeError, match="pre-start release"):
        p.release_reader("lease-good")
    p.activate_reader("lease-good")
    with pytest.raises(RuntimeError, match="confirmed fence"):
        p.release_reader("lease-good")
    assert "lease-good" in p._reader_index
    p.release_reader("lease-good", fence_confirmed=True)
    with pytest.raises(RuntimeError, match="unknown reader lease"):
        p.release_reader("lease-good", fence_confirmed=True)



def test_external_holder_and_reader_lease_are_independent_retirement_guards():
    p = coordinator().physical
    claim, _ = resident_claim(p)
    holder = owner("a", "external-holder")
    reader = Owner(
        "a", "reader-session", "1", "reader-tx", "worker",
        "native-query-resident", "reader-state", "reader-request"
    )
    p.hold(claim, holder)
    p.register_readers((ReaderLease("holder-reader", claim, 401, reader, "pv"),))
    p.activate_reader("holder-reader")
    p.release_reader("holder-reader", fence_confirmed=True)
    with pytest.raises(RuntimeError, match="still in use"):
        p.request_retirement(claim)
    p.unhold(claim, holder)
    p.request_retirement(claim)



def test_unknown_reader_quarantines_resident_and_blocks_retirement():
    p = coordinator().physical
    claim, key = resident_claim(p)
    a = Owner("a", "s-a", "1", "tx-a", "worker", "native-query-resident", "state-a", "r-a")
    p.register_readers((ReaderLease("lease-unknown", claim, 301, a, "pv"),))
    p.activate_reader("lease-unknown")
    p.mark_reader_unknown("lease-unknown")
    assert p.snapshot()["pools"]["hbm"]["quarantine"] == 20
    with pytest.raises(RuntimeError):
        p.request_retirement(claim)
    with pytest.raises(RuntimeError):
        p.release_reader("lease-unknown", fence_confirmed=True)
    with pytest.raises(RuntimeError):
        p.retire(RetirementReceipt(claim, p._claims[claim].owner, key, True))


def test_reader_lease_concurrent_activate_and_release_are_linearizable():
    p = coordinator().physical
    claim, _ = resident_claim(p)
    reader = Owner(
        "a", "parallel-session", "1", "parallel-tx", "worker",
        "native-query-resident", "parallel-state", "parallel-request"
    )
    leases = tuple(
        ReaderLease(f"parallel-{i}", claim, 500 + i, reader, "pv")
        for i in range(32)
    )
    p.register_readers(leases)

    def activate_and_release(lease):
        p.activate_reader(lease.lease_id)
        return p.release_reader(lease.lease_id, fence_confirmed=True)

    with ThreadPoolExecutor(max_workers=16) as pool:
        released = list(pool.map(activate_and_release, leases))
    assert {x.lease_id for x in released} == {x.lease_id for x in leases}
    assert not p._claims[claim].readers
    assert not p._reader_index
    assert p._claims[claim].state == "active"


def test_reader_lease_duplicate_concurrent_release_has_one_winner():
    p = coordinator().physical
    claim, _ = resident_claim(p)
    reader = Owner(
        "a", "race-session", "1", "race-tx", "worker",
        "native-query-resident", "race-state", "race-request"
    )
    lease = ReaderLease("release-race", claim, 601, reader, "pv")
    p.register_readers((lease,))
    p.activate_reader(lease.lease_id)

    def release():
        try:
            p.release_reader(lease.lease_id, fence_confirmed=True)
            return "released"
        except RuntimeError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: release(), range(2)))
    assert outcomes.count("released") == 1
    assert outcomes.count("rejected") == 1
    assert not p._claims[claim].readers
    assert lease.lease_id not in p._reader_index


def test_reader_registration_racing_retirement_never_leaves_retired_reader():
    p = coordinator().physical
    claim, _ = resident_claim(p)
    reader = Owner(
        "a", "retire-race-session", "1", "retire-race-tx", "worker",
        "native-query-resident", "retire-race-state", "retire-race-request"
    )
    lease = ReaderLease("register-retire-race", claim, 701, reader, "pv")
    from threading import Barrier
    barrier = Barrier(2)

    def register():
        barrier.wait()
        try:
            p.register_readers((lease,))
            return "registered"
        except RuntimeError:
            return "rejected"

    def retire():
        barrier.wait()
        try:
            p.request_retirement(claim)
            return "retiring"
        except RuntimeError:
            return "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(register)
        b = pool.submit(retire)
        registered, retired = a.result(), b.result()

    current = p._claims[claim]
    if registered == "registered":
        assert retired == "blocked"
        assert lease.lease_id in p._reader_index
        p.activate_reader(lease.lease_id)
        p.release_reader(lease.lease_id, fence_confirmed=True)
        p.request_retirement(claim)
    else:
        assert retired == "retiring"
        assert lease.lease_id not in p._reader_index
        assert not current.readers

