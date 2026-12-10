"""U2-A: aggregate shared usage, independent of ticket release ordering."""

import random
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from threading import Barrier

import pytest

from memt_stack.inference.runtime.tenancy import (
    Resource,
    ResourceTicket,
    TenantPool,
    TenantQuota,
    TenantQuotaError,
)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def pool(clock=None):
    return TenantPool(
        {Resource.HBM: 300, Resource.HOST: 300},
        quotas=[
            TenantQuota(
                t,
                ((Resource.HBM, 100), (Resource.HOST, 100)),
                borrow_limit_bytes=200,
                borrow_timeout_seconds=5,
            )
            for t in ("a", "b")
        ],
        clock=clock,
    )


def check(p, live):
    snap = p.snapshot()
    expected = {t: {r: 0 for r in ("hbm", "host")} for t in ("a", "b")}
    for tenant, amounts, _ in live:
        for r, n in amounts.items():
            expected[tenant][r] += n
    assert snap["by_tenant"] == expected
    for r in ("hbm", "host"):
        assert snap["totals"][r] == sum(u[r] for u in expected.values())
        assert snap["shared_used"].get(r, 0) == sum(max(0, u[r] - 100) for u in expected.values())
    for t, usage in expected.items():
        borrowed = sum(max(0, n - 100) for n in usage.values())
        assert snap["borrowed"][t] == borrowed
        assert (t in snap["borrowed_since"]) == bool(borrowed)


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_all_release_orders(order):
    p = pool()
    amounts = [{"hbm": 80, "host": 20}, {"hbm": 50, "host": 90}, {"hbm": 30, "host": 10}]
    tickets = [p.admit("a", x) for x in amounts]
    live = [("a", x, t) for x, t in zip(amounts, tickets)]
    check(p, live)
    for i in order:
        tickets[i].release()
        live = [x for x in live if x[2] is not tickets[i]]
        check(p, live)


def test_release_of_floor_ticket_restores_shared_capacity():
    p = pool()
    a = p.admit("a", {"hbm": 80})
    b = p.admit("a", {"hbm": 50})
    assert p.borrowed("a") == 30
    a.release()
    assert p.snapshot()["shared_used"]["hbm"] == 0
    c = p.admit("b", {"hbm": 200})
    b.release()
    c.release()
    check(p, [])


def test_release_of_original_borrow_ticket_does_not_erase_debt():
    p = pool()
    a = p.admit("a", {"hbm": 80})
    b = p.admit("a", {"hbm": 50})
    c = p.admit("a", {"hbm": 40})
    b.release()
    assert p.snapshot()["shared_used"]["hbm"] == 20
    with pytest.raises(TenantQuotaError):
        p.admit("b", {"hbm": 181})
    a.release()
    c.release()
    check(p, [])


def test_borrow_episode_survives_ticket_rotation_and_resets_at_zero():
    clock = Clock()
    p = pool(clock)
    a = p.admit("a", {"hbm": 100})
    b = p.admit("a", {"hbm": 10})
    clock.now = 4
    c = p.admit("a", {"hbm": 20})
    b.release()
    clock.now = 6
    with pytest.raises(TenantQuotaError, match="borrow timeout"):
        p.admit("a", {"hbm": 1})
    assert p.snapshot()["borrowed_since"]["a"] == 0
    c.release()
    assert "a" not in p.snapshot()["borrowed_since"]
    d = p.admit("a", {"hbm": 20})
    assert p.snapshot()["borrowed_since"]["a"] == 6
    a.release()
    d.release()
    check(p, [])


def test_failed_registration_is_atomic_and_live_registration_rejected():
    p = pool()
    with pytest.raises(ValueError, match="exceed the shared budget"):
        p.register_tenant(TenantQuota("c", (("hbm", 50), ("host", 101))))
    p.register_tenant(TenantQuota("c", (("hbm", 100), ("host", 100))))
    a = p.admit("a", {"hbm": 100})
    with pytest.raises(RuntimeError, match="idle, unbound"):
        p.register_tenant(TenantQuota("d"))
    a.release()


def test_unavoidable_overage_is_charged_until_release():
    p = pool()
    a = p.admit("a", {"hbm": 80})
    b = p.charge("a", {"hbm": 240})
    assert p.snapshot()["totals"]["hbm"] == 320
    assert p.borrowed("a") == 220
    with pytest.raises(TenantQuotaError):
        p.admit("b", {"hbm": 1})
    a.release()
    assert p.borrowed("a") == 140
    b.release()
    check(p, [])


def test_ticket_membership_and_readonly_amounts():
    p = pool()
    a = p.admit("a", {"hbm": 50})
    with pytest.raises(TypeError):
        a.amounts["hbm"] = 10
    fake = ResourceTicket(p, "a", None, None, {"hbm": 50}, {})
    with pytest.raises(RuntimeError, match="not active"):
        fake.release()
    with pytest.raises(RuntimeError, match="another pool"):
        pool().release(a)
    a.release()
    with pytest.raises(RuntimeError, match="already released"):
        a.release()
    check(p, [])


def test_randomized_against_independent_usage_oracle():
    rng = random.Random(903)
    p = pool(Clock())
    live = []
    for _ in range(1500):
        if live and rng.random() < 0.45:
            t, amounts, ticket = live.pop(rng.randrange(len(live)))
            ticket.release()
        else:
            tenant = rng.choice(("a", "b"))
            amounts = {r: rng.randrange(1, 100) for r in ("hbm", "host")}
            try:
                ticket = p.admit(tenant, amounts)
            except TenantQuotaError:
                pass
            else:
                live.append((tenant, amounts, ticket))
        check(p, live)
        assert all(n <= 300 for n in p.snapshot()["totals"].values())
        assert all(n <= 100 for n in p.snapshot()["shared_used"].values())
    for _, _, ticket in live:
        ticket.release()
    check(p, [])


def test_concurrent_shared_admission():
    p = pool()
    barrier = Barrier(2)

    def acquire(tenant):
        barrier.wait(timeout=5)
        try:
            return p.admit(tenant, {"hbm": 180})
        except TenantQuotaError:
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(acquire, ("a", "b")))
    accepted = [t for t in results if t is not None]
    assert len(accepted) == 1
    accepted[0].release()
    check(p, [])


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), -1, 0])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="Borrow timeouts"):
        TenantQuota("a", borrow_timeout_seconds=timeout)
