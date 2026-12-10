"""U6.4 tests for safe and deterministic reclaim planning."""

import pytest

from memt_stack.inference.runtime.tenant_reclaim import ReclaimPlanner
from memt_stack.inference.runtime.tenant_resources import (
    TenantPage,
    TenantResourceRegistry,
)


def _add(registry, resource_id, tenant, nbytes, *, cost, access=0, last=0, **flags):
    values = {
        "resource_id": resource_id,
        "tenant_id": tenant,
        "tier": "hbm",
        "nbytes": nbytes,
        "rebuild_cost_ns": cost,
        "access_count": access,
        "last_access_ns": last,
        "state_unknown": False,
    }
    values.update(flags)
    registry.register(TenantPage(**values))


def test_planner_prefers_returned_borrow_page_then_over_quota_and_minimum_damage():
    registry = TenantResourceRegistry()
    _add(registry, "a-expensive", "a", 100, cost=1000, access=8, last=8)
    _add(registry, "a-cheap", "a", 100, cost=100, access=1, last=1)
    _add(registry, "b-page", "b", 100, cost=500, access=2, last=2)
    registry.assign_borrower("b-page", "c", "lease-b-c")
    registry.return_borrowed("b-page", "lease-b-c")

    planner = ReclaimPlanner(
        registry,
        quotas={"a": 100, "b": 50, "c": 100},
        leases={
            "lease-b-c": {
                "resource_id": "b-page",
                "state": "returned",
                "reason": "owner_demand",
            }
        },
    )
    plan = planner.plan(
        150,
        observation_window_accesses=10,
    )
    assert plan.status == "ready"
    assert plan.planned_bytes == 200
    assert plan.selected[0].resource_id == "b-page"
    assert plan.selected[0].priority_group == 0
    assert plan.selected[1].resource_id == "a-cheap"
    assert plan.selected[1].priority_group == 1
    assert plan.to_dict()["execution_performed"] is False
    assert registry.snapshot()["page_count"] == 3


def test_planner_excludes_active_locked_inflight_and_unknown_pages():
    registry = TenantResourceRegistry()
    _add(registry, "active", "a", 100, cost=1, active=True)
    _add(registry, "locked", "a", 100, cost=1, locked=True)
    _add(registry, "inflight", "a", 100, cost=1, in_flight=True)
    _add(registry, "unknown", "a", 100, cost=1, state_unknown=True)

    plan = ReclaimPlanner(registry, quotas={"a": 0}).plan(100)
    assert plan.status == "insufficient_reclaimable_capacity"
    assert plan.candidate_bytes == 0
    assert plan.excluded_protected_pages == 4
    assert plan.excluded_protected_bytes == 400


def test_planner_keeps_unknown_cost_after_known_cost_and_requires_opt_in_for_in_quota():
    registry = TenantResourceRegistry()
    _add(registry, "unknown-cost", "a", 100, cost=None)
    _add(registry, "known-cost", "a", 100, cost=100, access=1)
    planner = ReclaimPlanner(registry, quotas={"a": 200})

    restricted = planner.plan(100)
    assert restricted.status == "insufficient_reclaimable_capacity"
    assert restricted.selected == ()

    allowed = planner.plan(
        150,
        observation_window_accesses=10,
        allow_in_quota=True,
    )
    assert [item.resource_id for item in allowed.selected] == [
        "known-cost",
        "unknown-cost",
    ]
    assert allowed.selected[-1].damage_per_byte is None


@pytest.mark.parametrize("requested", [0, -1, 1.5, True])
def test_planner_rejects_invalid_requested_bytes(requested):
    registry = TenantResourceRegistry()
    with pytest.raises(ValueError):
        ReclaimPlanner(registry, quotas={}).plan(requested)
