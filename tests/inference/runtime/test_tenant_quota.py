"""U6.2 tests for deterministic weighted quota allocation."""

import pytest

from memt_stack.inference.runtime.tenant_quota import (
    build_tenant_quota_view,
    compute_weighted_quotas,
)
from memt_stack.inference.runtime.tenant_resources import (
    TenantPage,
    TenantResourceRegistry,
)


def test_weighted_quotas_sum_exactly_and_use_stable_tie_breaking():
    assert compute_weighted_quotas(
        10, {"tenant-c": 1, "tenant-a": 1, "tenant-b": 1}
    ) == {"tenant-a": 4, "tenant-b": 3, "tenant-c": 3}
    assert compute_weighted_quotas(
        100, {"large": 3, "small": 1}
    ) == {"large": 75, "small": 25}
    assert sum(compute_weighted_quotas(1_000_003, {
        "a": 0.1, "b": 0.2, "c": 0.7,
    }).values()) == 1_000_003


@pytest.mark.parametrize(
    "budget,weights",
    [
        (-1, {"a": 1}),
        (1.5, {"a": 1}),
        (10, {}),
        (10, {"": 1}),
        (10, {"a": 0}),
        (10, {"a": -1}),
        (10, {"a": float("nan")}),
        (10, {"a": True}),
    ],
)
def test_weighted_quota_rejects_invalid_inputs(budget, weights):
    with pytest.raises(ValueError):
        compute_weighted_quotas(budget, weights)


def test_quota_view_separates_owned_and_borrowed_usage():
    registry = TenantResourceRegistry()
    registry.register(TenantPage(
        resource_id="page-a",
        tenant_id="a",
        tier="hbm",
        nbytes=60,
        state_unknown=False,
    ))
    registry.assign_borrower("page-a", "b", "lease-a-b")
    registry.register(TenantPage(
        resource_id="page-b",
        tenant_id="b",
        tier="hbm",
        nbytes=20,
        state_unknown=False,
    ))
    view = build_tenant_quota_view(
        registry.snapshot(), {"a": 50, "b": 50, "c": 10}
    )
    assert view["a"]["owned_bytes"] == 60
    assert view["a"]["borrowed_out_bytes"] == 60
    assert view["a"]["over_quota_bytes"] == 10
    assert view["b"]["owned_bytes"] == 20
    assert view["b"]["borrowed_in_bytes"] == 60
    assert view["b"]["consumed_bytes"] == 80
    assert view["b"]["borrowed_over_quota_bytes"] == 30
    assert view["c"]["idle_quota_bytes"] == 10
