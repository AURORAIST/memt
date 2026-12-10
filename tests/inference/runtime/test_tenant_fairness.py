"""U6.6 tests for tenant fairness reporting."""

import pytest

from memt_stack.inference.runtime.tenant_fairness import (
    FairnessReporter,
    jain_fairness,
)
from memt_stack.inference.runtime.tenant_resources import (
    TenantPage,
    TenantResourceRegistry,
)


def test_jain_index_handles_equal_unequal_and_empty_demand_sets():
    assert jain_fairness([]) is None
    assert jain_fairness([1.0, 1.0, 1.0]) == 1.0
    assert jain_fairness([1.0, 0.0]) == 0.5
    assert jain_fairness([0.5, 1.0]) == pytest.approx(0.9)


def test_report_separates_quota_attainment_demand_satisfaction_and_borrowing():
    registry = TenantResourceRegistry()
    registry.register(TenantPage(
        resource_id="owned-a",
        tenant_id="a",
        tier="hbm",
        nbytes=60,
        state_unknown=False,
    ))
    registry.register(TenantPage(
        resource_id="owned-b",
        tenant_id="b",
        tier="hbm",
        nbytes=20,
        state_unknown=False,
    ))
    registry.assign_borrower("owned-a", "b", "lease-a-b")
    leases = {
        "leases": {
            "lease-a-b": {
                "owner_tenant_id": "a",
                "borrower_tenant_id": "b",
                "nbytes": 60,
                "state": "returned",
                "revoke_requested_ns": 100,
                "returned_ns": 145,
            }
        }
    }
    report = FairnessReporter().report(
        registry.snapshot(),
        quotas={"a": 50, "b": 50, "c": 10},
        demand_bytes_by_tenant={"a": 60, "b": 80, "c": 0},
        leases_snapshot=leases,
        wait_samples_ns_by_tenant={"a": [10, 20, 30], "b": [100]},
        reclaimed_loss_ns_by_tenant={"a": 500},
    )

    assert report["jain_demand_satisfaction"] == pytest.approx(1.0)
    assert report["tenants"]["a"]["quota_attainment"] == 1.0
    assert report["tenants"]["a"]["over_quota_bytes"] == 10
    assert report["tenants"]["b"]["borrowed_in_bytes"] == 60
    assert report["tenants"]["b"]["demand_satisfaction"] == 1.0
    assert report["tenants"]["a"]["borrow_return_mean_ns"] == 45
    assert report["tenants"]["a"]["wait_p95_ns"] == 30
    assert report["tenants"]["a"]["reclaimed_loss_ns"] == 500
    assert report["tenants"]["c"]["demand_satisfaction"] is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quotas": {"a": -1}, "demand_bytes_by_tenant": {}},
        {"quotas": {"a": 1}, "demand_bytes_by_tenant": {"a": -1}},
        {
            "quotas": {"a": 1},
            "demand_bytes_by_tenant": {"a": 1},
            "wait_samples_ns_by_tenant": {"a": [-1]},
        },
    ],
)
def test_report_rejects_negative_accounting_inputs(kwargs):
    with pytest.raises(ValueError):
        FairnessReporter().report(
            {},
            quotas=kwargs["quotas"],
            demand_bytes_by_tenant=kwargs["demand_bytes_by_tenant"],
            wait_samples_ns_by_tenant=kwargs.get("wait_samples_ns_by_tenant"),
        )
