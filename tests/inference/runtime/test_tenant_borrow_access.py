"""Cross-tenant resident reads require a live MemT lease and GMMR fence."""

import numpy as np

from memt_stack.inference.runtime.matrix.residency_authority import ResidencyAuthority
from memt_stack.inference.runtime.state_coordination import (
    CostProfile,
    Operation,
    Owner,
    StateCoordinator,
)
from memt_stack.inference.runtime.tenancy import TenantQuota
from memt_stack.inference.runtime.tenant_leases import BorrowLeaseManager
from memt_stack.inference.runtime.tenant_reclaim import ReclaimPlanner
from memt_stack.inference.runtime.tenant_reclaim_executor import TenantReclaimExecutor
from memt_stack.inference.runtime.tenant_resources import TenantResourceRegistry
from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime


def _setup():
    budget = ResourceBudget(
        device_bytes=4096,
        host_payload_bytes=16384,
        pinned_bytes=0,
        storage_bytes=4096,
    )
    runtime = Runtime.open(device="cpu", budget=budget)
    caps = {
        "hbm": 4096,
        "host": runtime.page_store.cache.capacity_bytes,
        "ssd": 4096,
    }
    coordinator = StateCoordinator(
        caps,
        [
            TenantQuota("owner", (("hbm", 16), ("ssd", 2048))),
            TenantQuota("borrower", (("hbm", 2048), ("ssd", 2048))),
        ],
        CostProfile("borrow-read-test", (1,) * 8),
        quantum=16,
        max_cost=4096,
    )
    runtime.configure_backing_tenants(
        {
            tenant: {tier: caps[tier] for tier in ("host", "ssd")}
            for tenant in ("owner", "borrower")
        },
        authority=coordinator.physical,
    )
    authority = ResidencyAuthority(runtime, coordinator)
    runtime.device_residency.configure_residency_authority(authority)
    descriptor = MatrixDescriptor(
        "float32", (4,), (4,), LayoutDescriptor("borrow-read", (0,), 0)
    )
    matrix = runtime.create_matrix(
        descriptor, np.arange(4, dtype=np.float32), tenant_id="owner"
    )
    with matrix.snapshot() as snapshot:
        with runtime._metadata_lock:
            version = matrix._resolve_page_version((0,), snapshot)
        runtime.device_residency.prefetch(version)
    registry = TenantResourceRegistry()
    planner = ReclaimPlanner(registry, quotas={"owner": 0, "borrower": 16})
    executor = TenantReclaimExecutor(registry, planner, authority)
    executor.sync_inventory()
    leases = BorrowLeaseManager(registry)
    authority.attach_borrow_lease_manager(leases)
    return runtime, matrix, authority, version, registry, planner, executor, leases


def test_borrower_can_read_owner_page_only_with_live_lease_and_fence():
    runtime, matrix, authority, version, registry, planner, executor, leases = _setup()
    try:
        page = next(iter(executor.sync_inventory()))
        lease = leases.grant(
            page.resource_id, "borrower", ttl_ns=10_000_000_000,
            lease_id="owner-to-borrower",
        )
        executor.sync_inventory()
        assert registry.get(page.resource_id).lease_id == lease.lease_id
        assert registry.get(page.resource_id).locked is False
        assert registry.get(page.resource_id).protected
        owner = Owner(
            "borrower", "borrower-session", "1", "borrower-query",
            runtime.runtime_id, "native-query-resident", "borrower-state",
            "borrower-request",
        )
        op = Operation(
            owner,
            "borrowed-read",
            "borrower-snapshot",
            version.page_version_id,
            (4, 0, 0, 0, 0, 0, 0, 0),
        )
        output = []
        receipt = authority.read(
            op,
            version,
            lambda view: output.append(view.copy()),
            revalidate=lambda candidate: candidate is op,
            borrow_lease_id=lease.lease_id,
        )
        assert receipt.work == op.upper
        np.testing.assert_array_equal(output[0], np.arange(4, dtype=np.float32))
        assert leases.snapshot()["active_accesses_by_lease"] == {}
        assert registry.get(page.resource_id).active is False
        assert registry.get(page.resource_id).in_flight is False

        leases.request_owner_return(lease.lease_id)
        returned = leases.confirm_return(lease.lease_id)
        assert returned.state.value == "returned"

        # Once returned, the owner can reclaim the exact physical extent.
        planner.leases = leases.snapshot()["leases"]
        plan = planner.plan(16)
        assert plan.status == "ready"
        result = executor.execute(plan)
        assert result.status == "completed"
        assert result.reclaimed_bytes == 16
        assert runtime.device_pool.stats().allocated_bytes == 0
    finally:
        runtime.delete_matrix(matrix)
        runtime.close()


def test_cross_tenant_read_without_lease_is_rejected():
    runtime, matrix, authority, version, _registry, _planner, _executor, _leases = _setup()
    try:
        owner = Owner(
            "borrower", "borrower-session", "1", "borrower-query",
            runtime.runtime_id, "native-query-resident", "borrower-state",
            "borrower-request",
        )
        op = Operation(
            owner,
            "unleased-read",
            "borrower-snapshot",
            version.page_version_id,
            (4, 0, 0, 0, 0, 0, 0, 0),
        )
        try:
            authority.read(
                op,
                version,
                lambda _view: None,
                revalidate=lambda candidate: candidate is op,
            )
        except RuntimeError as exc:
            assert "requires an active borrow lease" in str(exc)
        else:
            raise AssertionError("cross-tenant read unexpectedly succeeded")
    finally:
        runtime.delete_matrix(matrix)
        runtime.close()
