"""U6.5 integration: MemT plan to confirmed GMMR physical retirement."""

import numpy as np
import pytest

from memt_stack.inference.runtime.matrix.residency_authority import ResidencyAuthority
from memt_stack.inference.runtime.state_coordination import CostProfile, StateCoordinator
from memt_stack.inference.runtime.tenancy import TenantQuota
from memt_stack.inference.runtime.tenant_quota import build_tenant_quota_view
from memt_stack.inference.runtime.tenant_reclaim import ReclaimPlanner
from memt_stack.inference.runtime.tenant_reclaim_executor import TenantReclaimExecutor
from memt_stack.inference.runtime.tenant_resources import TenantResourceRegistry
from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime


def _resident_runtime():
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
            TenantQuota("tenant-a", (("hbm", 16), ("ssd", 2048))),
            TenantQuota("tenant-b", (("hbm", 2048), ("ssd", 2048))),
        ],
        CostProfile("u65-reclaim-test", (1,) * 8),
        quantum=16,
        max_cost=4096,
    )
    runtime.configure_backing_tenants(
        {
            tenant: {tier: caps[tier] for tier in ("host", "ssd")}
            for tenant in ("tenant-a", "tenant-b")
        },
        authority=coordinator.physical,
    )
    authority = ResidencyAuthority(runtime, coordinator)
    runtime.device_residency.configure_residency_authority(authority)
    descriptor = MatrixDescriptor(
        "float32",
        (8,),
        (4,),
        LayoutDescriptor("u65-logical", (0,), 0),
    )
    matrix = runtime.create_matrix(
        descriptor, np.arange(8, dtype=np.float32), tenant_id="tenant-a"
    )
    with matrix.snapshot() as snapshot:
        with runtime._metadata_lock:
            version = matrix._resolve_page_version((0,), snapshot)
        runtime.device_residency.prefetch(version)
    return runtime, matrix, authority, version


def test_executor_retires_exact_planned_page_and_confirms_physical_bytes():
    runtime, matrix, authority, version = _resident_runtime()
    try:
        registry = TenantResourceRegistry()
        planner = ReclaimPlanner(registry, quotas={"tenant-a": 0})
        executor = TenantReclaimExecutor(registry, planner, authority)

        inventory = executor.sync_inventory()
        assert len(inventory) == 1
        page = inventory[0]
        assert page.page_version_id == version.page_version_id
        assert page.state_unknown is False
        assert page.nbytes == 16
        assert runtime.device_pool.stats().allocated_bytes == 16

        plan = planner.plan(16)
        assert plan.status == "ready"
        assert plan.selected[0].resource_id == page.resource_id

        result = executor.execute(plan)
        assert result.status == "completed"
        assert result.planned_bytes == 16
        assert result.reclaimed_bytes == 16
        assert result.failures == ()
        assert result.released_pages[0]["physical_release_confirmed"] is True
        assert runtime.device_pool.stats().allocated_bytes == 0
        assert runtime.device_residency.get_replica(version.page_version_id) is None
        assert authority.coordinator.physical.snapshot()["pools"]["hbm"]["active"] == 0
        assert registry.snapshot()["page_count"] == 0
    finally:
        runtime.delete_matrix(matrix)
        runtime.close()


def test_executor_refuses_page_that_becomes_leased_after_planning():
    runtime, matrix, authority, version = _resident_runtime()
    lease = None
    try:
        registry = TenantResourceRegistry()
        planner = ReclaimPlanner(registry, quotas={"tenant-a": 0})
        executor = TenantReclaimExecutor(registry, planner, authority)
        executor.sync_inventory()
        plan = planner.plan(16)
        assert plan.status == "ready"

        lease = runtime.device_residency.lease_page(version)
        result = executor.execute(plan)
        assert result.status == "partial_or_failed"
        assert result.reclaimed_bytes == 0
        assert result.failures
        assert runtime.device_pool.stats().allocated_bytes == 16
        assert registry.get(plan.selected[0].resource_id).protected
    finally:
        if lease is not None:
            lease.close(wait=True)
            runtime.device_residency.reap(wait=True)
        runtime.delete_matrix(matrix)
        runtime.close()


def test_executor_rejects_stale_plan_after_physical_page_was_evicted():
    runtime, matrix, authority, version = _resident_runtime()
    try:
        registry = TenantResourceRegistry()
        planner = ReclaimPlanner(registry, quotas={"tenant-a": 0})
        executor = TenantReclaimExecutor(registry, planner, authority)
        executor.sync_inventory()
        plan = planner.plan(16)
        assert plan.status == "ready"

        assert runtime.device_residency.evict(version.page_version_id)
        result = executor.execute(plan)
        assert result.status == "partial_or_failed"
        assert result.reclaimed_bytes == 0
        assert result.failures
        # Stale ownership is retained as unknown, not silently counted released.
        stale = registry.get(plan.selected[0].resource_id)
        assert stale.state_unknown is True
        assert registry.snapshot()["page_count"] == 1
        assert runtime.device_pool.stats().allocated_bytes == 0
    finally:
        runtime.delete_matrix(matrix)
        runtime.close()
