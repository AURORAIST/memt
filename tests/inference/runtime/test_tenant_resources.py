"""U6.1 tests for physical page ownership and protection."""

import pytest

from memt_stack.inference.runtime.tenant_resources import (
    TenantPage,
    TenantResourceRegistry,
)


def _page(resource_id="hbm:page-1", **overrides):
    values = {
        "resource_id": resource_id,
        "tenant_id": "tenant-a",
        "tier": "hbm",
        "nbytes": 4096,
        "object_id": "memory-a",
        "page_id": "page-1",
        "state_unknown": False,
    }
    values.update(overrides)
    return TenantPage(**values)


def test_registry_deduplicates_physical_page_and_attributes_owner():
    registry = TenantResourceRegistry()
    registry.register(_page())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(_page())

    snapshot = registry.snapshot()
    assert snapshot["page_count"] == 1
    assert snapshot["by_tenant"]["tenant-a"]["owned_bytes"] == 4096
    assert snapshot["owned_bytes_by_tier"]["hbm"] == 4096
    assert snapshot["reclaimable_bytes_by_tier"]["hbm"] == 4096


def test_unknown_or_protected_page_is_never_reclaimable():
    registry = TenantResourceRegistry()
    registry.register(_page("unknown", state_unknown=True))
    registry.register(_page("active", active=True))
    registry.register(_page("locked", locked=True))
    registry.register(_page("in-flight", in_flight=True))

    assert registry.reclaimable() == ()
    snapshot = registry.snapshot()
    assert snapshot["protected_bytes_by_tier"]["hbm"] == 4 * 4096
    with pytest.raises(RuntimeError, match="protected"):
        registry.release_confirmed("unknown")


def test_borrowed_page_keeps_owner_and_is_protected_until_return():
    registry = TenantResourceRegistry()
    registry.register(_page())
    borrowed = registry.assign_borrower(
        "hbm:page-1", "tenant-b", "lease-1"
    )

    assert borrowed.tenant_id == "tenant-a"
    assert borrowed.borrower_tenant_id == "tenant-b"
    assert borrowed.protected
    assert registry.snapshot()["by_tenant"]["tenant-a"]["borrowed_out_bytes"] == 4096
    assert registry.snapshot()["borrowed_in_bytes_by_tenant"]["tenant-b"] == 4096
    with pytest.raises(RuntimeError, match="protected"):
        registry.release_confirmed("hbm:page-1")

    returned = registry.return_borrowed("hbm:page-1", "lease-1")
    assert returned.tenant_id == "tenant-a"
    assert returned.borrower_tenant_id is None
    assert returned.reclaimable
    with pytest.raises(RuntimeError, match="does not own"):
        registry.return_borrowed("hbm:page-1", "wrong-lease")


def test_release_requires_known_unprotected_unborrowed_page():
    registry = TenantResourceRegistry()
    registry.register(_page())
    registry.update_state("hbm:page-1", state_unknown=True)
    with pytest.raises(RuntimeError, match="protected"):
        registry.release_confirmed("hbm:page-1")
    registry.update_state("hbm:page-1", state_unknown=False)
    released = registry.release_confirmed("hbm:page-1")
    assert released.nbytes == 4096
    snapshot = registry.snapshot()
    assert snapshot["page_count"] == 0
    assert snapshot["released_bytes_by_tier"]["hbm"] == 4096


def test_access_tracking_and_invalid_resource_metadata():
    registry = TenantResourceRegistry(clock_ns=lambda: 123)
    registry.register(_page())
    accessed = registry.mark_access("hbm:page-1")
    assert accessed.last_access_ns == 123
    assert accessed.access_count == 1
    with pytest.raises(ValueError, match="positive integer"):
        _page(nbytes=0)
    with pytest.raises(ValueError, match="set together"):
        _page(borrower_tenant_id="tenant-b")


def test_resource_ledger_events_create_and_release_tenant_owned_pages():
    from memt_stack.matrix_memory.observability.resource_ledger import ResourceEvent

    registry = TenantResourceRegistry()
    allocated = ResourceEvent(
        schema_version=1,
        event_type="allocate",
        event_id="alloc-1",
        run_id="run-1",
        resource_id="physical-page-1",
        resource_tier="hbm",
        tenant_id="tenant-a",
        object_id="object-a",
        page_id="page-1",
        bytes=2048,
        start_ns=1,
        end_ns=1,
        status="completed",
        metadata={"state_unknown": False, "logical_version": 3},
    )
    page = registry.ingest_resource_event(allocated)
    assert page.tenant_id == "tenant-a"
    assert page.logical_version == 3
    assert registry.snapshot()["by_tenant"]["tenant-a"]["owned_bytes"] == 2048

    released = ResourceEvent(
        schema_version=1,
        event_type="release",
        event_id="release-1",
        run_id="run-1",
        resource_id="physical-page-1",
        resource_tier="hbm",
        tenant_id="tenant-a",
        bytes=2048,
        start_ns=2,
        end_ns=2,
        status="completed",
    )
    registry.ingest_resource_event(released)
    assert registry.snapshot()["page_count"] == 0
    assert registry.snapshot()["released_bytes_by_tier"]["hbm"] == 2048


def test_resource_event_without_tenant_identity_is_not_guessed():
    from memt_stack.matrix_memory.observability.resource_ledger import ResourceEvent

    registry = TenantResourceRegistry()
    event = ResourceEvent(
        schema_version=1,
        event_type="allocate",
        event_id="alloc-unattributed",
        run_id="run-1",
        resource_id="physical-page-1",
        resource_tier="hbm",
        bytes=1024,
        start_ns=1,
        end_ns=1,
        status="completed",
    )
    with pytest.raises(ValueError, match="tenant_id"):
        registry.ingest_resource_event(event)


def test_release_event_cannot_reassign_or_release_another_tenants_page():
    from memt_stack.matrix_memory.observability.resource_ledger import ResourceEvent

    registry = TenantResourceRegistry()
    registry.register(_page())
    forged = ResourceEvent(
        schema_version=1,
        event_type="release",
        event_id="release-wrong-owner",
        run_id="run-1",
        resource_id="hbm:page-1",
        resource_tier="hbm",
        tenant_id="tenant-b",
        bytes=4096,
        start_ns=2,
        end_ns=2,
        status="completed",
    )
    with pytest.raises(ValueError, match="does not match page ownership"):
        registry.ingest_resource_event(forged)
    assert registry.snapshot()["page_count"] == 1
