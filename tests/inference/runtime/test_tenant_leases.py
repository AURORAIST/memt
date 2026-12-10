"""U6.3 tests for non-forcing tenant borrow leases."""

import pytest

from memt_stack.inference.runtime.tenant_leases import (
    BorrowLeaseManager,
    BorrowLeaseState,
)
from memt_stack.inference.runtime.tenant_resources import (
    TenantPage,
    TenantResourceRegistry,
)


class Clock:
    def __init__(self):
        self.now = 100

    def __call__(self):
        return self.now


def _setup():
    clock = Clock()
    registry = TenantResourceRegistry(clock_ns=clock)
    registry.register(TenantPage(
        resource_id="page-1",
        tenant_id="owner",
        tier="hbm",
        nbytes=4096,
        state_unknown=False,
    ))
    return clock, registry, BorrowLeaseManager(registry, clock_ns=clock)


def test_owner_revoke_waits_for_borrower_return_and_fence():
    clock, registry, manager = _setup()
    lease = manager.grant(
        "page-1", "borrower", ttl_ns=100, lease_id="lease-1"
    )
    assert lease.state == BorrowLeaseState.ACTIVE
    assert registry.get("page-1").tenant_id == "owner"
    assert registry.get("page-1").protected

    revoke = manager.request_owner_return("lease-1")
    assert revoke.state == BorrowLeaseState.REVOKE_REQUESTED
    registry.update_state("page-1", active=True)
    with pytest.raises(RuntimeError, match="cannot return"):
        manager.confirm_return("lease-1")

    registry.update_state(
        "page-1", active=False, locked=False, in_flight=False, state_unknown=False
    )
    clock.now = 145
    returned = manager.confirm_return("lease-1")
    assert returned.state == BorrowLeaseState.RETURNED
    assert returned.return_latency_ns == 45
    assert registry.get("page-1").borrower_tenant_id is None
    assert manager.snapshot()["active_borrowed_bytes"] == 0


def test_expired_lease_becomes_overdue_but_is_never_force_freed():
    clock, registry, manager = _setup()
    manager.grant("page-1", "borrower", ttl_ns=10, lease_id="lease-2")
    clock.now = 110
    expired = manager.mark_expired()
    assert len(expired) == 1
    assert expired[0].state == BorrowLeaseState.OVERDUE
    assert registry.get("page-1").lease_id == "lease-2"
    assert registry.get("page-1").protected
    assert manager.snapshot()["active_borrowed_bytes"] == 4096


def test_lease_identity_and_ownership_are_validated():
    _clock, _registry, manager = _setup()
    with pytest.raises(ValueError, match="own resource"):
        manager.grant("page-1", "owner", ttl_ns=10)
    manager.grant("page-1", "borrower", ttl_ns=10, lease_id="lease-3")
    with pytest.raises(RuntimeError, match="already has an active borrower"):
        manager.grant("page-1", "other", ttl_ns=10)
    with pytest.raises(RuntimeError, match="already exists"):
        manager.grant("page-1", "borrower", ttl_ns=10, lease_id="lease-3")


def test_active_borrow_access_blocks_return_until_gmmr_fence_is_confirmed():
    _clock, registry, manager = _setup()
    manager.grant("page-1", "borrower", ttl_ns=100, lease_id="lease-access")
    manager.begin_access(
        "lease-access",
        resource_id="page-1",
        owner_tenant_id="owner",
        borrower_tenant_id="borrower",
    )
    assert registry.get("page-1").active
    assert registry.get("page-1").in_flight
    assert manager.snapshot()["active_accesses_by_lease"] == {"lease-access": 1}
    manager.request_owner_return("lease-access")
    with pytest.raises(RuntimeError, match="active page accesses"):
        manager.confirm_return("lease-access")

    manager.end_access("lease-access")
    assert not registry.get("page-1").active
    assert not registry.get("page-1").in_flight
    returned = manager.confirm_return("lease-access")
    assert returned.state == BorrowLeaseState.RETURNED


def test_revoked_or_expired_lease_cannot_start_new_page_access():
    clock, registry, manager = _setup()
    manager.grant("page-1", "borrower", ttl_ns=10, lease_id="lease-revoke")
    manager.request_owner_return("lease-revoke")
    with pytest.raises(RuntimeError, match="not active"):
        manager.begin_access(
            "lease-revoke",
            resource_id="page-1",
            owner_tenant_id="owner",
            borrower_tenant_id="borrower",
        )

    # Return the first lease before creating a second lease for the same page.
    manager.confirm_return("lease-revoke")
    manager.grant("page-1", "borrower", ttl_ns=10, lease_id="lease-expire")
    clock.now = 110
    with pytest.raises(RuntimeError, match="expired"):
        manager.begin_access(
            "lease-expire",
            resource_id="page-1",
            owner_tenant_id="owner",
            borrower_tenant_id="borrower",
        )
    assert manager.get("lease-expire").state == BorrowLeaseState.OVERDUE
    assert registry.get("page-1").protected
