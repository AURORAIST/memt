"""Explicit, non-forcing borrow leases for tenant-owned physical pages."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from uuid import uuid4

from .tenant_resources import TenantResourceRegistry


class BorrowLeaseState(StrEnum):
    ACTIVE = "active"
    REVOKE_REQUESTED = "revoke_requested"
    OVERDUE = "overdue"
    RETURNED = "returned"


@dataclass(frozen=True)
class BorrowLease:
    lease_id: str
    resource_id: str
    owner_tenant_id: str
    borrower_tenant_id: str
    nbytes: int
    created_ns: int
    expires_ns: int
    state: BorrowLeaseState = BorrowLeaseState.ACTIVE
    revoke_requested_ns: int | None = None
    returned_ns: int | None = None
    reason: str | None = None

    @property
    def return_latency_ns(self) -> int | None:
        if self.revoke_requested_ns is None or self.returned_ns is None:
            return None
        return max(0, self.returned_ns - self.revoke_requested_ns)


class BorrowLeaseManager:
    """Manage borrower identity and revocation without force-freeing resources."""

    def __init__(self, registry: TenantResourceRegistry, *, clock_ns=None):
        if not isinstance(registry, TenantResourceRegistry):
            raise TypeError("registry must be a TenantResourceRegistry")
        self.registry = registry
        self._clock_ns = clock_ns or time.monotonic_ns
        self._lock = threading.RLock()
        self._leases: dict[str, BorrowLease] = {}
        self._active_accesses: dict[str, int] = {}

    def grant(
        self,
        resource_id: str,
        borrower_tenant_id: str,
        *,
        ttl_ns: int,
        lease_id: str | None = None,
    ) -> BorrowLease:
        if not isinstance(borrower_tenant_id, str) or not borrower_tenant_id:
            raise ValueError("borrower_tenant_id must be nonempty")
        if type(ttl_ns) is not int or ttl_ns <= 0:
            raise ValueError("ttl_ns must be a positive integer")
        now = self._clock_ns()
        if type(now) is not int or now < 0:
            raise ValueError("clock_ns must return a nonnegative integer")
        identity = lease_id or f"lease-{uuid4().hex}"
        if not isinstance(identity, str) or not identity:
            raise ValueError("lease_id must be nonempty")
        with self._lock:
            if identity in self._leases:
                raise ValueError(f"lease {identity!r} already exists")
            page = self.registry.get(resource_id)
            if page.tenant_id == borrower_tenant_id:
                raise ValueError("owner cannot borrow its own resource")
            self.registry.assign_borrower(resource_id, borrower_tenant_id, identity)
            lease = BorrowLease(
                lease_id=identity,
                resource_id=resource_id,
                owner_tenant_id=page.tenant_id,
                borrower_tenant_id=borrower_tenant_id,
                nbytes=page.nbytes,
                created_ns=now,
                expires_ns=now + ttl_ns,
            )
            self._leases[identity] = lease
            return lease

    def request_owner_return(
        self, lease_id: str, *, reason: str = "owner_demand"
    ) -> BorrowLease:
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason must be nonempty")
        with self._lock:
            current = self._get(lease_id)
            if current.state == BorrowLeaseState.RETURNED:
                raise RuntimeError("returned lease cannot be revoked")
            if current.state == BorrowLeaseState.REVOKE_REQUESTED:
                return current
            updated = replace(
                current,
                state=BorrowLeaseState.REVOKE_REQUESTED,
                revoke_requested_ns=self._clock_ns(),
                reason=reason,
            )
            self._leases[lease_id] = updated
            return updated

    def mark_expired(self, *, now_ns: int | None = None) -> tuple[BorrowLease, ...]:
        now = self._clock_ns() if now_ns is None else now_ns
        if type(now) is not int or now < 0:
            raise ValueError("now_ns must be a nonnegative integer")
        expired = []
        with self._lock:
            for lease_id, current in tuple(self._leases.items()):
                if (
                    current.state == BorrowLeaseState.ACTIVE
                    and now >= current.expires_ns
                ):
                    updated = replace(
                        current,
                        state=BorrowLeaseState.OVERDUE,
                        reason="lease_expired_without_return",
                    )
                    self._leases[lease_id] = updated
                    expired.append(updated)
        return tuple(expired)

    def begin_access(
        self,
        lease_id: str,
        *,
        resource_id: str,
        owner_tenant_id: str,
        borrower_tenant_id: str,
    ) -> BorrowLease:
        """Authorize one in-flight borrower read and protect its physical page."""
        with self._lock:
            current = self._get(lease_id)
            if current.state != BorrowLeaseState.ACTIVE:
                raise RuntimeError("borrow lease is not active for new access")
            now = self._clock_ns()
            if now >= current.expires_ns:
                self._leases[lease_id] = replace(
                    current,
                    state=BorrowLeaseState.OVERDUE,
                    reason="lease_expired_without_return",
                )
                raise RuntimeError("borrow lease expired before access")
            if (
                current.resource_id != resource_id
                or current.owner_tenant_id != owner_tenant_id
                or current.borrower_tenant_id != borrower_tenant_id
            ):
                raise RuntimeError("borrow lease identity does not match resident page")
            page = self.registry.get(resource_id)
            if (
                page.tenant_id != owner_tenant_id
                or page.borrower_tenant_id != borrower_tenant_id
                or page.lease_id != lease_id
                or page.state_unknown
            ):
                raise RuntimeError("borrow lease is not bound to a known physical page")
            count = self._active_accesses.get(lease_id, 0)
            self.registry.update_state(
                resource_id, active=True, in_flight=True, state_unknown=False
            )
            self._active_accesses[lease_id] = count + 1
            return current

    def end_access(self, lease_id: str) -> None:
        """Release one borrower access only after its GMMR DeviceLease is fenced."""
        with self._lock:
            count = self._active_accesses.get(lease_id, 0)
            if count < 1:
                raise RuntimeError("borrow lease has no active access to end")
            current = self._get(lease_id)
            remaining = count - 1
            self.registry.update_state(
                current.resource_id,
                active=remaining > 0,
                in_flight=remaining > 0,
                state_unknown=False,
            )
            if remaining:
                self._active_accesses[lease_id] = remaining
            else:
                self._active_accesses.pop(lease_id, None)

    def confirm_return(
        self, lease_id: str, *, reason: str = "borrower_returned"
    ) -> BorrowLease:
        """Confirm return only after registry verifies inactive/fenced page state."""
        with self._lock:
            current = self._get(lease_id)
            if current.state == BorrowLeaseState.RETURNED:
                raise RuntimeError("lease already returned")
            if self._active_accesses.get(lease_id, 0):
                raise RuntimeError("borrow lease still has active page accesses")
            self.registry.return_borrowed(current.resource_id, lease_id)
            now = self._clock_ns()
            updated = replace(
                current,
                state=BorrowLeaseState.RETURNED,
                returned_ns=now,
                reason=(
                    current.reason
                    if current.state == BorrowLeaseState.REVOKE_REQUESTED
                    else reason
                ),
            )
            self._leases[lease_id] = updated
            return updated

    def get(self, lease_id: str) -> BorrowLease:
        with self._lock:
            return self._get(lease_id)

    def snapshot(self) -> dict:
        with self._lock:
            leases = tuple(self._leases.values())
            counts = {state.value: 0 for state in BorrowLeaseState}
            for lease in leases:
                counts[lease.state.value] += 1
            latencies = [
                lease.return_latency_ns
                for lease in leases
                if lease.return_latency_ns is not None
            ]
            return {
                "lease_count": len(leases),
                "counts_by_state": counts,
                "active_borrowed_bytes": sum(
                    lease.nbytes
                    for lease in leases
                    if lease.state != BorrowLeaseState.RETURNED
                ),
                "returned_bytes": sum(
                    lease.nbytes
                    for lease in leases
                    if lease.state == BorrowLeaseState.RETURNED
                ),
                "active_accesses_by_lease": dict(self._active_accesses),
                "return_latency_ns": latencies,
                "leases": {
                    lease.lease_id: asdict(lease)
                    for lease in sorted(leases, key=lambda item: item.lease_id)
                },
            }

    def _get(self, lease_id: str) -> BorrowLease:
        try:
            return self._leases[lease_id]
        except KeyError as exc:
            raise KeyError(f"unknown lease {lease_id!r}") from exc
