"""Tenant-attributed registry for unique physical matrix-memory pages.

This is a MemT service-layer ownership view. It does not allocate, migrate or
release GMMR pages; callers must synchronize it with confirmed physical events.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, replace
from typing import Any


_TIERS = frozenset({"hbm", "host", "ssd"})
_RESIDENCIES = frozenset({"resident", "spilled", "staged", "unknown"})


@dataclass(frozen=True)
class TenantPage:
    resource_id: str
    tenant_id: str
    tier: str
    nbytes: int
    session_id: str | None = None
    object_id: str | None = None
    page_id: str | None = None
    page_version_id: str | None = None
    physical_generation: int | None = None
    logical_version: int | None = None
    residency: str = "resident"
    active: bool = False
    locked: bool = False
    in_flight: bool = False
    state_unknown: bool = True
    last_access_ns: int = 0
    access_count: int = 0
    rebuild_cost_ns: int | None = None
    borrower_tenant_id: str | None = None
    lease_id: str | None = None

    def __post_init__(self):
        for value, name in (
            (self.resource_id, "resource_id"),
            (self.tenant_id, "tenant_id"),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a nonempty string")
        for value, name in (
            (self.session_id, "session_id"),
            (self.object_id, "object_id"),
            (self.page_id, "page_id"),
            (self.page_version_id, "page_version_id"),
            (self.borrower_tenant_id, "borrower_tenant_id"),
            (self.lease_id, "lease_id"),
        ):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must be a nonempty string or None")
        if self.tier not in _TIERS:
            raise ValueError(f"tier must be one of {sorted(_TIERS)}")
        if type(self.nbytes) is not int or self.nbytes <= 0:
            raise ValueError("nbytes must be a positive integer")
        if self.residency not in _RESIDENCIES:
            raise ValueError(f"residency must be one of {sorted(_RESIDENCIES)}")
        if self.physical_generation is not None and (
            type(self.physical_generation) is not int or self.physical_generation < 1
        ):
            raise ValueError("physical_generation must be a positive integer or None")
        if self.logical_version is not None and (
            type(self.logical_version) is not int or self.logical_version < 0
        ):
            raise ValueError("logical_version must be a nonnegative integer or None")
        for value, name in (
            (self.active, "active"),
            (self.locked, "locked"),
            (self.in_flight, "in_flight"),
            (self.state_unknown, "state_unknown"),
        ):
            if type(value) is not bool:
                raise ValueError(f"{name} must be bool")
        for value, name in (
            (self.last_access_ns, "last_access_ns"),
            (self.access_count, "access_count"),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.rebuild_cost_ns is not None and (
            type(self.rebuild_cost_ns) is not int or self.rebuild_cost_ns < 0
        ):
            raise ValueError("rebuild_cost_ns must be nonnegative or None")
        if (self.borrower_tenant_id is None) != (self.lease_id is None):
            raise ValueError("borrower_tenant_id and lease_id must be set together")
        if self.borrower_tenant_id == self.tenant_id:
            raise ValueError("a tenant cannot borrow its own page")

    @property
    def protected(self) -> bool:
        return (
            self.active
            or self.locked
            or self.in_flight
            or self.state_unknown
            or self.lease_id is not None
        )

    @property
    def reclaimable(self) -> bool:
        return not self.protected


class TenantResourceRegistry:
    """Thread-safe, deduplicated ownership ledger keyed by physical resource ID.

    Ownership never changes when a page is borrowed. Unknown state is protected
    by default. A release is accepted only after all protection flags are clear
    and any borrower has returned the page.
    """

    def __init__(self, *, clock_ns=None):
        self._clock_ns = clock_ns or time.monotonic_ns
        self._lock = threading.RLock()
        self._pages: dict[str, TenantPage] = {}
        self._released_bytes: dict[str, int] = {"hbm": 0, "host": 0, "ssd": 0}

    def register(self, page: TenantPage) -> TenantPage:
        if not isinstance(page, TenantPage):
            raise TypeError("page must be a TenantPage")
        with self._lock:
            if page.resource_id in self._pages:
                raise ValueError(f"physical resource {page.resource_id!r} already registered")
            self._pages[page.resource_id] = page
            return page

    def get(self, resource_id: str) -> TenantPage:
        with self._lock:
            try:
                return self._pages[resource_id]
            except KeyError as exc:
                raise KeyError(f"unknown physical resource {resource_id!r}") from exc

    def update_state(
        self,
        resource_id: str,
        *,
        active: bool | None = None,
        locked: bool | None = None,
        in_flight: bool | None = None,
        state_unknown: bool | None = None,
        residency: str | None = None,
        logical_version: int | None = None,
        rebuild_cost_ns: int | None = None,
    ) -> TenantPage:
        with self._lock:
            current = self.get(resource_id)
            changes: dict[str, Any] = {}
            for name, value in (
                ("active", active),
                ("locked", locked),
                ("in_flight", in_flight),
                ("state_unknown", state_unknown),
                ("residency", residency),
                ("logical_version", logical_version),
                ("rebuild_cost_ns", rebuild_cost_ns),
            ):
                if value is not None:
                    changes[name] = value
            updated = replace(current, **changes)
            self._pages[resource_id] = updated
            return updated

    def mark_access(self, resource_id: str, *, at_ns: int | None = None) -> TenantPage:
        now = self._clock_ns() if at_ns is None else at_ns
        if type(now) is not int or now < 0:
            raise ValueError("at_ns must be a nonnegative integer")
        with self._lock:
            current = self.get(resource_id)
            updated = replace(
                current,
                last_access_ns=now,
                access_count=current.access_count + 1,
            )
            self._pages[resource_id] = updated
            return updated

    def assign_borrower(
        self, resource_id: str, borrower_tenant_id: str, lease_id: str
    ) -> TenantPage:
        with self._lock:
            current = self.get(resource_id)
            if current.protected:
                raise RuntimeError("protected or unknown page cannot be lent")
            if current.borrower_tenant_id is not None:
                raise RuntimeError("page already has an active borrower")
            updated = replace(
                current,
                borrower_tenant_id=borrower_tenant_id,
                lease_id=lease_id,
            )
            self._pages[resource_id] = updated
            return updated

    def return_borrowed(self, resource_id: str, lease_id: str) -> TenantPage:
        with self._lock:
            current = self.get(resource_id)
            if current.lease_id != lease_id:
                raise RuntimeError("lease does not own this borrowed page")
            if current.active or current.locked or current.in_flight or current.state_unknown:
                raise RuntimeError(
                    "borrowed page cannot return before use and asynchronous work are fenced"
                )
            updated = replace(
                current, borrower_tenant_id=None, lease_id=None
            )
            self._pages[resource_id] = updated
            return updated

    def release_confirmed(self, resource_id: str) -> TenantPage:
        """Forget a page only after the caller has confirmed physical release."""
        with self._lock:
            current = self.get(resource_id)
            if current.protected:
                raise RuntimeError("cannot release a protected or unknown page")
            if current.lease_id is not None:
                raise RuntimeError("borrowed page must be returned before release")
            del self._pages[resource_id]
            self._released_bytes[current.tier] += current.nbytes
            return current

    def ingest_resource_event(self, event: Any) -> TenantPage | None:
        """Apply an already-confirmed ResourceCostLedger allocation event.

        Events without tenant attribution are rejected rather than assigned to
        a guessed/default tenant. Transfer and timing events do not change page
        ownership. A release event is treated as physical-release confirmation
        only when its status is successful.
        """
        event_type = getattr(event, "event_type", None)
        status = getattr(event, "status", None)
        if status not in {"ok", "completed", "committed"}:
            return None
        resource_id = getattr(event, "resource_id", None)
        if event_type == "allocate":
            tenant_id = getattr(event, "tenant_id", None)
            tier = getattr(event, "resource_tier", None)
            nbytes = getattr(event, "bytes", None)
            if not tenant_id or not resource_id or not tier or not nbytes:
                raise ValueError(
                    "physical allocation events require resource_id, tenant_id, tier and bytes"
                )
            metadata = getattr(event, "metadata", {}) or {}
            return self.register(
                TenantPage(
                    resource_id=resource_id,
                    tenant_id=tenant_id,
                    tier=tier,
                    nbytes=nbytes,
                    session_id=getattr(event, "session_id", None),
                    object_id=getattr(event, "object_id", None),
                    page_id=getattr(event, "page_id", None),
                    logical_version=metadata.get("logical_version"),
                    residency=metadata.get("residency", "resident"),
                    active=getattr(event, "active", None) is True,
                    locked=getattr(event, "locked", None) is True,
                    in_flight=getattr(event, "in_flight", None) is True,
                    state_unknown=metadata.get("state_unknown", True),
                    rebuild_cost_ns=metadata.get("rebuild_cost_ns"),
                )
            )
        if event_type == "release":
            if not resource_id:
                raise ValueError("physical release events require resource_id")
            current = self.get(resource_id)
            if (
                getattr(event, "tenant_id", None) not in (None, current.tenant_id)
                or getattr(event, "resource_tier", None) != current.tier
                or getattr(event, "bytes", None) != current.nbytes
            ):
                raise ValueError("physical release event does not match page ownership")
            return self.release_confirmed(resource_id)
        if event_type in {"pin", "unpin"}:
            if not resource_id:
                raise ValueError(f"{event_type} events require resource_id")
            current = self.get(resource_id)
            if getattr(event, "tenant_id", None) not in (None, current.tenant_id):
                raise ValueError("page protection event has mismatched tenant owner")
            return self.update_state(
                resource_id, locked=(event_type == "pin")
            )
        return None

    def reclaimable(self, *, tenant_id: str | None = None) -> tuple[TenantPage, ...]:
        with self._lock:
            pages = (
                page for page in self._pages.values()
                if page.reclaimable
                and (tenant_id is None or page.tenant_id == tenant_id)
            )
            return tuple(sorted(pages, key=lambda page: page.resource_id))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            by_tenant: dict[str, dict[str, int]] = {}
            by_tier = {tier: 0 for tier in sorted(_TIERS)}
            protected_by_tier = {tier: 0 for tier in sorted(_TIERS)}
            reclaimable_by_tier = {tier: 0 for tier in sorted(_TIERS)}
            borrowed_by_tenant: dict[str, int] = {}
            page_count_by_tenant: dict[str, int] = {}
            for page in self._pages.values():
                record = by_tenant.setdefault(
                    page.tenant_id,
                    {
                        "owned_bytes": 0,
                        "protected_bytes": 0,
                        "reclaimable_bytes": 0,
                        "borrowed_out_bytes": 0,
                        "page_count": 0,
                    },
                )
                record["owned_bytes"] += page.nbytes
                record["page_count"] += 1
                by_tier[page.tier] += page.nbytes
                if page.protected:
                    record["protected_bytes"] += page.nbytes
                    protected_by_tier[page.tier] += page.nbytes
                else:
                    record["reclaimable_bytes"] += page.nbytes
                    reclaimable_by_tier[page.tier] += page.nbytes
                if page.borrower_tenant_id is not None:
                    record["borrowed_out_bytes"] += page.nbytes
                    borrowed_by_tenant[page.borrower_tenant_id] = (
                        borrowed_by_tenant.get(page.borrower_tenant_id, 0)
                        + page.nbytes
                    )
            return {
                "page_count": len(self._pages),
                "by_tenant": by_tenant,
                "owned_bytes_by_tier": by_tier,
                "protected_bytes_by_tier": protected_by_tier,
                "reclaimable_bytes_by_tier": reclaimable_by_tier,
                "borrowed_in_bytes_by_tenant": borrowed_by_tenant,
                "released_bytes_by_tier": dict(self._released_bytes),
                "pages": {
                    resource_id: asdict(page)
                    for resource_id, page in sorted(self._pages.items())
                },
            }
