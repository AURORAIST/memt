"""U6.5 bridge from tenant reclaim plans to confirmed GMMR page retirement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .tenant_reclaim import ReclaimPlan, ReclaimPlanner
from .tenant_resources import TenantPage, TenantResourceRegistry


@dataclass(frozen=True)
class ReclaimExecution:
    status: str
    requested_bytes: int
    planned_bytes: int
    reclaimed_bytes: int
    released_pages: tuple[dict[str, Any], ...]
    failures: tuple[dict[str, str], ...]

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "requested_bytes": self.requested_bytes,
            "planned_bytes": self.planned_bytes,
            "reclaimed_bytes": self.reclaimed_bytes,
            "released_page_count": len(self.released_pages),
            "released_pages": list(self.released_pages),
            "failures": list(self.failures),
            "execution_performed": True,
        }


class TenantReclaimExecutor:
    """Execute a read-only plan through GMMR's existing ResidencyAuthority.

    The executor never closes DeviceBuffers itself. GMMR owns PageVersion,
    DeviceLease/Fence, allocator retirement, and physical-ledger settlement.
    MemT removes its ownership row only after GMMR proves the exact extent gone.
    """

    def __init__(
        self,
        registry: TenantResourceRegistry,
        planner: ReclaimPlanner,
        authority,
    ):
        if not isinstance(registry, TenantResourceRegistry):
            raise TypeError("registry must be a TenantResourceRegistry")
        if not isinstance(planner, ReclaimPlanner):
            raise TypeError("planner must be a ReclaimPlanner")
        if planner.registry is not registry:
            raise ValueError("planner and executor must share one resource registry")
        if not callable(getattr(authority, "resident_inventory", None)) or not callable(
            getattr(authority, "reclaim_selected", None)
        ):
            raise TypeError("authority must expose GMMR resident inventory and retirement")
        attached_leases = getattr(authority, "_borrow_lease_manager", None)
        if attached_leases is not None and attached_leases.registry is not registry:
            raise ValueError("borrow lease manager and executor must share one resource registry")
        self.registry = registry
        self.planner = planner
        self.authority = authority

    def sync_inventory(self) -> tuple[TenantPage, ...]:
        """Import exact, quiescent GMMR resident identities into MemT's registry."""
        inventory = self.authority.resident_inventory()
        seen = set()
        synchronized = []
        for item in inventory:
            resource_id = item["resource_id"]
            seen.add(resource_id)
            try:
                current = self.registry.get(resource_id)
            except KeyError:
                current = self.registry.register(
                    TenantPage(
                        resource_id=resource_id,
                        tenant_id=item["tenant_id"],
                        tier=item["tier"],
                        nbytes=item["nbytes"],
                        page_id=item["page_version_id"],
                        page_version_id=item["page_version_id"],
                        physical_generation=item["generation"],
                        residency="resident",
                        active=item["active"],
                        locked=item["locked"],
                        in_flight=item["in_flight"],
                        state_unknown=item["state_unknown"],
                        last_access_ns=item["last_access_ns"],
                        access_count=item["access_count"],
                        rebuild_cost_ns=item["rebuild_cost_ns"],
                    )
                )
            else:
                if (
                    current.tenant_id != item["tenant_id"]
                    or current.tier != item["tier"]
                    or current.nbytes != item["nbytes"]
                    or current.page_version_id != item["page_version_id"]
                    or current.physical_generation != item["generation"]
                ):
                    raise RuntimeError(
                        f"tenant resource identity conflicts with GMMR: {resource_id}"
                    )
                if current.lease_id is not None:
                    # A MemT borrow lease is not yet a GMMR execution lease.
                    # Keep it protected; U6.5 must not silently revoke it.
                    locked = True
                else:
                    locked = item["locked"]
                current = self.registry.update_state(
                    resource_id,
                    active=item["active"],
                    locked=locked,
                    in_flight=item["in_flight"],
                    state_unknown=item["state_unknown"],
                    residency="resident",
                )
            synchronized.append(current)

        # A previously-known page absent from the authoritative inventory is
        # not silently deleted. It is fenced as unknown until a confirmed
        # release event or a prior executor result removes it.
        for resource_id, record in self.registry.snapshot()["pages"].items():
            if record["tier"] == "hbm" and resource_id not in seen:
                try:
                    self.registry.update_state(
                        resource_id, state_unknown=True, residency="unknown"
                    )
                except KeyError:
                    pass
        return tuple(synchronized)

    def execute(self, plan: ReclaimPlan) -> ReclaimExecution:
        if not isinstance(plan, ReclaimPlan):
            raise TypeError("plan must be a ReclaimPlan")
        if plan.status != "ready":
            raise ValueError("only a complete ready reclaim plan can be executed")

        self.sync_inventory()
        planned_bytes = sum(item.nbytes for item in plan.selected)
        reclaimed_bytes = 0
        released = []
        failures = []

        for candidate in plan.selected:
            try:
                page = self.registry.get(candidate.resource_id)
                if (
                    page.tenant_id != candidate.tenant_id
                    or page.nbytes != candidate.nbytes
                    or page.tier != "hbm"
                    or page.page_version_id is None
                    or page.physical_generation is None
                ):
                    raise RuntimeError("planner candidate no longer matches registered Page")
                if page.protected or page.borrower_tenant_id is not None:
                    raise RuntimeError("planner candidate became protected or borrowed")

                receipt = self.authority.reclaim_selected(
                    page.page_version_id,
                    resource_id=page.resource_id,
                    tenant_id=page.tenant_id,
                    generation=page.physical_generation,
                )
                if (
                    receipt.get("physical_release_confirmed") is not True
                    or receipt.get("resource_id") != page.resource_id
                    or receipt.get("nbytes") != page.nbytes
                ):
                    raise RuntimeError("GMMR retirement receipt identity mismatch")

                # This is deliberately after GMMR's confirmed allocator + ledger
                # retirement. A failure here is surfaced rather than counted.
                self.registry.release_confirmed(page.resource_id)
                reclaimed_bytes += page.nbytes
                released.append(receipt)
            except Exception as exc:
                failures.append({
                    "resource_id": candidate.resource_id,
                    "error": f"{type(exc).__name__}: {exc}",
                })

        status = (
            "completed"
            if not failures and reclaimed_bytes == plan.planned_bytes
            else "partial_or_failed"
        )
        return ReclaimExecution(
            status=status,
            requested_bytes=plan.requested_bytes,
            planned_bytes=planned_bytes,
            reclaimed_bytes=reclaimed_bytes,
            released_pages=tuple(released),
            failures=tuple(failures),
        )
