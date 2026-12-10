"""Read-only, deterministic minimum-damage reclaim planning for U6.4."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

from .tenant_quota import build_tenant_quota_view
from .tenant_resources import TenantPage, TenantResourceRegistry


@dataclass(frozen=True)
class ReclaimCandidate:
    resource_id: str
    tenant_id: str
    nbytes: int
    priority_group: int
    reason: str
    reuse_probability: float | None
    rebuild_cost_ns: int | None
    expected_loss_ns: float | None
    damage_per_byte: float | None
    last_access_ns: int


@dataclass(frozen=True)
class ReclaimPlan:
    status: str
    requested_bytes: int
    candidate_bytes: int
    planned_bytes: int
    unmet_bytes: int
    selected: tuple[ReclaimCandidate, ...]
    excluded_protected_pages: int
    excluded_protected_bytes: int

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "requested_bytes": self.requested_bytes,
            "candidate_bytes": self.candidate_bytes,
            "planned_bytes": self.planned_bytes,
            "unmet_bytes": self.unmet_bytes,
            "selected": [asdict(item) for item in self.selected],
            "excluded_protected_pages": self.excluded_protected_pages,
            "excluded_protected_bytes": self.excluded_protected_bytes,
            "execution_performed": False,
        }


class ReclaimPlanner:
    """Plan candidates only; it never calls PageManager or frees resources."""

    def __init__(
        self,
        registry: TenantResourceRegistry,
        *,
        quotas: Mapping[str, int],
        leases: Mapping[str, Mapping] | None = None,
    ):
        if not isinstance(registry, TenantResourceRegistry):
            raise TypeError("registry must be a TenantResourceRegistry")
        self.registry = registry
        self.quotas = dict(quotas)
        self.leases = dict(leases or {})
        # Reclaim candidates use returned lease history as a priority hint.
        self._returned_lease_reason = {}
        for lease in self.leases.values():
            state = lease.get("state")
            if getattr(state, "value", state) != "returned":
                continue
            resource_id = lease.get("resource_id")
            if resource_id:
                self._returned_lease_reason[resource_id] = lease.get("reason")

    def plan(
        self,
        requested_bytes: int,
        *,
        reuse_probability_by_resource: Mapping[str, float] | None = None,
        observation_window_accesses: int | None = None,
        allow_in_quota: bool = False,
    ) -> ReclaimPlan:
        if type(requested_bytes) is not int or requested_bytes <= 0:
            raise ValueError("requested_bytes must be a positive integer")
        if observation_window_accesses is not None and (
            type(observation_window_accesses) is not int
            or observation_window_accesses <= 0
        ):
            raise ValueError("observation_window_accesses must be positive or None")
        probabilities = dict(reuse_probability_by_resource or {})
        for resource_id, probability in probabilities.items():
            if (
                not isinstance(resource_id, str)
                or not resource_id
                or isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not 0 <= probability <= 1
            ):
                raise ValueError("reuse probabilities must be in [0, 1]")

        snapshot = self.registry.snapshot()
        quota_view = build_tenant_quota_view(snapshot, self.quotas)
        pages = tuple(
            TenantPage(**record)
            for record in snapshot["pages"].values()
        )
        protected = tuple(page for page in pages if page.protected)
        candidates = []
        for page in pages:
            if not page.reclaimable:
                continue
            quota = quota_view.get(page.tenant_id, {}).get("quota_bytes", 0)
            over_quota = quota_view.get(page.tenant_id, {}).get(
                "over_quota_bytes", 0
            )
            returned_reason = self._returned_lease_reason.get(page.resource_id)
            if returned_reason in {"owner_demand", "lease_expired_without_return"}:
                group, reason = 0, "returned_borrow_lease"
            elif over_quota > 0:
                group, reason = 1, "tenant_over_quota"
            elif allow_in_quota:
                group, reason = 2, "in_quota_fairness_degradation"
            else:
                continue

            probability = probabilities.get(page.resource_id)
            if probability is None and observation_window_accesses is not None:
                probability = min(
                    1.0, page.access_count / observation_window_accesses
                )
            rebuild_cost = page.rebuild_cost_ns
            if probability is None or rebuild_cost is None:
                expected_loss = None
                damage = None
            else:
                expected_loss = probability * rebuild_cost
                damage = expected_loss / page.nbytes
            candidates.append(
                ReclaimCandidate(
                    resource_id=page.resource_id,
                    tenant_id=page.tenant_id,
                    nbytes=page.nbytes,
                    priority_group=group,
                    reason=reason,
                    reuse_probability=probability,
                    rebuild_cost_ns=rebuild_cost,
                    expected_loss_ns=expected_loss,
                    damage_per_byte=damage,
                    last_access_ns=page.last_access_ns,
                )
            )

        candidates.sort(
            key=lambda item: (
                item.priority_group,
                item.damage_per_byte is None,
                item.damage_per_byte if item.damage_per_byte is not None else 0.0,
                item.last_access_ns,
                item.resource_id,
            )
        )
        candidate_bytes = sum(item.nbytes for item in candidates)
        selected = []
        planned = 0
        for item in candidates:
            if planned >= requested_bytes:
                break
            selected.append(item)
            planned += item.nbytes
        unmet = max(0, requested_bytes - planned)
        return ReclaimPlan(
            status="ready" if unmet == 0 else "insufficient_reclaimable_capacity",
            requested_bytes=requested_bytes,
            candidate_bytes=candidate_bytes,
            planned_bytes=planned,
            unmet_bytes=unmet,
            selected=tuple(selected),
            excluded_protected_pages=len(protected),
            excluded_protected_bytes=sum(page.nbytes for page in protected),
        )
