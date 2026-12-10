"""U6.6 per-tenant quota, borrowing, wait and reclaim-damage reporting."""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def _nonnegative_int(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def jain_fairness(values: Sequence[float]) -> float | None:
    """Jain index over finite nonnegative service-satisfaction ratios."""
    normalized = tuple(float(value) for value in values)
    if not normalized:
        return None
    if any(not math.isfinite(value) or value < 0 for value in normalized):
        raise ValueError("fairness values must be finite and nonnegative")
    total = sum(normalized)
    squares = sum(value * value for value in normalized)
    if squares == 0:
        return 1.0
    return total * total / (len(normalized) * squares)


class FairnessReporter:
    """Build a reproducible report from resource and lease snapshots.

    Demand-normalized satisfaction is used for Jain's index so tenants with no
    demand do not count as unfairly underserved. Quota attainment is reported
    separately as owned bytes / quota; borrowing is visible but never changes
    physical ownership attribution.
    """

    def report(
        self,
        registry_snapshot: Mapping,
        *,
        quotas: Mapping[str, int],
        demand_bytes_by_tenant: Mapping[str, int],
        leases_snapshot: Mapping | None = None,
        wait_samples_ns_by_tenant: Mapping[str, Sequence[int]] | None = None,
        reclaimed_loss_ns_by_tenant: Mapping[str, int] | None = None,
    ) -> dict:
        if not isinstance(registry_snapshot, Mapping):
            raise TypeError("registry_snapshot must be a mapping")
        for tenant_id, value in quotas.items():
            if not isinstance(tenant_id, str) or not tenant_id:
                raise ValueError("tenant IDs must be nonempty")
            _nonnegative_int(value, "quota bytes")
        for tenant_id, value in demand_bytes_by_tenant.items():
            if not isinstance(tenant_id, str) or not tenant_id:
                raise ValueError("tenant IDs must be nonempty")
            _nonnegative_int(value, "demand bytes")

        waits = dict(wait_samples_ns_by_tenant or {})
        losses = dict(reclaimed_loss_ns_by_tenant or {})
        for tenant_id, samples in waits.items():
            if not isinstance(tenant_id, str) or not tenant_id:
                raise ValueError("wait sample tenant IDs must be nonempty")
            if not isinstance(samples, (list, tuple)):
                raise ValueError("wait samples must be a list or tuple")
            for sample in samples:
                _nonnegative_int(sample, "wait sample")
        for tenant_id, value in losses.items():
            if not isinstance(tenant_id, str) or not tenant_id:
                raise ValueError("loss tenant IDs must be nonempty")
            _nonnegative_int(value, "reclaimed loss")

        by_tenant = registry_snapshot.get("by_tenant", {})
        borrowed_in = registry_snapshot.get("borrowed_in_bytes_by_tenant", {})
        tenant_ids = sorted(
            set(quotas) | set(demand_bytes_by_tenant) | set(by_tenant)
            | set(borrowed_in) | set(waits) | set(losses)
        )
        tenants = {}
        satisfaction = []
        for tenant_id in tenant_ids:
            owned = by_tenant.get(tenant_id, {})
            quota = quotas.get(tenant_id, 0)
            owned_bytes = _nonnegative_int(
                owned.get("owned_bytes", 0), "owned bytes"
            )
            borrowed_in_bytes = _nonnegative_int(
                borrowed_in.get(tenant_id, 0), "borrowed-in bytes"
            )
            borrowed_out_bytes = _nonnegative_int(
                int(owned.get("borrowed_out_bytes", 0)), "borrowed-out bytes"
            )
            consumed = owned_bytes + borrowed_in_bytes
            demand = demand_bytes_by_tenant.get(tenant_id, 0)
            quota_attainment = (
                None if quota == 0 else min(1.0, owned_bytes / quota)
            )
            demand_satisfaction = (
                None if demand == 0 else min(1.0, consumed / demand)
            )
            if demand_satisfaction is not None:
                satisfaction.append(demand_satisfaction)
            samples = sorted(waits.get(tenant_id, ()))
            wait_p95 = (
                None if not samples
                else samples[max(0, math.ceil(0.95 * len(samples)) - 1)]
            )
            tenants[tenant_id] = {
                "quota_bytes": quota,
                "owned_bytes": owned_bytes,
                "borrowed_in_bytes": borrowed_in_bytes,
                "borrowed_out_bytes": borrowed_out_bytes,
                "consumed_bytes": consumed,
                "demand_bytes": demand,
                "quota_attainment": quota_attainment,
                "demand_satisfaction": demand_satisfaction,
                "over_quota_bytes": max(0, owned_bytes - quota),
                "idle_quota_bytes": max(0, quota - owned_bytes),
                "wait_count": len(samples),
                "wait_mean_ns": (
                    None if not samples else sum(samples) / len(samples)
                ),
                "wait_p95_ns": wait_p95,
                "reclaimed_loss_ns": losses.get(tenant_id, 0),
            }

        lease_snapshot = dict(leases_snapshot or {})
        lease_records = lease_snapshot.get("leases", {})
        return_latency_by_owner = {}
        active_lease_bytes_by_borrower = {}
        for lease in lease_records.values():
            state = lease.get("state")
            state = getattr(state, "value", state)
            owner = lease.get("owner_tenant_id")
            borrower = lease.get("borrower_tenant_id")
            nbytes = int(lease.get("nbytes", 0))
            latency = lease.get("return_latency_ns")
            if (
                latency is None
                and lease.get("revoke_requested_ns") is not None
                and lease.get("returned_ns") is not None
            ):
                latency = max(
                    0, lease["returned_ns"] - lease["revoke_requested_ns"]
                )
            if state == "returned" and latency is not None:
                return_latency_by_owner.setdefault(owner, []).append(int(latency))
            elif state != "returned" and borrower:
                active_lease_bytes_by_borrower[borrower] = (
                    active_lease_bytes_by_borrower.get(borrower, 0) + nbytes
                )
        for tenant_id, record in tenants.items():
            latencies = sorted(return_latency_by_owner.get(tenant_id, ()))
            record["borrow_return_count"] = len(latencies)
            record["borrow_return_mean_ns"] = (
                None if not latencies else sum(latencies) / len(latencies)
            )
            record["borrow_return_p95_ns"] = (
                None if not latencies
                else latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)]
            )
            record["active_lease_borrowed_bytes"] = (
                active_lease_bytes_by_borrower.get(tenant_id, 0)
            )

        return {
            "tenant_count": len(tenant_ids),
            "demanded_tenant_count": len(satisfaction),
            "jain_demand_satisfaction": jain_fairness(satisfaction),
            "total_quota_bytes": sum(quotas.values()),
            "total_owned_bytes": sum(
                item["owned_bytes"] for item in tenants.values()
            ),
            "total_borrowed_in_bytes": sum(
                item["borrowed_in_bytes"] for item in tenants.values()
            ),
            "total_borrowed_out_bytes": sum(
                item["borrowed_out_bytes"] for item in tenants.values()
            ),
            "total_demand_bytes": sum(demand_bytes_by_tenant.values()),
            "total_reclaimed_loss_ns": sum(losses.values()),
            "tenants": tenants,
            "metric_definitions": {
                "quota_attainment": "min(owned_bytes / quota_bytes, 1); null when quota is zero",
                "demand_satisfaction": "min((owned_bytes + borrowed_in_bytes) / demand_bytes, 1); null when demand is zero",
                "jain_demand_satisfaction": "Jain index over tenants with positive demand only",
                "reclaimed_loss_ns": "caller-supplied measured or modeled lost recompute time; not inferred by this reporter",
            },
        }
