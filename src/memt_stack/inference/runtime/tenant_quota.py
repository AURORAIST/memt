"""Static weighted tenant quotas and resource-accounting views for U6."""

from __future__ import annotations

import math
from typing import Mapping


def compute_weighted_quotas(
    budget_bytes: int, weights: Mapping[str, int | float]
) -> dict[str, int]:
    """Allocate an integer byte budget by weight with deterministic remainders.

    The returned quotas sum exactly to budget_bytes. Fractional remainder ties
    are resolved by tenant_id, so the same config always produces the same map.
    """
    if type(budget_bytes) is not int or budget_bytes < 0:
        raise ValueError("budget_bytes must be a nonnegative integer")
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("weights must be a nonempty tenant-to-weight mapping")
    normalized: dict[str, float] = {}
    for tenant_id, weight in weights.items():
        if not isinstance(tenant_id, str) or not tenant_id:
            raise ValueError("tenant IDs must be nonempty strings")
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError("tenant weights must be finite positive numbers")
        normalized[tenant_id] = float(weight)

    total_weight = sum(normalized.values())
    exact = {
        tenant: budget_bytes * weight / total_weight
        for tenant, weight in normalized.items()
    }
    quotas = {tenant: math.floor(value) for tenant, value in exact.items()}
    remaining = budget_bytes - sum(quotas.values())
    order = sorted(
        normalized,
        key=lambda tenant: (-(exact[tenant] - quotas[tenant]), tenant),
    )
    for tenant in order[:remaining]:
        quotas[tenant] += 1
    return dict(sorted(quotas.items()))


def build_tenant_quota_view(
    registry_snapshot: Mapping,
    quotas: Mapping[str, int],
) -> dict[str, dict[str, int]]:
    """Join physical ownership snapshots with quota and borrowing attribution."""
    if not isinstance(registry_snapshot, Mapping):
        raise TypeError("registry_snapshot must be a mapping")
    if not isinstance(quotas, Mapping):
        raise TypeError("quotas must be a mapping")
    for tenant_id, quota in quotas.items():
        if not isinstance(tenant_id, str) or not tenant_id:
            raise ValueError("quota tenant IDs must be nonempty strings")
        if type(quota) is not int or quota < 0:
            raise ValueError("quota values must be nonnegative integers")

    by_tenant = registry_snapshot.get("by_tenant", {})
    borrowed_in = registry_snapshot.get("borrowed_in_bytes_by_tenant", {})
    tenant_ids = sorted(set(quotas) | set(by_tenant) | set(borrowed_in))
    result = {}
    for tenant_id in tenant_ids:
        owned = by_tenant.get(tenant_id, {})
        quota = quotas.get(tenant_id, 0)
        owned_bytes = int(owned.get("owned_bytes", 0))
        borrowed_in_bytes = int(borrowed_in.get(tenant_id, 0))
        result[tenant_id] = {
            "quota_bytes": quota,
            "owned_bytes": owned_bytes,
            "borrowed_in_bytes": borrowed_in_bytes,
            "consumed_bytes": owned_bytes + borrowed_in_bytes,
            "protected_bytes": int(owned.get("protected_bytes", 0)),
            "reclaimable_bytes": int(owned.get("reclaimable_bytes", 0)),
            "borrowed_out_bytes": int(owned.get("borrowed_out_bytes", 0)),
            "idle_quota_bytes": max(0, quota - owned_bytes),
            "over_quota_bytes": max(0, owned_bytes - quota),
            "borrowed_over_quota_bytes": max(
                0, owned_bytes + borrowed_in_bytes - quota
            ),
        }
    return result
