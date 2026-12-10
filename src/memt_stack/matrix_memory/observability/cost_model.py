"""Cost-report calculations over normalized matrix-memory resource events."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .resource_ledger import RESOURCE_TIERS, ResourceCostLedger, ResourceEvent


def _percentile(values: list[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _peak_allocated_bytes(events: tuple[ResourceEvent, ...]) -> dict[str, int]:
    current = {tier: 0 for tier in RESOURCE_TIERS}
    peak = {tier: 0 for tier in RESOURCE_TIERS}
    live: dict[tuple[str, str], int] = {}
    transitions = sorted(
        (
            event
            for event in events
            if event.event_type in {"allocate", "release"}
            and event.status in {"ok", "completed"}
        ),
        key=lambda event: (
            event.start_ns,
            0 if event.event_type == "allocate" else 1,
            event.event_id,
        ),
    )
    for event in transitions:
        tier = event.resource_tier
        key = (tier, event.resource_id)
        if event.event_type == "allocate":
            if key in live:
                raise ValueError(f"duplicate live allocation {event.resource_id!r}")
            live[key] = event.bytes
            current[tier] += event.bytes
            peak[tier] = max(peak[tier], current[tier])
        else:
            allocated = live.get(key)
            if allocated is None or allocated != event.bytes:
                raise ValueError(
                    f"unmatched or mismatched release for {event.resource_id!r}"
                )
            del live[key]
            current[tier] -= event.bytes
    return peak


def build_resource_cost_report(
    ledger: ResourceCostLedger,
    *,
    end_ns: int | None = None,
) -> dict[str, Any]:
    """Build a reproducible multidimensional cost report from one event ledger.

    This deliberately keeps exact allocation lifetimes separate from sampled
    Host/SSD occupancy and host-side CUDA submission time separate from GPU time.
    """
    if not isinstance(ledger, ResourceCostLedger):
        raise TypeError("ledger must be a ResourceCostLedger")
    events = ledger.events()
    summary = ledger.summary(end_ns=end_ns)
    counts = summary["counts_by_event_type"]
    bytes_by_type = summary["bytes_by_event_type"]
    completed_bytes = summary["completed_bytes_by_event_type"]

    durations_by_type: dict[str, list[int]] = defaultdict(list)
    durations_by_scope: dict[str, int] = defaultdict(int)
    bytes_by_tenant: dict[str, dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for event in events:
        durations_by_type[event.event_type].append(event.duration_ns)
        scope = event.metadata.get("timing_scope", "unspecified")
        durations_by_scope[str(scope)] += event.duration_ns
        tenant = event.tenant_id or "unattributed"
        bytes_by_tenant[tenant][event.event_type] += event.bytes

    successful_commits = sum(
        event.event_type == "commit" and event.status == "committed"
        for event in events
    )
    failed_commits = sum(
        event.event_type == "commit" and event.status == "failed"
        for event in events
    )
    aborts = sum(
        event.event_type == "abort" and event.status in {"aborted", "ok"}
        for event in events
    )
    failed_events = sum(event.status == "failed" for event in events)

    transfer_types = ("h2d", "d2h", "host_copy", "ssd_read", "ssd_write")
    transfer_bytes = {
        event_type: bytes_by_type.get(event_type, 0)
        for event_type in transfer_types
    }

    duration_percentiles = {
        event_type: {
            "p50": _percentile(values, 0.50),
            "p95": _percentile(values, 0.95),
            "p99": _percentile(values, 0.99),
            "count": len(values),
        }
        for event_type, values in sorted(durations_by_type.items())
    }

    kernel_host_enqueue_ns = sum(
        event.duration_ns
        for event in events
        if event.event_type == "kernel"
        and event.metadata.get("timing_scope") == "host_enqueue"
    )
    kernel_host_execution_ns = sum(
        event.duration_ns
        for event in events
        if event.event_type == "kernel"
        and event.metadata.get("timing_scope") == "host_execution"
    )
    commit_duration_ns = sum(
        event.duration_ns for event in events if event.event_type == "commit"
    )

    per_commit = None
    if successful_commits:
        per_commit = {
            "hbm_byte_seconds": (
                summary["occupancy_byte_seconds"]["hbm"] / successful_commits
            ),
            "host_sampled_byte_seconds": (
                summary["sampled_occupancy_byte_seconds"]["host"]
                / successful_commits
            ),
            "ssd_sampled_byte_seconds": (
                summary["sampled_occupancy_byte_seconds"]["ssd"]
                / successful_commits
            ),
            "h2d_bytes": transfer_bytes["h2d"] / successful_commits,
            "d2h_bytes": transfer_bytes["d2h"] / successful_commits,
            "ssd_read_bytes": transfer_bytes["ssd_read"] / successful_commits,
            "ssd_write_bytes": transfer_bytes["ssd_write"] / successful_commits,
            "commit_duration_ns": commit_duration_ns / successful_commits,
            "kernel_host_enqueue_ns": kernel_host_enqueue_ns / successful_commits,
            "kernel_host_execution_ns": kernel_host_execution_ns / successful_commits,
        }

    return {
        "report_schema_version": 1,
        "run_id": ledger.run_id,
        "event_count": len(events),
        "successful_commits": successful_commits,
        "failed_commits": failed_commits,
        "aborts": aborts,
        "failed_events": failed_events,
        "operation_counts": {
            event_type: counts.get(event_type, 0)
            for event_type in (
                "commit",
                "abort",
                "kernel",
                "invalidate",
                "rebuild",
                "transform",
            )
        },
        "bytes_by_event_type": bytes_by_type,
        "completed_bytes_by_event_type": completed_bytes,
        "transfer_bytes": transfer_bytes,
        "peak_allocated_bytes_by_tier": _peak_allocated_bytes(events),
        "sampled_peak_bytes_by_tier": {
            tier: max(
                (
                    event.bytes
                    for event in events
                    if event.event_type == "sample" and event.resource_tier == tier
                ),
                default=0,
            )
            for tier in sorted(RESOURCE_TIERS)
        },
        "occupancy_byte_seconds": summary["occupancy_byte_seconds"],
        "sampled_occupancy_byte_seconds": summary[
            "sampled_occupancy_byte_seconds"
        ],
        "duration_ns_by_event_type": summary["duration_ns_by_event_type"],
        "duration_percentiles_ns_by_event_type": duration_percentiles,
        "duration_ns_by_timing_scope": dict(sorted(durations_by_scope.items())),
        "kernel_host_enqueue_ns": kernel_host_enqueue_ns,
        "kernel_host_execution_ns": kernel_host_execution_ns,
        "cost_per_successful_commit": per_commit,
        "bytes_by_tenant": {
            tenant: dict(sorted(values.items()))
            for tenant, values in sorted(bytes_by_tenant.items())
        },
        "accounting": {
            "current_bytes_by_tier": summary["current_bytes_by_tier"],
            "live_allocation_count": summary["live_allocation_count"],
            "sample_count_by_tier": summary["sample_count_by_tier"],
            "summary_end_ns": summary["summary_end_ns"],
        },
        # U5 调度归因：来自 VABP 执行器的 native_group_report 元数据事件。
        "native_group_scheduling": summary["native_group"],
        "interpretation_notes": [
            "Exact Byte-Second occupancy is derived from allocate/release events.",
            "Host and SSD Byte-Second occupancy is a last-observation-hold estimate between explicit samples.",
            "CUDA kernel events with timing_scope=host_enqueue measure host submission, not GPU execution.",
            "SSD read/write event bytes follow the byte_semantics metadata; logical page payload and file bytes must not be conflated.",
            "Physical resource amplification is not reported until logical-live-byte events are available.",
        ],
    }
