"""Replay tenant-tagged traces through one shared GMMR runtime and DRR queue.

Deterministic simultaneous-arrival batches contend in the real StateCoordinator.
Its single-outstanding-grant contract serializes selected reads, while queue
wait, DRR selection, and runtime outcomes are measured independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from memt_stack.inference.runtime.matrix.residency_authority import ResidencyAuthority
from memt_stack.inference.runtime.state_coordination import (
    CostProfile,
    Operation,
    Owner,
    StateCoordinator,
)
from memt_stack.inference.runtime.tenancy import TenantQuota
from memt_stack.inference.runtime.tenant_fairness import FairnessReporter, jain_fairness
from memt_stack.inference.runtime.tenant_leases import BorrowLeaseManager
from memt_stack.inference.runtime.tenant_quota import compute_weighted_quotas
from memt_stack.inference.runtime.tenant_reclaim import ReclaimPlanner
from memt_stack.inference.runtime.tenant_reclaim_executor import TenantReclaimExecutor
from memt_stack.inference.runtime.tenant_resources import TenantResourceRegistry
from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime


PAGE_SIDE = 4
PAGE_BYTES = PAGE_SIDE * np.dtype(np.float32).itemsize


def load_trace(path: Path) -> list[dict]:
    events = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}") from exc
            if not isinstance(event, dict):
                raise ValueError(f"trace event at line {line_number} must be an object")
            events.append(event)
    validate_trace(events)
    return events


def validate_trace(events: list[dict]) -> None:
    if not isinstance(events, list) or not events:
        raise ValueError("trace must contain at least one event")
    tenant_ids = set()
    page_ids = set()
    previous_arrival_ns = -1
    for seq, event in enumerate(events):
        if event.get("seq") != seq:
            raise ValueError(f"trace sequence must be contiguous; expected {seq}")
        required = ("request_id", "arrival_ns", "op", "tenant_id", "page_owner_tenant_id",
                    "page_id", "demand_bytes", "weight", "tenant_weights")
        missing = [key for key in required if key not in event]
        if missing:
            raise ValueError(f"trace event {seq} missing fields: {', '.join(missing)}")
        if event["op"] != "read":
            raise ValueError(f"unsupported operation at seq {seq}: {event['op']!r}")
        for key in ("request_id", "tenant_id", "page_owner_tenant_id"):
            if not isinstance(event[key], str) or not event[key]:
                raise ValueError(f"{key} at seq {seq} must be a nonempty string")
        for key in ("arrival_ns", "page_id", "demand_bytes", "weight"):
            if type(event[key]) is not int or event[key] < (0 if key == "page_id" else 1):
                raise ValueError(f"{key} at seq {seq} has an invalid value")
        if (not isinstance(event["tenant_weights"], dict)
                or not event["tenant_weights"]
                or any(not isinstance(key, str) or not key
                       or type(value) is not int or value < 1
                       for key, value in event["tenant_weights"].items())):
            raise ValueError(f"tenant_weights at seq {seq} must map tenant IDs to positive integers")
        if event["arrival_ns"] < previous_arrival_ns:
            raise ValueError(f"arrival_ns must be nondecreasing at seq {seq}")
        previous_arrival_ns = event["arrival_ns"]
        tenant_ids.add(event["tenant_id"])
        tenant_ids.add(event["page_owner_tenant_id"])
        page_ids.add(event["page_id"])
    if len(tenant_ids) < 2:
        raise ValueError("multi-tenant replay requires at least two tenants")
    if len({event["tenant_id"] for event in events}) < 2:
        raise ValueError("trace must contain requests from at least two tenants")
    expected_weights = events[0]["tenant_weights"]
    if not tenant_ids.issubset(set(expected_weights)) or any(
        event["tenant_weights"] != expected_weights for event in events
    ):
        raise ValueError("tenant_weights must consistently cover every requester and page owner")


def _make_read_operation(runtime, *, requester: str, owner: str,
                          version, operation_id: str, sequence: int) -> Operation:
    operation_owner = Owner(
        requester,
        f"session-{requester}",
        "1",
        f"transaction-{operation_id}",
        runtime.runtime_id,
        "native-query-resident",
        f"state-{requester}",
        f"request-{operation_id}",
    )
    return Operation(
        operation_owner,
        operation_id,
        f"snapshot-{owner}",
        version.page_version_id,
        (PAGE_SIDE, 0, 0, 0, 0, 0, 0, 0),
        sequence,
    )


def _read_page(authority, *, operation: Operation, version,
               expected: np.ndarray, borrow_lease_id: str | None = None,
               preselected: bool = False) -> int:
    observed = []
    started = time.perf_counter_ns()
    receipt = authority.read(
        operation,
        version,
        lambda view: observed.append(
            view.detach().cpu().numpy().copy()
            if hasattr(view, "detach") else view.copy()
        ),
        revalidate=lambda candidate: candidate is operation,
        borrow_lease_id=borrow_lease_id,
        preselected=preselected,
    )
    elapsed = time.perf_counter_ns() - started
    if not observed:
        raise RuntimeError("resident read returned no payload")
    np.testing.assert_array_equal(observed[0], expected)
    if receipt.work != operation.upper:
        raise RuntimeError("resident read work receipt mismatch")
    return elapsed

def run_replay(*, trace_path: Path, output_dir: Path, device: str = "cpu",
               pool_bytes: int = 1 << 20) -> dict:
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if type(pool_bytes) is not int or pool_bytes < 4096:
        raise ValueError("pool_bytes must be an integer >= 4096")
    if device == "cuda":
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("CUDA replay requires PyTorch") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available")

    events = load_trace(trace_path)
    tenants = sorted(events[0]["tenant_weights"])
    page_count = max(event["page_id"] for event in events) + 1
    weights = dict(events[0]["tenant_weights"])
    for event in events:
        if event["weight"] != weights[event["tenant_id"]]:
            raise ValueError(f"inconsistent requester weight for tenant {event['tenant_id']}")

    host_capacity = max(8 << 20, pool_bytes * 4)
    storage_capacity = max(1 << 20, pool_bytes * 4)
    caps = {"hbm": pool_bytes, "host": host_capacity, "ssd": storage_capacity}
    weighted_hbm = compute_weighted_quotas(pool_bytes, weights)
    quotas = tuple(
        TenantQuota(
            tenant,
            (("hbm", weighted_hbm[tenant]),
             ("ssd", max(1, storage_capacity // len(tenants)))),
        )
        for tenant in tenants
    )
    budget = ResourceBudget(
        device_bytes=pool_bytes,
        host_payload_bytes=host_capacity,
        pinned_bytes=0,
        storage_bytes=storage_capacity,
    )
    runtime = Runtime.open(device=device, budget=budget)
    matrices = []
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        coordinator = StateCoordinator(
            caps, quotas, CostProfile("u67-tenant-replay", (1,) * 8),
            quantum=16, max_cost=4096,
        )
        runtime.configure_backing_tenants(
            {
                tenant: {"host": host_capacity, "ssd": storage_capacity}
                for tenant in tenants
            },
            authority=coordinator.physical,
        )
        authority = ResidencyAuthority(runtime, coordinator)
        runtime.device_residency.configure_residency_authority(authority)

        versions = {}
        expected_pages = {}
        for tenant_index, tenant in enumerate(tenants):
            payload = np.concatenate([
                np.full(PAGE_SIDE, tenant_index * 10000 + page_id, dtype=np.float32)
                for page_id in range(page_count)
            ])
            descriptor = MatrixDescriptor(
                "float32",
                (page_count * PAGE_SIDE,),
                (PAGE_SIDE,),
                LayoutDescriptor("u67-tenant-replay-pages", (0,), 0),
            )
            matrix = runtime.create_matrix(descriptor, payload, tenant_id=tenant)
            matrices.append(matrix)
            with matrix.snapshot() as snapshot:
                for page_id in range(page_count):
                    with runtime._metadata_lock:
                        version = matrix._resolve_page_version((page_id,), snapshot)
                    runtime.device_residency.prefetch(version)
                    versions[(tenant, page_id)] = version
                    expected_pages[(tenant, page_id)] = np.full(
                        PAGE_SIDE, tenant_index * 10000 + page_id, dtype=np.float32
                    )
        pool_peak_allocated_bytes = runtime.device_pool.stats().allocated_bytes

        registry = TenantResourceRegistry()
        planner = ReclaimPlanner(
            registry, quotas={tenant: weighted_hbm[tenant] for tenant in tenants}
        )
        executor = TenantReclaimExecutor(registry, planner, authority)
        executor.sync_inventory()
        leases = BorrowLeaseManager(registry)
        authority.attach_borrow_lease_manager(leases)
        inventory = executor.sync_inventory()
        resources = {item.page_version_id: item for item in inventory}

        demand = {tenant: 0 for tenant in tenants}
        satisfied = {tenant: 0 for tenant in tenants}
        latencies = {tenant: [] for tenant in tenants}
        waits = {tenant: [] for tenant in tenants}
        outcomes = []
        borrow_count = 0
        reclaim_events = []
        # Trace timestamps define deterministic simultaneous-arrival batches.
        # The coordinator currently supports one outstanding grant, so grants
        # execute serially while DRR chooses among all queued eligible requests.
        pending = []
        dispatch_index = 0
        arrival_groups = {}
        for event in events:
            arrival_groups.setdefault(event["arrival_ns"], []).append(event)
        for arrival_ns in sorted(arrival_groups):
            enqueued_at = time.perf_counter_ns()
            pending.extend(
                (event, enqueued_at) for event in arrival_groups[arrival_ns]
            )
            while pending:
                pending_operations = [
                    _make_read_operation(
                        runtime,
                        requester=item[0]["tenant_id"],
                        owner=item[0]["page_owner_tenant_id"],
                        version=versions[(item[0]["page_owner_tenant_id"], item[0]["page_id"])],
                        operation_id=item[0]["request_id"],
                        sequence=item[0]["seq"],
                    )
                    for item in pending
                ]
                deficit_before_selection = dict(coordinator.deficit)
                selected = coordinator.choose(pending_operations)
                deficit_after_selection = dict(coordinator.deficit)
                if selected is None:
                    raise RuntimeError("DRR returned no selection for a nonempty queue")
                selected_index = next(
                    i for i, item in enumerate(pending)
                    if item[0]["request_id"] == selected.operation_id
                )
                event, enqueued_ns = pending.pop(selected_index)
                requester = event["tenant_id"]
                owner = event["page_owner_tenant_id"]
                page_id = event["page_id"]
                if requester not in tenants or owner not in tenants or page_id >= page_count:
                    coordinator.abandon(selected)
                    raise ValueError(f"trace event {event['seq']} references unknown tenant/page")
                demand[requester] += event["demand_bytes"] * PAGE_BYTES
                version = versions[(owner, page_id)]
                resource = resources[version.page_version_id]
                lease = None
                started = time.perf_counter_ns()
                queue_wait_ns = max(0, started - enqueued_ns)
                try:
                    if requester != owner:
                        lease = leases.grant(
                            resource.resource_id,
                            requester,
                            ttl_ns=60_000_000_000,
                            lease_id=f"u673-{event['seq']}",
                        )
                        borrow_count += 1
                    elapsed = _read_page(
                        authority,
                        operation=selected,
                        version=version,
                        expected=expected_pages[(owner, page_id)],
                        borrow_lease_id=None if lease is None else lease.lease_id,
                        preselected=True,
                    )
                    registry.mark_access(resource.resource_id)
                    satisfied[requester] += PAGE_BYTES
                    latencies[requester].append(max(0, elapsed))
                    waits[requester].append(queue_wait_ns)
                    outcomes.append({
                        "seq": event["seq"],
                        "dispatch_index": dispatch_index,
                        "queue_depth_at_selection": len(pending_operations),
                        "eligible_tenant_count": len({op.owner.tenant for op in pending_operations}),
                        "deficit_before_selection": deficit_before_selection,
                        "deficit_after_selection": deficit_after_selection,
                        "request_id": event["request_id"],
                        "tenant_id": requester,
                        "page_owner_tenant_id": owner,
                        "page_id": page_id,
                        "arrival_ns": event["arrival_ns"],
                        "queue_wait_ns": queue_wait_ns,
                        "status": "success",
                        "borrowed": lease is not None,
                        "latency_ns": elapsed,
                        "bytes_served": PAGE_BYTES,
                        "error": None,
                    })
                except Exception as exc:
                    if coordinator.snapshot()["state"] == "selected":
                        coordinator.abandon(selected)
                    elapsed = time.perf_counter_ns() - started
                    waits[requester].append(queue_wait_ns)
                    outcomes.append({
                        "seq": event["seq"],
                        "dispatch_index": dispatch_index,
                        "queue_depth_at_selection": len(pending_operations),
                        "eligible_tenant_count": len({op.owner.tenant for op in pending_operations}),
                        "deficit_before_selection": deficit_before_selection,
                        "deficit_after_selection": deficit_after_selection,
                        "request_id": event["request_id"],
                        "tenant_id": requester,
                        "page_owner_tenant_id": owner,
                        "page_id": page_id,
                        "arrival_ns": event["arrival_ns"],
                        "queue_wait_ns": queue_wait_ns,
                        "status": "failed",
                        "borrowed": lease is not None,
                        "latency_ns": elapsed,
                        "bytes_served": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                finally:
                    if lease is not None:
                        leases.request_owner_return(lease.lease_id, reason="owner_demand")
                        leases.confirm_return(lease.lease_id)
                dispatch_index += 1

        if any(row["status"] != "success" for row in outcomes):
            failed = [row for row in outcomes if row["status"] != "success"]
            raise RuntimeError(f"tenant replay had {len(failed)} failed requests: {failed[:3]}")

        # Exercise the actual minimum-damage planner and GMMR retirement path
        # after replay, using a returned-borrow page as a reclaim hint.
        leases_snapshot = leases.snapshot()
        planner.leases = leases_snapshot["leases"]
        plan = planner.plan(PAGE_BYTES, allow_in_quota=True)
        if plan.status == "ready":
            reclaim = executor.execute(plan)
            reclaim_events.append(reclaim.to_dict())
        else:
            reclaim_events.append(plan.to_dict())

        registry_snapshot = registry.snapshot()
        fairness = FairnessReporter().report(
            registry_snapshot,
            quotas={tenant: weighted_hbm[tenant] for tenant in tenants},
            demand_bytes_by_tenant=demand,
            leases_snapshot=leases_snapshot,
            wait_samples_ns_by_tenant=waits,
        )
        satisfaction = [
            (satisfied[tenant] / demand[tenant]) if demand[tenant] else 0.0
            for tenant in tenants
        ]
        pool_stats = runtime.device_pool.stats()
        physical = coordinator.physical.snapshot()
        trace_digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        latency_summary = {}
        for tenant in tenants:
            samples = sorted(latencies[tenant])
            latency_summary[tenant] = {
                "count": len(samples),
                "mean_ns": None if not samples else sum(samples) / len(samples),
                "p50_ns": None if not samples else samples[(len(samples) - 1) // 2],
                "p95_ns": None if not samples else samples[max(0, int(np.ceil(0.95 * len(samples))) - 1)],
                "max_ns": None if not samples else samples[-1],
            }
        reclaim_result = reclaim_events[0] if reclaim_events else {}
        reclaimed_bytes = int(reclaim_result.get("reclaimed_bytes", 0))
        reclaim_count = int(reclaim_result.get("released_page_count", 0))
        summary = {
            "schema_version": 1,
            "experiment": "u6.7.3_tenant_fairness_drr_arrival_replay",
            "status": "completed",
            "execution_mode": "concurrent_arrival_serialized_grants",
            "measurement_kind": (
                "cpu_shared_runtime_control_path"
                if device == "cpu"
                else "cuda_shared_runtime_control_path_not_performance"
            ),
            "device": device,
            "pool_budget_bytes": pool_bytes,
            "pool_allocated_bytes_after_reclaim": pool_stats.allocated_bytes,
            "pool_peak_allocated_bytes_observed": pool_peak_allocated_bytes,
            "hbm_peak_utilization_ratio": pool_peak_allocated_bytes / pool_bytes,
            "tenant_ids": tenants,
            "tenant_count": len(tenants),
            "page_count_per_tenant": page_count,
            "trace_path": str(trace_path),
            "trace_sha256": trace_digest,
            "request_count": len(events),
            "success_count": sum(row["status"] == "success" for row in outcomes),
            "failure_count": sum(row["status"] != "success" for row in outcomes),
            "borrowed_read_count": borrow_count,
            "borrowed_bytes_total": leases_snapshot["returned_bytes"],
            "reclaim_count": reclaim_count,
            "reclaimed_bytes": reclaimed_bytes,
            "admission_wait_measured": True,
            "admission_wait_definition": "enqueue_to_StateCoordinator_choose_selection_ns",
            "demand_bytes_by_tenant": demand,
            "satisfied_bytes_by_tenant": satisfied,
            "end_to_end_read_latency_ns_by_tenant": latency_summary,
            "queue_wait_ns_by_tenant": {
                tenant: {
                    "count": len(waits[tenant]),
                    "mean_ns": None if not waits[tenant] else sum(waits[tenant]) / len(waits[tenant]),
                    "p50_ns": None if not waits[tenant] else sorted(waits[tenant])[(len(waits[tenant]) - 1) // 2],
                    "p95_ns": None if not waits[tenant] else sorted(waits[tenant])[max(0, int(np.ceil(0.95 * len(waits[tenant]))) - 1)],
                    "max_ns": None if not waits[tenant] else max(waits[tenant]),
                } for tenant in tenants
            },
            "demand_satisfaction_by_tenant": {
                tenant: (None if demand[tenant] == 0 else satisfied[tenant] / demand[tenant])
                for tenant in tenants
            },
            "jain_demand_satisfaction": jain_fairness(satisfaction),
            "quota_bytes_by_tenant": weighted_hbm,
            "fairness_reporter_resource_snapshot": fairness,
            "borrow_lease_snapshot": leases_snapshot,
            "reclaim": reclaim_events,
            "physical_ledger_hbm": physical["pools"]["hbm"],
            "execution_claims": {
                "one_shared_runtime": True,
                "one_shared_device_pool": True,
                "one_shared_physical_ledger": True,
                "runtime_read_path": True,
                "cross_tenant_reads_use_borrow_lease": True,
                "reclaim_executor_invoked": bool(
                    reclaim_events and reclaim_events[0].get("execution_performed")
                ),
                "concurrent_arrival_contention_measured": True,
                "concurrent_execution_measured": False,
                "concurrent_fairness_measured": False,
                "gpu_throughput_measured": False,
            },
            "limitations": [
                "Deterministic simultaneous-arrival batches contend in the real DRR queue; each selected grant executes serially because StateCoordinator permits one outstanding grant.",
                "Queue wait is measured from real enqueue to grant selection; no overlapping GPU execution is claimed.",
                "CPU results are correctness measurements, not GPU performance.",
                "CUDA mode validates the same path but does not claim kernel throughput or utilization.",
            ],
        }
        with (output_dir / "outcomes.jsonl").open("w", encoding="utf-8") as stream:
            for outcome in outcomes:
                stream.write(json.dumps(outcome, sort_keys=True) + "\n")
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        for matrix in matrices:
            runtime.delete_matrix(matrix)
        runtime.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--pool-bytes", type=int, default=1 << 20)
    args = parser.parse_args(argv)
    summary = run_replay(
        trace_path=args.trace, output_dir=args.output_dir,
        device=args.device, pool_bytes=args.pool_bytes,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
