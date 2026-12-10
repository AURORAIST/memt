"""Replay one deterministic matrix-page trace across equal-budget baselines.

Independent/FIFO/LRU are exact reference cache models. MemT PagedStatePool and
GMMR Runtime are measured implementations. The report marks these measurement
kinds explicitly so model CPU time is never compared with device execution time.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import subprocess
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from time import monotonic_ns, perf_counter_ns
from typing import Any

import numpy as np

from memt_stack.matrix_memory import (
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
)
from memt_stack.matrix_memory.observability.cost_model import (
    build_resource_cost_report,
)
from memt_stack.matrix_memory.observability.resource_ledger import ResourceCostLedger

ARM_NAMES = ("independent", "fifo", "lru", "memt-existing", "gmmr-managed")
HOT_PATTERN = (0, 1, 0, 2, 0, 1)


def _percentiles(values: list[int]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None}
    ordered = sorted(values)

    def at(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)

    return {"p50": at(0.50), "p95": at(0.95), "p99": at(0.99)}


def _git_sha(repository_root: Path) -> str | None:
    configured = os.environ.get("GITHUB_SHA")
    if configured:
        return configured
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value or None


def build_access_trace(
    tenants: int,
    pages_per_object: int,
    rounds: int,
    *,
    seed: int = 7,
) -> list[tuple[int, int]]:
    """Create a repeatable hot/cold trace, interleaving tenants at each phase."""
    for value, name in (
        (tenants, "tenants"),
        (pages_per_object, "pages_per_object"),
        (rounds, "rounds"),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    if pages_per_object == 1:
        pattern = (0, 0, 0)
    elif pages_per_object == 2:
        pattern = (0, 1, 0, 1)
    else:
        pattern = (*HOT_PATTERN, *range(3, pages_per_object))

    rng = random.Random(seed)
    trace = []
    for _ in range(rounds):
        for page_index in pattern:
            tenant_order = list(range(tenants))
            rng.shuffle(tenant_order)
            trace.extend((tenant, page_index) for tenant in tenant_order)
    return trace


def estimate_memt_paged_pool_bytes(
    tenants: int,
    pages_per_object: int,
    page_side: int,
    *,
    max_inflight_commits: int = 1,
    slab_bytes: int = 2 << 20,
) -> int:
    """Match PagedStatePool's preallocated page count, pitch, and address table."""
    if min(tenants, pages_per_object, page_side, max_inflight_commits, slab_bytes) < 1:
        raise ValueError("MemT pool dimensions and capacities must be positive")
    page_elements = page_side * page_side
    pitch_elements = ((page_elements * 4 + 255) // 256) * 64
    padded_page_bytes = pitch_elements * 4
    state_capacity = tenants + max_inflight_commits
    physical_page_count = (state_capacity + max_inflight_commits) * pages_per_object
    return physical_page_count * (padded_page_bytes + 8)


def _new_ledger(workload_id: str, policy: str, scheduler: str) -> ResourceCostLedger:
    return ResourceCostLedger(
        workload_id=workload_id,
        context={"policy": policy, "scheduler": scheduler},
    )


def _sample_all(
    ledger: ResourceCostLedger,
    *,
    hbm_bytes: int = 0,
    host_bytes: int = 0,
    ssd_bytes: int = 0,
    source: str,
) -> None:
    for tier, byte_count in (
        ("hbm", hbm_bytes),
        ("host", host_bytes),
        ("ssd", ssd_bytes),
    ):
        ledger.record(
            "sample",
            resource_tier=tier,
            bytes=int(byte_count),
            metadata={
                "source": source,
                "measurement": "reference_model" if source.startswith("reference") else "runner_boundary",
                "exact_at_sample": True,
            },
        )


def _write_arm_artifacts(
    output_dir: Path,
    ledger: ResourceCostLedger,
    report: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    events_path = output_dir / "resource_events.jsonl"
    cost_path = output_dir / "cost_report.json"
    ledger.write_jsonl(events_path)
    cost_report = build_resource_cost_report(ledger)
    cost_path.write_text(
        json.dumps(cost_report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report["run_id"] = ledger.run_id
    report["event_count"] = len(ledger)
    report["cost_report"] = cost_report
    report["events_path"] = str(events_path)
    report["cost_report_path"] = str(cost_path)
    return report


class _ReferenceCache:
    def __init__(
        self,
        *,
        capacity_bytes: int,
        page_bytes: int,
        policy: str,
        ledger: ResourceCostLedger,
    ):
        if policy not in ("fifo", "lru"):
            raise ValueError("reference cache policy must be fifo or lru")
        self.capacity_bytes = capacity_bytes
        self.page_bytes = page_bytes
        self.policy = policy
        self.ledger = ledger
        self.entries: OrderedDict[tuple[int, int], str] = OrderedDict()
        self.generations: dict[tuple[int, int], int] = {}
        self.resident_bytes = 0
        self.peak_resident_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.h2d_bytes = 0
        self.latencies_ns: list[int] = []

    def access(self, tenant: int, page: int) -> None:
        started = perf_counter_ns()
        key = (tenant, page)
        hit = key in self.entries
        if hit:
            self.hits += 1
            if self.policy == "lru":
                self.entries.move_to_end(key)
        else:
            self.misses += 1
            while self.resident_bytes + self.page_bytes > self.capacity_bytes:
                evicted_key, resource_id = self.entries.popitem(last=False)
                self.ledger.record(
                    "release",
                    resource_id=resource_id,
                    resource_tier="hbm",
                    bytes=self.page_bytes,
                    tenant_id=f"tenant-{evicted_key[0]:03d}",
                    page_id=str(evicted_key[1]),
                    metadata={"measurement_kind": "reference_model", "policy": self.policy},
                )
                self.resident_bytes -= self.page_bytes
                self.evictions += 1

            generation = self.generations.get(key, 0) + 1
            self.generations[key] = generation
            resource_id = (
                f"reference-{self.policy}-t{tenant}-p{page}-g{generation}"
            )
            self.ledger.record(
                "allocate",
                resource_id=resource_id,
                resource_tier="hbm",
                bytes=self.page_bytes,
                tenant_id=f"tenant-{tenant:03d}",
                page_id=str(page),
                metadata={"measurement_kind": "reference_model", "policy": self.policy},
            )
            self.ledger.record(
                "h2d",
                source_tier="host",
                destination_tier="hbm",
                bytes=self.page_bytes,
                tenant_id=f"tenant-{tenant:03d}",
                page_id=str(page),
                metadata={
                    "measurement_kind": "reference_model",
                    "byte_semantics": "page_payload",
                },
            )
            self.entries[key] = resource_id
            self.resident_bytes += self.page_bytes
            self.h2d_bytes += self.page_bytes
            self.peak_resident_bytes = max(
                self.peak_resident_bytes, self.resident_bytes
            )

        ended = perf_counter_ns()
        self.latencies_ns.append(ended - started)
        self.ledger.record(
            "metadata",
            tenant_id=f"tenant-{tenant:03d}",
            page_id=str(page),
            start_ns=started,
            end_ns=ended,
            metadata={
                "operation": "page_access",
                "timing_scope": "reference_model_cpu",
                "measurement_kind": "reference_model",
                "hit": hit,
                "policy": self.policy,
            },
        )

    def release_all(self) -> None:
        for (tenant, page), resource_id in tuple(self.entries.items()):
            self.ledger.record(
                "release",
                resource_id=resource_id,
                resource_tier="hbm",
                bytes=self.page_bytes,
                tenant_id=f"tenant-{tenant:03d}",
                page_id=str(page),
                metadata={"measurement_kind": "reference_model", "policy": self.policy},
            )
        self.entries.clear()
        self.resident_bytes = 0


def _run_reference_arm(
    arm: str,
    trace: list[tuple[int, int]],
    *,
    tenants: int,
    pool_bytes: int,
    page_bytes: int,
    workload_id: str,
    output_dir: Path,
) -> dict[str, Any]:
    policy = "lru" if arm == "independent" else arm
    ledger = _new_ledger(workload_id, arm, f"{policy}-reference")
    _sample_all(ledger, source="reference_start")

    if arm == "independent":
        per_tenant_bytes = pool_bytes // tenants
        effective_budget = per_tenant_bytes * tenants
        if per_tenant_bytes < page_bytes:
            report = {
                "status": "budget_exceeded",
                "measurement_kind": "reference_model",
                "timing_comparable": False,
                "reason": "per-tenant partition cannot hold one page",
                "budget_bytes": pool_bytes,
                "per_tenant_budget_bytes": per_tenant_bytes,
            }
            _sample_all(ledger, source="reference_end")
            return _write_arm_artifacts(output_dir, ledger, report)

        caches = [
            _ReferenceCache(
                capacity_bytes=per_tenant_bytes,
                page_bytes=page_bytes,
                policy="lru",
                ledger=ledger,
            )
            for tenant in range(tenants)
        ]
        for tenant, page in trace:
            caches[tenant].access(tenant, page)
        hits = sum(cache.hits for cache in caches)
        misses = sum(cache.misses for cache in caches)
        evictions = sum(cache.evictions for cache in caches)
        h2d_bytes = sum(cache.h2d_bytes for cache in caches)
        peak_bytes = sum(cache.peak_resident_bytes for cache in caches)
        latencies = [value for cache in caches for value in cache.latencies_ns]
        for cache in caches:
            cache.release_all()
        report = {
            "status": "passed",
            "measurement_kind": "reference_model",
            "timing_comparable": False,
            "policy": "per-tenant-lru",
            "budget_bytes": pool_bytes,
            "effective_budget_bytes": effective_budget,
            "unassigned_budget_bytes": pool_bytes - effective_budget,
            "per_tenant_budget_bytes": per_tenant_bytes,
            "access_count": len(trace),
            "hits": hits,
            "misses": misses,
            "hit_rate": hits / len(trace) if trace else 0.0,
            "evictions": evictions,
            "h2d_bytes": h2d_bytes,
            "peak_resident_bytes": peak_bytes,
            "access_latency_ns": _percentiles(latencies),
        }
    else:
        if pool_bytes < page_bytes:
            report = {
                "status": "budget_exceeded",
                "measurement_kind": "reference_model",
                "timing_comparable": False,
                "reason": "shared cache cannot hold one page",
                "budget_bytes": pool_bytes,
                "page_bytes": page_bytes,
            }
            _sample_all(ledger, source="reference_end")
            return _write_arm_artifacts(output_dir, ledger, report)
        cache = _ReferenceCache(
            capacity_bytes=pool_bytes,
            page_bytes=page_bytes,
            policy=policy,
            ledger=ledger,
        )
        for tenant, page in trace:
            cache.access(tenant, page)
        report = {
            "status": "passed",
            "measurement_kind": "reference_model",
            "timing_comparable": False,
            "policy": policy,
            "budget_bytes": pool_bytes,
            "access_count": len(trace),
            "hits": cache.hits,
            "misses": cache.misses,
            "hit_rate": cache.hits / len(trace) if trace else 0.0,
            "evictions": cache.evictions,
            "h2d_bytes": cache.h2d_bytes,
            "peak_resident_bytes": cache.peak_resident_bytes,
            "access_latency_ns": _percentiles(cache.latencies_ns),
        }
        cache.release_all()

    _sample_all(ledger, source="reference_end")
    accounting = ledger.summary()
    report["accounting_ok"] = (
        accounting["live_allocation_count"] == 0
        and accounting["current_bytes_by_tier"]["hbm"] == 0
    )
    if not report["accounting_ok"]:
        report["status"] = "failed"
    return _write_arm_artifacts(output_dir, ledger, report)


def _torch_environment(device: str):
    try:
        import torch
    except ImportError:
        return None, "PyTorch is not installed"
    if device.startswith("cuda") and not torch.cuda.is_available():
        return None, "CUDA was requested but torch.cuda.is_available() is false"
    return torch, None


def _write_memt_slot(pool, slot_id: int, tenant: int, pages: int, page_side: int, torch, device):
    values = torch.empty(
        (1, pages, page_side, page_side),
        dtype=torch.float32,
        device=device,
    )
    for page in range(pages):
        values[0, page].fill_(float(tenant * pages + page))
    pool.write_layer(slot_id, 0, values)


def _read_memt_page(pool, slot_id: int, page_index: int, expected: float, torch) -> bool:
    page = pool.page_views(0, slot_id)[page_index]
    return bool(torch.all(page == expected).item())


def _run_memt_existing(
    trace: list[tuple[int, int]],
    *,
    tenants: int,
    pages_per_object: int,
    page_side: int,
    pool_bytes: int,
    device: str,
    workload_id: str,
    output_dir: Path,
) -> dict[str, Any]:
    ledger = _new_ledger(workload_id, "memt-existing", "paged-state-pool")
    planned_bytes = estimate_memt_paged_pool_bytes(
        tenants, pages_per_object, page_side
    )
    if planned_bytes > pool_bytes:
        report = {
            "status": "budget_exceeded",
            "measurement_kind": "measured_runtime",
            "timing_comparable": True,
            "budget_bytes": pool_bytes,
            "planned_preallocation_bytes": planned_bytes,
            "reason": "MemT PagedStatePool preallocation exceeds the shared budget",
        }
        return _write_arm_artifacts(output_dir, ledger, report)

    torch, unavailable_reason = _torch_environment(device)
    if torch is None:
        report = {
            "status": "unavailable",
            "measurement_kind": "measured_runtime",
            "timing_comparable": False,
            "reason": unavailable_reason,
            "budget_bytes": pool_bytes,
            "planned_preallocation_bytes": planned_bytes,
        }
        return _write_arm_artifacts(output_dir, ledger, report)

    from memt_stack.inference.runtime.state.paged import PagedStatePool

    tier = "hbm" if device.startswith("cuda") else "host"
    torch_device = torch.device(device)
    cuda_before = (
        int(torch.cuda.memory_allocated(torch_device))
        if torch_device.type == "cuda"
        else None
    )
    pool = None
    leases = []
    latencies = []
    correct_accesses = 0
    allocation_bytes = 0
    allocation_started = monotonic_ns()
    try:
        pool = PagedStatePool(
            {0: (1, pages_per_object, page_side, page_side)},
            max_sessions_per_rank=tenants,
            max_inflight_commits_per_rank=1,
            device=torch_device,
        )
        allocation_bytes = int(pool.nbytes)
        allocation_ended = monotonic_ns()
        ledger.record(
            "allocate",
            resource_id="memt-existing-page-pool",
            resource_tier=tier,
            bytes=allocation_bytes,
            start_ns=allocation_started,
            end_ns=allocation_ended,
            metadata={
                "measurement_kind": "measured_runtime",
                "allocator": "MemT.PagedStatePool",
                "planned_preallocation_bytes": planned_bytes,
            },
        )
        if allocation_bytes > pool_bytes:
            raise MemoryError(
                f"actual MemT allocation {allocation_bytes} exceeds budget {pool_bytes}"
            )
        for tenant in range(tenants):
            lease = pool.take_slot()
            leases.append(lease)
            _write_memt_slot(
                pool, lease.slot_id, tenant, pages_per_object, page_side,
                torch, torch_device,
            )

        _sample_all(
            ledger,
            hbm_bytes=allocation_bytes if tier == "hbm" else 0,
            host_bytes=allocation_bytes if tier == "host" else 0,
            source="runner_memt_pool_allocated",
        )
        for tenant, page_index in trace:
            access_started = perf_counter_ns()
            expected = float(tenant * pages_per_object + page_index)
            valid = _read_memt_page(
                pool, leases[tenant].slot_id, page_index, expected, torch
            )
            access_ended = perf_counter_ns()
            latencies.append(access_ended - access_started)
            correct_accesses += int(valid)
            ledger.record(
                "metadata",
                tenant_id=f"tenant-{tenant:03d}",
                page_id=str(page_index),
                start_ns=access_started,
                end_ns=access_ended,
                metadata={
                    "operation": "page_access",
                    "timing_scope": (
                        "host_wall_with_device_sync"
                        if tier == "hbm"
                        else "host_wall"
                    ),
                    "measurement_kind": "measured_runtime",
                    "correct": valid,
                },
            )
            if not valid:
                raise AssertionError(
                    f"MemT page mismatch for tenant={tenant}, page={page_index}"
                )

        if tier == "hbm":
            torch.cuda.synchronize(torch_device)
        access_seconds = sum(latencies) / 1_000_000_000
        status = "passed"
        error = None
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        access_seconds = sum(latencies) / 1_000_000_000
    finally:
        cleanup_started = monotonic_ns()
        for lease in reversed(leases):
            try:
                pool.return_slot(lease)
            except Exception:
                status = "failed"
                error = error or "MemT slot cleanup failed"
        leases.clear()
        del pool
        gc.collect()
        if tier == "hbm":
            torch.cuda.synchronize(torch_device)
        cleanup_ended = monotonic_ns()
        if allocation_bytes:
            ledger.record(
                "release",
                resource_id="memt-existing-page-pool",
                resource_tier=tier,
                bytes=allocation_bytes,
                start_ns=cleanup_started,
                end_ns=cleanup_ended,
                metadata={"measurement_kind": "measured_runtime"},
            )
        _sample_all(ledger, source="runner_memt_pool_released")

    cuda_after = (
        int(torch.cuda.memory_allocated(torch_device))
        if torch_device.type == "cuda"
        else None
    )
    report = {
        "status": status,
        "measurement_kind": "measured_runtime",
        "timing_comparable": True,
        "backend": "MemT.PagedStatePool",
        "device": str(torch_device),
        "budget_bytes": pool_bytes,
        "planned_preallocation_bytes": planned_bytes,
        "preallocated_bytes": allocation_bytes,
        "cuda_memory_allocated_delta_bytes": (
            None if cuda_before is None else max(0, cuda_after - cuda_before)
        ),
        "access_count": len(trace),
        "correct_accesses": correct_accesses,
        "access_latency_ns": _percentiles(latencies),
        "access_wall_seconds": access_seconds,
        "error": error,
    }
    accounting = ledger.summary()
    report["accounting_ok"] = (
        accounting["live_allocation_count"] == 0
        and accounting["current_bytes_by_tier"][tier] == 0
    )
    if not report["accounting_ok"]:
        report["status"] = "failed"
    return _write_arm_artifacts(output_dir, ledger, report)


def _matrix_chunks(descriptor: MatrixDescriptor, tenant: int, pages: int):
    for page_index in range(pages):
        region = descriptor.page_valid_region((0, page_index))
        value = np.full(
            region.shape,
            float(tenant * pages + page_index),
            dtype=np.float32,
        )
        yield region, value


def _run_gmmr_managed(
    trace: list[tuple[int, int]],
    *,
    tenants: int,
    pages_per_object: int,
    page_side: int,
    pool_bytes: int,
    host_bytes: int,
    ssd_bytes: int,
    device: str,
    workload_id: str,
    output_dir: Path,
) -> dict[str, Any]:
    ledger = _new_ledger(workload_id, "gmmr-managed", "page-residency-lru")
    page_bytes = page_side * page_side * 4
    if device.startswith("cuda"):
        torch, unavailable_reason = _torch_environment(device)
        if torch is None:
            report = {
                "status": "unavailable",
                "measurement_kind": "measured_runtime",
                "timing_comparable": False,
                "reason": unavailable_reason,
                "budget_bytes": pool_bytes,
                "page_bytes": page_bytes,
            }
            return _write_arm_artifacts(output_dir, ledger, report)
        if page_bytes % 256:
            raise ValueError("CUDA page payload bytes must be a multiple of 256")
    if page_bytes > pool_bytes:
        report = {
            "status": "budget_exceeded",
            "measurement_kind": "measured_runtime",
            "timing_comparable": True,
            "reason": "one logical page is larger than the managed device pool",
            "budget_bytes": pool_bytes,
            "page_bytes": page_bytes,
        }
        return _write_arm_artifacts(output_dir, ledger, report)

    runtime = None
    handles = []
    latencies = []
    correct_accesses = 0
    create_started = perf_counter_ns()
    error = None
    status = "passed"
    runtime_metrics = {}
    residency_stats = {}
    ledger_errors = 0
    try:
        pageable_budget = max(2, host_bytes)
        pinned_budget = min(8 << 20, pageable_budget // 4)
        budget = ResourceBudget(
            device_bytes=pool_bytes,
            host_payload_bytes=pageable_budget,
            pinned_bytes=pinned_budget,
            storage_bytes=ssd_bytes,
        )
        runtime = Runtime.open(
            device=device,
            budget=budget,
            resource_ledger=ledger,
        )
        descriptor = MatrixDescriptor(
            dtype="float32",
            shape=(page_side, page_side * pages_per_object),
            page_shape=(page_side, page_side),
            layout=LayoutDescriptor("logical-c-order", (0, 1), 0),
        )
        for tenant in range(tenants):
            handles.append(
                runtime.create_matrix(
                    descriptor,
                    chunks=_matrix_chunks(descriptor, tenant, pages_per_object),
                )
            )
        create_ended = perf_counter_ns()
        runtime.sample_resource_usage()

        for tenant, page_index in trace:
            access_started = perf_counter_ns()
            handle = handles[tenant]
            handle.prefetch_device_page((0, page_index))
            actual = handle.read_device_page((0, page_index))
            expected = np.full(
                (page_side, page_side),
                float(tenant * pages_per_object + page_index),
                dtype=np.float32,
            )
            valid = bool(np.array_equal(actual, expected))
            access_ended = perf_counter_ns()
            latencies.append(access_ended - access_started)
            correct_accesses += int(valid)
            ledger.record(
                "metadata",
                tenant_id=f"tenant-{tenant:03d}",
                object_id=handle.object_id,
                page_id=str(page_index),
                start_ns=access_started,
                end_ns=access_ended,
                metadata={
                    "operation": "page_access",
                    "timing_scope": "host_wall_with_device_readback",
                    "measurement_kind": "measured_runtime",
                    "correct": valid,
                },
            )
            if not valid:
                raise AssertionError(
                    f"GMMR page mismatch for tenant={tenant}, page={page_index}"
                )

        runtime.sample_resource_usage()
        runtime_metrics = runtime.metrics()
        if runtime.device_residency is not None:
            residency_stats = asdict(runtime.device_residency.stats())
        ledger_errors = (
            runtime.resource_ledger_errors
            + getattr(runtime.device_pool, "resource_ledger_errors", 0)
            + getattr(runtime.host_store, "_resource_ledger_errors", 0)
            + getattr(runtime.page_store, "_resource_ledger_errors", 0)
            + getattr(runtime.disk_store, "_resource_ledger_errors", 0)
        )
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        create_ended = perf_counter_ns()
        if runtime is not None:
            try:
                runtime_metrics = runtime.metrics()
                if runtime.device_residency is not None:
                    residency_stats = asdict(runtime.device_residency.stats())
                ledger_errors = (
            runtime.resource_ledger_errors
            + getattr(runtime.device_pool, "resource_ledger_errors", 0)
            + getattr(runtime.host_store, "_resource_ledger_errors", 0)
            + getattr(runtime.page_store, "_resource_ledger_errors", 0)
            + getattr(runtime.disk_store, "_resource_ledger_errors", 0)
        )
            except Exception:
                pass
    finally:
        if runtime is not None:
            try:
                runtime.close(wait=True)
            except Exception as close_exc:
                status = "failed"
                error = error or f"RuntimeCloseError: {close_exc}"
        _sample_all(ledger, source="runner_gmmr_runtime_closed")

    report = {
        "status": status,
        "measurement_kind": "measured_runtime",
        "timing_comparable": True,
        "backend": "memt_stack.matrix_memory.Runtime",
        "device": device,
        "budget_bytes": pool_bytes,
        "host_budget_bytes": host_bytes,
        "ssd_budget_bytes": ssd_bytes,
        "page_bytes": page_bytes,
        "access_count": len(trace),
        "correct_accesses": correct_accesses,
        "create_seconds": max(0, create_ended - create_started) / 1_000_000_000,
        "access_wall_seconds": sum(latencies) / 1_000_000_000,
        "access_latency_ns": _percentiles(latencies),
        "runtime_metrics_before_close": runtime_metrics,
        "device_residency_before_close": residency_stats,
        "ledger_errors": ledger_errors,
        "error": error,
    }
    accounting = ledger.summary()
    report["accounting_ok"] = (
        accounting["live_allocation_count"] == 0
        and all(value == 0 for value in accounting["current_bytes_by_tier"].values())
        and ledger_errors == 0
    )
    if not report["accounting_ok"]:
        report["status"] = "failed"
    return _write_arm_artifacts(output_dir, ledger, report)


def _environment(device: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "device_requested": device,
    }
    torch, unavailable_reason = _torch_environment(device)
    result["torch_available"] = torch is not None
    result["torch_unavailable_reason"] = unavailable_reason
    if torch is not None:
        result["torch"] = torch.__version__
        result["cuda_available"] = bool(torch.cuda.is_available())
        if device.startswith("cuda") and torch.cuda.is_available():
            result["gpu_name"] = torch.cuda.get_device_name(torch.device(device))
    return result


def run_baseline_suite(
    output_dir: str | Path,
    *,
    tenants: int = 4,
    pages_per_object: int = 4,
    page_side: int = 8,
    pool_bytes: int = 2048,
    host_bytes: int = 64 << 20,
    ssd_bytes: int = 16 << 30,
    rounds: int = 2,
    seed: int = 7,
    device: str = "cpu",
    arms: tuple[str, ...] = ARM_NAMES,
) -> dict[str, Any]:
    """Run the same immutable page-access trace against each requested arm."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(arm not in ARM_NAMES for arm in arms):
        raise ValueError(f"arms must be selected from {ARM_NAMES}")
    if len(set(arms)) != len(arms):
        raise ValueError("baseline arms must not contain duplicates")
    if not arms:
        raise ValueError("at least one baseline arm is required")
    if min(tenants, pages_per_object, page_side, pool_bytes, host_bytes, ssd_bytes, rounds) < 1:
        raise ValueError("all sizes, counts, and budgets must be positive integers")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    page_bytes = page_side * page_side * 4
    trace = build_access_trace(
        tenants, pages_per_object, rounds, seed=seed
    )
    config = {
        "tenants": tenants,
        "pages_per_object": pages_per_object,
        "page_side": page_side,
        "page_bytes": page_bytes,
        "pool_bytes": pool_bytes,
        "host_bytes": host_bytes,
        "ssd_bytes": ssd_bytes,
        "rounds": rounds,
        "seed": seed,
        "device": device,
        "arms": list(arms),
        "workload": "interleaved_hot_cold_matrix_page_reads",
    }
    workload_id = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]
    trace_payload = "".join(
        json.dumps(
            {"tenant": tenant, "page": page},
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
        for tenant, page in trace
    )
    trace_path = output / "access_trace.jsonl"
    trace_path.write_text(trace_payload, encoding="utf-8")
    trace_sha256 = hashlib.sha256(trace_payload.encode("utf-8")).hexdigest()

    results: dict[str, Any] = {}
    for arm in arms:
        arm_dir = output / arm
        if arm in ("independent", "fifo", "lru"):
            results[arm] = _run_reference_arm(
                arm,
                trace,
                tenants=tenants,
                pool_bytes=pool_bytes,
                page_bytes=page_bytes,
                workload_id=workload_id,
                output_dir=arm_dir,
            )
        elif arm == "memt-existing":
            results[arm] = _run_memt_existing(
                trace,
                tenants=tenants,
                pages_per_object=pages_per_object,
                page_side=page_side,
                pool_bytes=pool_bytes,
                device=device,
                workload_id=workload_id,
                output_dir=arm_dir,
            )
        else:
            results[arm] = _run_gmmr_managed(
                trace,
                tenants=tenants,
                pages_per_object=pages_per_object,
                page_side=page_side,
                pool_bytes=pool_bytes,
                host_bytes=host_bytes,
                ssd_bytes=ssd_bytes,
                device=device,
                workload_id=workload_id,
                output_dir=arm_dir,
            )

    statuses = {arm: result["status"] for arm, result in results.items()}
    hard_failures = [
        arm for arm, status in statuses.items() if status == "failed"
    ]
    payload = {
        "schema_version": 1,
        "status": "failed" if hard_failures else "completed",
        "workload_id": workload_id,
        "git_sha": _git_sha(Path(__file__).resolve().parents[4]),
        "environment": _environment(device),
        "config": config,
        "trace": {
            "path": str(trace_path),
            "sha256": trace_sha256,
            "access_count": len(trace),
        },
        "arms": results,
        "arm_statuses": statuses,
        "hard_failures": hard_failures,
        "comparison_notes": [
            "All arms replay the exact same immutable tenant/page access trace.",
            "Independent, FIFO and LRU are deterministic reference cache models; their CPU simulation latency is not comparable with measured runtime latency.",
            "MemT existing path measures the current fixed-preallocation PagedStatePool; it has no page eviction or Host/SSD spill in this baseline.",
            "GMMR managed path uses the actual Runtime, DevicePool and PageResidencyManager; its CPU device mode is a BytearrayDeviceBackend smoke, not GPU evidence.",
            "The MemT and GMMR paths enforce the same configured device-pool budget. MemT preallocation that cannot fit is reported as budget_exceeded, not silently resized.",
            "This first baseline workload is read-only page residency. Transaction update, Patch invalidation and rebuild costs remain separate U5 workloads.",
        ],
    }
    summary_path = output / "baseline_summary.json"
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if hard_failures:
        raise RuntimeError(
            "baseline experiment failed: " + ", ".join(hard_failures)
        )
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--arms", default=",".join(ARM_NAMES))
    parser.add_argument("--tenants", type=int, default=4)
    parser.add_argument("--pages-per-object", type=int, default=4)
    parser.add_argument("--page-side", type=int, default=8)
    parser.add_argument("--pool-bytes", type=int, default=2048)
    parser.add_argument("--host-bytes", type=int, default=64 << 20)
    parser.add_argument("--ssd-bytes", type=int, default=16 << 30)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0"), default="cpu")
    args = parser.parse_args(argv)
    arms = tuple(value.strip() for value in args.arms.split(",") if value.strip())
    result = run_baseline_suite(
        args.output_dir,
        tenants=args.tenants,
        pages_per_object=args.pages_per_object,
        page_side=args.page_side,
        pool_bytes=args.pool_bytes,
        host_bytes=args.host_bytes,
        ssd_bytes=args.ssd_bytes,
        rounds=args.rounds,
        seed=args.seed,
        device=args.device,
        arms=arms,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "workload_id": result["workload_id"],
                "trace": result["trace"],
                "arm_statuses": result["arm_statuses"],
                "summary_path": str(args.output_dir / "baseline_summary.json"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
