"""U6.7 end-to-end tenant borrowing, fairness and reclaim experiment.

This is a correctness/integration experiment, not a throughput benchmark. It
uses the real GMMR DevicePool, PageResidencyManager, ResidencyAuthority,
StateCoordinator and MemT BorrowLeaseManager. CPU is the default backend;
CUDA may be selected to validate the same control path on a real device.
"""

from __future__ import annotations

import argparse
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
from memt_stack.inference.runtime.tenant_fairness import FairnessReporter
from memt_stack.inference.runtime.tenant_leases import BorrowLeaseManager
from memt_stack.inference.runtime.tenant_quota import compute_weighted_quotas
from memt_stack.inference.runtime.tenant_reclaim import ReclaimPlanner
from memt_stack.inference.runtime.tenant_reclaim_executor import TenantReclaimExecutor
from memt_stack.inference.runtime.tenant_resources import TenantResourceRegistry
from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime


def _read(authority, runtime, tenant, version, *, operation_id):
    owner = Owner(
        tenant,
        f"session-{tenant}",
        "1",
        f"transaction-{operation_id}",
        runtime.runtime_id,
        "native-query-resident",
        f"state-{tenant}",
        f"request-{operation_id}",
    )
    operation = Operation(
        owner,
        operation_id,
        f"snapshot-{tenant}",
        version.page_version_id,
        (4, 0, 0, 0, 0, 0, 0, 0),
    )
    result = []
    started = time.perf_counter_ns()
    receipt = authority.read(
        operation,
        version,
        lambda view: result.append(
            view.detach().cpu().numpy().copy()
            if hasattr(view, "detach") else view.copy()
        ),
        revalidate=lambda candidate: candidate is operation,
    )
    elapsed = time.perf_counter_ns() - started
    if not result:
        raise RuntimeError("resident read produced no result")
    np.testing.assert_array_equal(result[0], np.arange(4, dtype=np.float32))
    if receipt.work != operation.upper:
        raise RuntimeError("resident read work receipt mismatch")
    return elapsed


def run_experiment(*, device: str = "cpu") -> dict:
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if device == "cuda":
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("CUDA experiment requires PyTorch") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available")

    page_bytes = 4 * np.dtype(np.float32).itemsize
    pool_bytes = 512  # fixed HBM budget; two 16-byte pages fit with CUDA alignment
    budget = ResourceBudget(
        device_bytes=pool_bytes,
        host_payload_bytes=16384,
        pinned_bytes=0,
        storage_bytes=4096,
    )
    runtime = Runtime.open(device=device, budget=budget)
    matrices = []
    try:
        caps = {
            "hbm": pool_bytes,
            "host": runtime.page_store.cache.capacity_bytes,
            "ssd": 4096,
        }
        quotas = (
            TenantQuota("owner-a", (("hbm", page_bytes), ("ssd", 2048))),
            TenantQuota("borrower-b", (("hbm", page_bytes), ("ssd", 2048))),
        )
        coordinator = StateCoordinator(
            caps,
            quotas,
            CostProfile("u67-borrow-reclaim", (1,) * 8),
            quantum=16,
            max_cost=4096,
        )
        runtime.configure_backing_tenants(
            {
                tenant: {tier: caps[tier] for tier in ("host", "ssd")}
                for tenant in ("owner-a", "borrower-b")
            },
            authority=coordinator.physical,
        )
        authority = ResidencyAuthority(runtime, coordinator)
        runtime.device_residency.configure_residency_authority(authority)

        descriptor = MatrixDescriptor(
            "float32",
            (4,),
            (4,),
            LayoutDescriptor("u67-one-page", (0,), 0),
        )
        owner_matrix = runtime.create_matrix(
            descriptor, np.arange(4, dtype=np.float32), tenant_id="owner-a"
        )
        borrower_matrix = runtime.create_matrix(
            descriptor, np.arange(4, dtype=np.float32), tenant_id="borrower-b"
        )
        matrices.extend((owner_matrix, borrower_matrix))

        with owner_matrix.snapshot() as owner_snapshot:
            with runtime._metadata_lock:
                owner_version = owner_matrix._resolve_page_version(
                    (0,), owner_snapshot
                )
            runtime.device_residency.prefetch(owner_version)
        with borrower_matrix.snapshot() as borrower_snapshot:
            with runtime._metadata_lock:
                borrower_version = borrower_matrix._resolve_page_version(
                    (0,), borrower_snapshot
                )
            runtime.device_residency.prefetch(borrower_version)

        registry = TenantResourceRegistry()
        quota_budget_bytes = 2 * page_bytes
        quotas_by_tenant = compute_weighted_quotas(
            quota_budget_bytes, {"owner-a": 1, "borrower-b": 1}
        )
        # The coordinator's admission reservations remain explicit per Tenant;
        # the same budget is reported as the static entitlement denominator.
        planner = ReclaimPlanner(
            registry,
            quotas={"owner-a": page_bytes, "borrower-b": page_bytes},
        )
        executor = TenantReclaimExecutor(registry, planner, authority)
        executor.sync_inventory()
        leases = BorrowLeaseManager(registry)
        authority.attach_borrow_lease_manager(leases)

        # Baseline: borrower can read its own page but cannot read owner-a's
        # page without a Lease. Record the denied request as unsatisfied demand.
        owner_read_ns = _read(
            authority, runtime, "owner-a", owner_version,
            operation_id="baseline-owner",
        )
        own_read_ns = _read(
            authority, runtime, "borrower-b", borrower_version,
            operation_id="baseline-own",
        )
        denied_without_lease = False
        denied_started = time.perf_counter_ns()
        borrower_owner = Owner(
            "borrower-b", "session-borrower-b", "1", "baseline-cross-tenant",
            runtime.runtime_id, "native-query-resident", "borrower-state",
            "baseline-request",
        )
        denied_op = Operation(
            borrower_owner,
            "baseline-cross-tenant",
            "snapshot-borrower-b",
            owner_version.page_version_id,
            (4, 0, 0, 0, 0, 0, 0, 0),
        )
        try:
            authority.read(
                denied_op,
                owner_version,
                lambda _view: None,
                revalidate=lambda candidate: candidate is denied_op,
            )
        except RuntimeError as exc:
            if "requires an active borrow lease" not in str(exc):
                raise
            denied_without_lease = True
        denied_latency_ns = time.perf_counter_ns() - denied_started
        if not denied_without_lease:
            raise RuntimeError("cross-tenant baseline unexpectedly bypassed Lease")

        demand = {"owner-a": page_bytes, "borrower-b": 2 * page_bytes}
        reporter = FairnessReporter()
        baseline_report = reporter.report(
            registry.snapshot(),
            quotas={"owner-a": page_bytes, "borrower-b": page_bytes},
            demand_bytes_by_tenant=demand,
        )

        # Lease-backed read: the borrower gets access without acquiring or
        # changing ownership of the physical PageVersion.
        inventory = executor.sync_inventory()
        owner_page = next(
            item for item in inventory
            if item.page_version_id == owner_version.page_version_id
        )
        lease = leases.grant(
            owner_page.resource_id,
            "borrower-b",
            ttl_ns=60_000_000_000,
            lease_id="u67-owner-a-to-borrower-b",
        )
        borrowed_read_ns = None
        borrowed_registry_snapshot = None
        try:
            borrower_owner = Owner(
                "borrower-b", "session-borrower-b", "1", "borrowed-cross-tenant",
                runtime.runtime_id, "native-query-resident", "borrower-state",
                "borrowed-request",
            )
            borrowed_op = Operation(
                borrower_owner,
                "borrowed-cross-tenant",
                "snapshot-borrower-b",
                owner_version.page_version_id,
                (4, 0, 0, 0, 0, 0, 0, 0),
            )
            output = []
            started = time.perf_counter_ns()
            receipt = authority.read(
                borrowed_op,
                owner_version,
                lambda view: output.append(
                    view.detach().cpu().numpy().copy()
                    if hasattr(view, "detach") else view.copy()
                ),
                revalidate=lambda candidate: candidate is borrowed_op,
                borrow_lease_id=lease.lease_id,
            )
            borrowed_read_ns = time.perf_counter_ns() - started
            np.testing.assert_array_equal(output[0], np.arange(4, dtype=np.float32))
            if receipt.work != borrowed_op.upper:
                raise RuntimeError("borrowed read work receipt mismatch")

            borrowed_registry_snapshot = registry.snapshot()
        finally:
            leases.request_owner_return(lease.lease_id, reason="owner_demand")
            leases.confirm_return(lease.lease_id)

        borrowed_report = reporter.report(
            borrowed_registry_snapshot,
            quotas={"owner-a": page_bytes, "borrower-b": page_bytes},
            demand_bytes_by_tenant=demand,
            leases_snapshot=leases.snapshot(),
        )

        # Owner demand has priority after the borrower returns the fenced page.
        planner.leases = leases.snapshot()["leases"]
        plan = planner.plan(page_bytes)
        execution = executor.execute(plan)
        if execution.status != "completed" or execution.reclaimed_bytes != page_bytes:
            raise RuntimeError("owner-demand reclaim did not confirm the exact HBM extent")

        pool_stats = runtime.device_pool.stats()
        residency_stats = runtime.device_residency.stats()
        return {
            "schema_version": 1,
            "experiment": "u6.7_borrow_revoke_reclaim",
            "status": "completed",
            "device": device,
            "measurement_kind": (
                "cpu_control_path_correctness"
                if device == "cpu"
                else "cuda_control_path_correctness_not_performance"
            ),
            "pool_bytes": pool_bytes,
            "page_bytes": page_bytes,
            "static_weight_quota_budget_bytes": quota_budget_bytes,
            "static_weight_quotas": quotas_by_tenant,
            "tenant_quotas_bytes": {
                "owner-a": page_bytes,
                "borrower-b": page_bytes,
            },
            "baseline": {
                "owner_own_page_read_ns": owner_read_ns,
                "borrower_own_page_read_ns": own_read_ns,
                "cross_tenant_read_denied_without_lease": denied_without_lease,
                "denied_request_latency_ns": denied_latency_ns,
                "baseline_report": baseline_report,
            },
            "borrowed": {
                "borrowed_read_ns": borrowed_read_ns,
                "borrowed_read_succeeded": True,
                "borrower_page_ownership_changed": False,
                "borrowed_report": borrowed_report,
                "lease_returned": True,
            },
            "owner_reclaim": execution.to_dict(),
            "physical_after_reclaim": {
                "device_pool_allocated_bytes": pool_stats.allocated_bytes,
                "resident_page_count": residency_stats.resident_pages,
                "physical_ledger_hbm_active_bytes": (
                    coordinator.physical.snapshot()["pools"]["hbm"]["active"]
                ),
            },
            "correctness": {
                "owner_page_readback": True,
                "borrower_page_readback": True,
                "cross_tenant_lease_readback": True,
                "exact_generation_retirement": True,
            },
            "limitations": [
                "This is a two-tenant control-path integration scenario, not a statistically powered fairness study.",
                "CPU timings are host-side correctness measurements, not GPU performance.",
                "CUDA mode validates the same control path but does not claim kernel throughput or GPU utilization.",
                "Host/SSD reclaim and cross-tenant writes are outside this experiment.",
            ],
        }
    finally:
        for matrix in matrices:
            runtime.delete_matrix(matrix)
        runtime.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_experiment(device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
