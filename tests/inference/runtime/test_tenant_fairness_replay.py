"""U6.7.2 trace validation and shared-runtime replay integration tests."""

import json

from tools.experiments.tenant_fairness_replay import run_replay, validate_trace
from tools.experiments.tenant_fairness_workloads import generate_tenant_workload


def test_replay_trace_validation_requires_explicit_owner_and_request_identity():
    trace = generate_tenant_workload(
        tenant_count=2, steps=8, page_count=4, seed=19
    )
    validate_trace(trace)
    broken = [dict(event) for event in trace]
    del broken[0]["page_owner_tenant_id"]
    try:
        validate_trace(broken)
    except ValueError as exc:
        assert "page_owner_tenant_id" in str(exc)
    else:
        raise AssertionError("trace without physical owner was accepted")


def test_drr_arrival_replay_uses_shared_runtime_and_records_actual_outcomes(tmp_path):
    trace = generate_tenant_workload(
        tenant_count=2, steps=8, page_count=4, seed=29
    )
    trace_path = tmp_path / "trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as stream:
        for event in trace:
            stream.write(json.dumps(event, sort_keys=True) + "\n")

    summary = run_replay(
        trace_path=trace_path,
        output_dir=tmp_path / "results",
        device="cpu",
        pool_bytes=1 << 16,
    )

    assert summary["status"] == "completed"
    assert summary["execution_mode"] == "concurrent_arrival_serialized_grants"
    assert summary["request_count"] == 8
    assert summary["success_count"] == 8
    assert summary["failure_count"] == 0
    assert summary["borrowed_read_count"] > 0
    assert summary["borrowed_bytes_total"] > 0
    assert summary["reclaim_count"] == 1
    assert summary["reclaimed_bytes"] > 0
    assert 0 < summary["hbm_peak_utilization_ratio"] <= 1
    assert summary["admission_wait_measured"] is True
    assert summary["execution_claims"]["concurrent_arrival_contention_measured"] is True
    assert summary["execution_claims"]["concurrent_execution_measured"] is False
    assert sum(item["count"] for item in summary["queue_wait_ns_by_tenant"].values()) == 8
    assert all(item["max_ns"] >= 0 for item in summary["queue_wait_ns_by_tenant"].values() if item["count"])
    assert summary["execution_claims"]["one_shared_runtime"] is True
    assert summary["execution_claims"]["one_shared_device_pool"] is True
    assert summary["execution_claims"]["one_shared_physical_ledger"] is True
    assert summary["execution_claims"]["cross_tenant_reads_use_borrow_lease"] is True
    assert summary["borrow_lease_snapshot"]["counts_by_state"]["returned"] == summary["borrowed_read_count"]
    outcomes = [
        json.loads(line)
        for line in (tmp_path / "results" / "outcomes.jsonl").read_text().splitlines()
    ]
    assert sorted(row["seq"] for row in outcomes) == list(range(8))
    assert all("queue_wait_ns" in row and row["queue_wait_ns"] >= 0 for row in outcomes)
    assert sorted(row["dispatch_index"] for row in outcomes) == list(range(8))
    assert all(row["queue_depth_at_selection"] == 2 for row in outcomes)
    assert all(row["eligible_tenant_count"] == 2 for row in outcomes)
    assert all(row["status"] == "success" for row in outcomes)
    assert all(row["bytes_served"] > 0 for row in outcomes)
    assert all(row["borrowed"] for row in outcomes)
    assert all(row["arrival_ns"] == (row["seq"] // 2) * 1_000_000 for row in outcomes)
    assert (tmp_path / "results" / "summary.json").exists()


def test_trace_keeps_unobserved_configured_tenants_in_weight_vector():
    trace = generate_tenant_workload(
        tenant_count=4, steps=16, page_count=1, access_pattern="zipf", seed=3
    )
    validate_trace(trace)
    assert trace[0]["tenant_weights"] == {
        "tenant-00": 1, "tenant-01": 1, "tenant-02": 1, "tenant-03": 1
    }


def test_trace_validation_requires_nonnegative_arrival_time():
    trace = generate_tenant_workload(
        tenant_count=2, steps=8, page_count=4, seed=31
    )
    trace[0]["arrival_ns"] = -1
    try:
        validate_trace(trace)
    except ValueError as exc:
        assert "arrival_ns" in str(exc)
    else:
        raise AssertionError("negative arrival timestamp was accepted")


def test_arrival_batches_are_deterministic_and_monotonic():
    first = generate_tenant_workload(
        tenant_count=4, steps=20, page_count=8, access_pattern="steady", seed=41
    )
    second = generate_tenant_workload(
        tenant_count=4, steps=20, page_count=8, access_pattern="steady", seed=41
    )
    assert [row["arrival_ns"] for row in first] == [row["arrival_ns"] for row in second]
    assert [row["arrival_ns"] for row in first] == sorted(row["arrival_ns"] for row in first)
    assert len({row["arrival_ns"] for row in first}) == 5


def test_trace_validation_requires_nondecreasing_arrival_times():
    trace = generate_tenant_workload(
        tenant_count=2, steps=8, page_count=4, seed=43
    )
    trace[3]["arrival_ns"] = 0
    try:
        validate_trace(trace)
    except ValueError as exc:
        assert "nondecreasing" in str(exc)
    else:
        raise AssertionError("out-of-order arrival timestamps were accepted")
