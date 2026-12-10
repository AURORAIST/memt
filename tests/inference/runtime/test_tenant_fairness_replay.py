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


def test_serial_replay_uses_shared_runtime_and_records_actual_outcomes(tmp_path):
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
    assert summary["execution_mode"] == "serial"
    assert summary["request_count"] == 8
    assert summary["success_count"] == 8
    assert summary["failure_count"] == 0
    assert summary["borrowed_read_count"] > 0
    assert summary["borrowed_bytes_total"] > 0
    assert summary["reclaim_count"] == 1
    assert summary["reclaimed_bytes"] > 0
    assert 0 < summary["hbm_peak_utilization_ratio"] <= 1
    assert summary["admission_wait_measured"] is False
    assert summary["execution_claims"]["one_shared_runtime"] is True
    assert summary["execution_claims"]["one_shared_device_pool"] is True
    assert summary["execution_claims"]["one_shared_physical_ledger"] is True
    assert summary["execution_claims"]["cross_tenant_reads_use_borrow_lease"] is True
    assert summary["borrow_lease_snapshot"]["counts_by_state"]["returned"] == summary["borrowed_read_count"]
    outcomes = [
        json.loads(line)
        for line in (tmp_path / "results" / "outcomes.jsonl").read_text().splitlines()
    ]
    assert [row["seq"] for row in outcomes] == list(range(8))
    assert all(row["status"] == "success" for row in outcomes)
    assert all(row["bytes_served"] > 0 for row in outcomes)
    assert all(row["borrowed"] for row in outcomes)
    assert (tmp_path / "results" / "summary.json").exists()


def test_trace_keeps_unobserved_configured_tenants_in_weight_vector():
    trace = generate_tenant_workload(
        tenant_count=4, steps=16, page_count=1, access_pattern="zipf", seed=3
    )
    validate_trace(trace)
    assert trace[0]["tenant_weights"] == {
        "tenant-00": 1, "tenant-01": 1, "tenant-02": 1, "tenant-03": 1
    }
