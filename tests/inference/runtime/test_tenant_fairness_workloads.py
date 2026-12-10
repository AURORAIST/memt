"""Deterministic U6.7 multi-tenant workload specification tests."""

import json

import pytest

from tools.experiments.tenant_fairness_workloads import (
    generate_tenant_workload,
    write_matrix,
)


def test_tenant_workload_is_deterministic_and_preserves_operation_identity():
    first = generate_tenant_workload(
        tenant_count=4, steps=128, access_pattern="zipf", seed=23
    )
    second = generate_tenant_workload(
        tenant_count=4, steps=128, access_pattern="zipf", seed=23
    )
    assert first == second
    assert [event["seq"] for event in first] == list(range(128))
    assert {event["tenant_id"] for event in first} <= {
        "tenant-00", "tenant-01", "tenant-02", "tenant-03"
    }
    assert all(event["op"] == "read" for event in first)
    assert all(event["request_id"] == f"23:{i}" for i, event in enumerate(first))
    assert all(event["page_owner_tenant_id"] == f"tenant-{(event['page_id'] + 1) % 4:02d}" for event in first)
    assert all(event["tenant_weights"] == {"tenant-00": 1, "tenant-01": 1, "tenant-02": 1, "tenant-03": 1} for event in first)


@pytest.mark.parametrize("pattern", ["steady", "burst", "zipf"])
def test_all_access_patterns_emit_valid_demand_and_phase(pattern):
    trace = generate_tenant_workload(
        tenant_count=8, steps=256, access_pattern=pattern, seed=7
    )
    assert len(trace) == 256
    assert all(event["demand_bytes"] > 0 for event in trace)
    assert all(0 <= event["page_id"] < 64 for event in trace)
    assert all(event["phase"] in {"steady", "burst"} for event in trace)


def test_matrix_manifest_records_hashes_and_no_measured_outcomes(tmp_path):
    manifest = write_matrix(
        tmp_path,
        tenant_counts=(2, 4),
        steps=32,
        patterns=("steady", "burst"),
        seed=11,
    )
    assert len(manifest["cases"]) == 4
    assert manifest["measurement_kind"] == "workload_specification"
    assert manifest["outcomes_included"] is False
    for case in manifest["cases"]:
        path = tmp_path / case["trace_file"]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == case["operation_count"] == 32
        assert [row["seq"] for row in rows] == list(range(32))
        assert len(case["trace_sha256"]) == 64
        assert all("page_owner_tenant_id" in row and "request_id" in row for row in rows)


def test_invalid_tenant_weight_vector_is_rejected():
    with pytest.raises(ValueError, match="weights"):
        generate_tenant_workload(
            tenant_count=4, weights=[1, 2], steps=8
        )
