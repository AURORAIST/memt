"""Release gate tests: synthetic reports test validation, never GPU execution."""
import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "u3_evidence", Path(__file__).resolve().parents[1] / "scripts/ci/check_u3_evidence.py",
)
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)

SHA = "test-sha"
RUN = "test-run"


def http_report(rounds=100, joint=True):
    owners = {"a1": "a", "a2": "a", "b1": "b"}
    end = dict.fromkeys((
        "memt_fair_active", "memt_fair_queued", "memt_fair_uncertain_active",
        "memt_coordinated_hbm_allocated_bytes", "memt_coordinated_prepared_writers",
        "memt_coordinated_host_actual_bytes", "memt_coordinated_ssd_actual_bytes",
        "memt_coordinated_host_committed_bytes", "memt_coordinated_ssd_committed_bytes",
        "memt_coordinated_frozen",
    ), 0)
    end["memt_coordinated_idle"] = 1
    return {
        "git_sha": SHA, "run_id": RUN, "passed": True,
        "joint_forward_required": joint,
        "abort_preserved_query_output": True,
        "online_cancel_preserved_both_tenants": True,
        "sessions": 3, "tenants": 2, "rounds": rounds,
        "rows": [dict(round=i, session=name, tenant=tenant, wall_ms=1.0, output_ids=[1])
                 for i in range(rounds) for name, tenant in owners.items()],
        "resource_samples": [dict(round=i, ssd_bytes=96, host_bytes=32,
                                  hbm_bytes=0, prepared_writers=0, uncertain_permits=0)
                             for i in range(rounds)],
        "stable_ssd_bytes": 96,
        "rebuild_commits": 3 * rounds if joint and rounds >= 100 else 0,
        "active": {"memt_ready_peak_competing_tenants": 2,
                   "memt_coordinated_batch_layers_total": int(joint)},
        "after_close": end, "latency_by_tenant": {},
    }


def write_report(tmp_path, value):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(value))
    return path


def test_extended_requires_actual_rebuild_and_constant_ssd(tmp_path):
    result = gate.http(write_report(tmp_path, http_report()), SHA, RUN, joint=True)
    assert result["extended_soak_passed"]
    assert result["rebuild_commits"] == 300


def test_bounded_http_is_not_extended_soak(tmp_path):
    result = gate.http(write_report(tmp_path, http_report(8)), SHA, RUN, joint=True)
    assert not result["extended_soak_passed"]


@pytest.mark.parametrize("mutation,message", [
    ("duplicate", "Duplicate or unexpected"),
    ("wrong_owner", "Incorrect tenant"),
    ("no_rebuild", "did not rebuild"),
    ("ssd_drift", "footprint drifted"),
    ("leak", "Round did not retire"),
    ("stale", "Stale or foreign"),
    ("no_joint", "No joint HTTP"),
    ("final_leak", "Nonzero final resource"),
    ("missing_sample", "Missing or duplicate"),
])
def test_release_gate_rejects_incomplete_evidence(tmp_path, mutation, message):
    value = http_report()
    if mutation == "duplicate":
        value["rows"][-1] = value["rows"][0]
    elif mutation == "wrong_owner":
        value["rows"][0]["tenant"] = "b"
    elif mutation == "no_rebuild":
        value["rebuild_commits"] = 0
    elif mutation == "ssd_drift":
        value["resource_samples"][-1]["ssd_bytes"] += 16
    elif mutation == "leak":
        value["resource_samples"][1]["prepared_writers"] = 1
    elif mutation == "stale":
        value["run_id"] = "old"
    elif mutation == "no_joint":
        value["active"]["memt_coordinated_batch_layers_total"] = 0
    elif mutation == "final_leak":
        value["after_close"]["memt_coordinated_ssd_actual_bytes"] = 16
    elif mutation == "missing_sample":
        value["resource_samples"].pop()
    with pytest.raises(ValueError, match=message):
        gate.http(write_report(tmp_path, value), SHA, RUN, joint=True)
