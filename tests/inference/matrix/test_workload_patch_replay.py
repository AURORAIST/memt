"""Integration tests for workload replay through inference invalidation."""

import json

from tools.experiments.matrix_workloads import write_workload
from tools.experiments.runtime_workload_replay import replay_runtime_workload


def test_workload_patch_replay_invokes_inference_invalidation_and_rebuild(tmp_path):
    trace_dir = tmp_path / "trace"
    write_workload(
        trace_dir,
        initial_pages=3,
        steps=6,
        update_mode="append",
        access_pattern="steady",
        seed=23,
        patch_every=2,
    )

    output_dir = tmp_path / "replay"
    report = replay_runtime_workload(
        trace_dir / "matrix_workload.jsonl",
        output_dir,
        page_side=2,
        device="cpu",
        device_budget_bytes=4096,
    )

    assert report["status"] == "passed"
    assert report["nvtx_requested"] is False
    assert report["nvtx_ranges_recorded"] == 0
    assert report["patch_invalidation_markers"] == 2
    assert report["inference_invalidation_count"] == 2
    assert report["inference_rebuild_count"] == 2
    assert report["inference_generations"] == [0, 1, 2]
    assert report["inference_rebuild_readback"] == "exact_match"
    assert report["final_shape"] == [18, 2]
    assert report["final_readback"] == "exact_match"
    assert report["latency_breakdown_ns"]["general_runtime_event"]["count"] == (
        report["operation_count"] - report["patch_invalidation_markers"]
    )
    assert report["latency_breakdown_ns"]["inference_invalidation"]["count"] == 2
    assert report["latency_breakdown_ns"]["inference_rebuild"]["count"] == 2
    assert report["resource_cost_report_file"] == "resource_cost_report.json"
    assert report["resource_cost_summary"]["event_count"] == report["ledger_event_count"]
    assert "u53-inference-patch-replay" in report["resource_cost_by_object"]
    assert report["resource_cost_by_object"]["u53-inference-patch-replay"][
        "event_count"
    ] > 0
    assert len(report["resource_cost_by_object"]) >= 2
    cost_report = json.loads(
        (output_dir / "resource_cost_report.json").read_text(encoding="utf-8")
    )
    assert cost_report["event_count"] == report["ledger_event_count"]
    assert "hbm" in cost_report["peak_allocated_bytes_by_tier"]

    events = [
        json.loads(line)
        for line in (output_dir / "resource_events.jsonl").read_text().splitlines()
    ]
    invalidations = [
        event for event in events
        if event["event_type"] == "invalidate"
        and event.get("object_id") == "u53-inference-patch-replay"
    ]
    rebuilds = [
        event for event in events
        if event["event_type"] == "rebuild"
        and event.get("object_id") == "u53-inference-patch-replay"
    ]
    assert len(invalidations) == 2
    assert len(rebuilds) == 2
    assert all(event["status"] == "completed" for event in invalidations + rebuilds)



def test_inference_replay_executes_each_workload_update_mode(tmp_path):
    for mode in ("fixed", "append", "resize", "sparse", "local", "full"):
        trace_dir = tmp_path / f"trace-{mode}"
        write_workload(
            trace_dir,
            initial_pages=3,
            steps=5,
            update_mode=mode,
            access_pattern="steady",
            seed=41,
            patch_every=2,
        )
        report = replay_runtime_workload(
            trace_dir / "matrix_workload.jsonl",
            tmp_path / f"replay-{mode}",
            page_side=2,
            device="cpu",
            device_budget_bytes=8192,
        )
        assert report["status"] == "passed", mode
        assert report["inference_invalidation_count"] == 2, mode
        assert report["inference_rebuild_count"] == 2, mode
        assert report["inference_generations"] == [0, 1, 2], mode
        assert report["inference_rebuild_readback"] == "exact_match", mode
        assert report["inference_final_readback"] == "exact_match", mode
        assert report["inference_read_checks"] > 0, mode
        assert report["inference_operation_count"] > 0, mode
        assert report["final_readback"] == "exact_match", mode
        assert report["latency_breakdown_ns"]["general_runtime_event"]["count"] == (
            report["operation_count"] - report["patch_invalidation_markers"]
        )
        assert report["latency_breakdown_ns"]["inference_runtime_event"]["count"] > 0
        assert report["resource_cost_summary"]["event_count"] > 0
        assert "u53-inference-patch-replay" in report["resource_cost_by_object"]
        assert (tmp_path / f"replay-{mode}" / "resource_cost_report.json").is_file()
