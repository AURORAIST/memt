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
    assert report["patch_invalidation_markers"] == 2
    assert report["inference_invalidation_count"] == 2
    assert report["inference_rebuild_count"] == 2
    assert report["inference_generations"] == [0, 1, 2]
    assert report["inference_rebuild_readback"] == "exact_match"
    assert report["final_shape"] == [18, 2]
    assert report["final_readback"] == "exact_match"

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
