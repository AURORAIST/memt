import pytest

from tools.experiments.matrix_workloads import write_workload
from tools.experiments.runtime_workload_replay import replay_runtime_workload


def test_runtime_replay_executes_sparse_append_resize_and_patch(tmp_path):
    pytest.importorskip("torch")
    trace_dir = tmp_path / "trace"
    write_workload(
        trace_dir,
        initial_pages=4,
        steps=12,
        update_mode="sparse",
        access_pattern="steady",
        seed=17,
        patch_every=3,
    )
    report = replay_runtime_workload(
        trace_dir / "matrix_workload.jsonl",
        tmp_path / "replay",
        page_side=4,
        device="cpu",
        device_budget_bytes=4096,
    )
    assert report["status"] == "passed"
    assert report["read_checks"] == 12
    assert report["patch_invalidation_markers"] == 3
    assert report["rebuilds"] == 3
    assert report["inference_invalidation_count"] == 3
    assert report["inference_rebuild_count"] == 3
    assert report["inference_generations"] == [0, 1, 2, 3]
    assert report["inference_rebuild_readback"] == "exact_match"
    assert report["final_readback"] == "exact_match"
    assert (tmp_path / "replay" / "resource_events.jsonl").exists()
    assert (tmp_path / "replay" / "runtime_replay_report.json").exists()


def test_runtime_replay_supports_each_update_mode(tmp_path):
    for mode in ("fixed", "append", "resize", "sparse", "local", "full"):
        trace_dir = tmp_path / mode
        write_workload(
            trace_dir,
            initial_pages=5,
            steps=8,
            update_mode=mode,
            access_pattern="burst",
            seed=5,
            patch_every=0,
        )
        report = replay_runtime_workload(
            trace_dir / "matrix_workload.jsonl",
            tmp_path / f"{mode}-replay",
            page_side=2,
            device="cpu",
            device_budget_bytes=2048,
        )
        assert report["status"] == "passed", mode
        assert report["final_readback"] == "exact_match", mode



def test_inference_patch_replay_rebuilds_after_dynamic_append(tmp_path):
    trace_dir = tmp_path / "append-patch-trace"
    write_workload(
        trace_dir,
        initial_pages=3,
        steps=6,
        update_mode="append",
        access_pattern="steady",
        seed=23,
        patch_every=2,
    )
    report = replay_runtime_workload(
        trace_dir / "matrix_workload.jsonl",
        tmp_path / "append-patch-replay",
        page_side=2,
        device="cpu",
        device_budget_bytes=4096,
    )
    assert report["inference_invalidation_count"] == 2
    assert report["inference_rebuild_count"] == 2
    assert report["inference_generations"] == [0, 1, 2]
    assert report["inference_rebuild_readback"] == "exact_match"
    assert report["final_readback"] == "exact_match"
