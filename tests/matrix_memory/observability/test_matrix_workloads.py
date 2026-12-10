from tools.experiments.matrix_workloads import (
    generate_matrix_workload,
    trace_sha256,
)


def test_trace_is_deterministic_and_hash_stable():
    kwargs = dict(
        initial_pages=12,
        steps=40,
        update_mode="sparse",
        access_pattern="zipf",
        seed=19,
        patch_every=10,
    )
    first = generate_matrix_workload(**kwargs)
    second = generate_matrix_workload(**kwargs)
    assert first == second
    assert trace_sha256(first) == trace_sha256(second)


def test_all_update_modes_emit_valid_page_references():
    for mode in ("fixed", "append", "resize", "sparse", "local", "full"):
        trace = generate_matrix_workload(
            initial_pages=16,
            steps=30,
            update_mode=mode,
            access_pattern="burst",
            seed=3,
        )
        assert trace
        assert [event["seq"] for event in trace] == list(range(len(trace)))
        for event in trace:
            if event["op"] in ("read", "write_page", "write_sparse"):
                assert event["page"] is not None
                assert 0 <= event["page"] < event["logical_pages_before"]


def test_patch_invalidation_precedes_generation_advance_and_rebuild():
    trace = generate_matrix_workload(
        initial_pages=8, steps=5, patch_every=2, seed=1
    )
    invalidate_index = next(
        i for i, event in enumerate(trace) if event["op"] == "patch_invalidate"
    )
    invalidate = trace[invalidate_index]
    rebuild = trace[invalidate_index + 1]
    assert rebuild["op"] == "rebuild"
    assert invalidate["generation"] == rebuild["generation"]
    assert trace[invalidate_index + 2]["generation"] == invalidate["generation"] + 1


def test_invalid_parameters_fail_fast():
    import pytest

    with pytest.raises(ValueError):
        generate_matrix_workload(initial_pages=0)
    with pytest.raises(ValueError):
        generate_matrix_workload(update_mode="unknown")
