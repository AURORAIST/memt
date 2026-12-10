"""Deployment boundary for the opt-in serial coordinated state provider."""

from types import SimpleNamespace

import pytest

from memt_stack.inference.runtime.config import RuntimeConfig
from memt_stack.inference.runtime.residency.config import validate_residency_server
from memt_stack.inference.runtime.server.factory import create_state_runtime
from memt_stack.inference.runtime.server.hooks import calculate_budget


def configuration(**overrides):
    values = dict(
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=1,
        coordinated_hbm_bytes=4096,
        coordinated_host_bytes=16384,
        coordinated_ssd_bytes=4096,
        tenant_budget_bytes=4096,
        tenants=(("a", 1024, 0, None), ("b", 1024, 0, None)),
        tenant_sessions=(("alice", "a"), ("bob", "b")),
        tenant_default_id="a",
    )
    values.update(overrides)
    return RuntimeConfig(**values)


def test_coordinated_deployment_reserves_actual_hbm_not_dense_state():
    c = configuration()
    result = calculate_budget(
        free_gib=2, pre_model_load_gib=2, mem_fraction_static=0.8, session_bytes=65536, config=c
    )
    assert result.pool_bytes == c.coordinated_hbm_bytes
    with pytest.raises(ValueError, match="all three budgets"):
        configuration(coordinated_ssd_bytes=0)
    with pytest.raises(ValueError, match="owns all state storage"):
        configuration(state_layout="contiguous")


def test_coordinated_server_requires_serial_eager(monkeypatch):
    for name in ("MEMORY_DECODE_GRAPH", "NATIVE_RADIX_CACHE", "QUERY_CHUNKS"):
        monkeypatch.setenv("MEMT_EXPERIMENT_" + name, "0")
    args = SimpleNamespace(
        tp_size=1,
        dp_size=1,
        ep_size=1,
        pp_size=1,
        nnodes=1,
        max_running_requests=1,
        disable_overlap_schedule=True,
        disable_radix_cache=True,
        cuda_graph_config={phase: {"backend": "disabled"} for phase in ("prefill", "decode")},
    )
    validate_residency_server(args, configuration())
    args.max_running_requests = 2
    with pytest.raises(ValueError, match="one running request"):
        validate_residency_server(args, configuration())
    validate_residency_server(args, configuration(coordinated_max_running_requests=2))
    args.max_running_requests = 3
    with pytest.raises(ValueError, match="explicit limit"):
        validate_residency_server(args, configuration(coordinated_max_running_requests=2))
    with pytest.raises(ValueError, match="logical session capacity"):
        configuration(coordinated_max_running_requests=3)


def test_factory_owns_real_cuda_state_and_shared_backing():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires real CUDA")
    runtime = create_state_runtime({0: (1, 1, 2, 2)}, configuration(), "cuda:0")
    sessions = runtime.worker_sessions
    try:
        assert runtime.coordinated_native and runtime.pool.external_storage
        assert runtime.tenancy is None
        for name, tenant in (("alice", "a"), ("bob", "b")):
            sessions.create(name)
            handle = sessions.sessions[name]
            sessions.states.materialize(handle)
            assert sessions.states.inspect(handle).tenant_id == tenant
        observed = runtime.metrics_snapshot()["coordinated_state"]
        assert observed["backing_commitments"]["ssd"] == 32
        assert observed["hbm_allocated_bytes"] == 0
        assert observed["actual"]["tenants"]["ssd"]["a"]["used_bytes"] == 16
        assert observed["actual"]["tenants"]["ssd"]["b"]["used_bytes"] == 16
    finally:
        runtime.close()
    assert runtime._owned_matrix_closed
    assert not any(runtime.backing_coordinator.physical.snapshot()["backing_commitments"].values())
    runtime.close()


def test_coordinated_factory_requires_per_tenant_window_floor():
    config = configuration(tenants=(("a", 16, 1024, None), ("b", 1024, 0, None)))
    with pytest.raises(ValueError, match="guaranteed HBM Head window"):
        create_state_runtime({0: (1, 1, 2, 2)}, config, "cuda:0")


def test_host_vabp_is_explicit_and_requires_batch():
    assert not configuration().coordinated_host_vabp
    with pytest.raises(ValueError, match="Host VABP requires"):
        configuration(coordinated_host_vabp=True)
    assert configuration(
        coordinated_max_running_requests=2, coordinated_host_vabp=True
    ).coordinated_host_vabp


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"coordinated_head_vabp": True}, "Head VABP requires"),
        ({"coordinated_cot": True}, "COT requires"),
        ({"coordinated_pipeline_depth": 2}, "requires a pinned budget"),
        ({"coordinated_pipeline_depth": True}, "depth must be"),
        ({"coordinated_pinned_bytes": 8192}, "exceeds the Host entitlement"),
        ({"coordinated_resident_query": 1}, "must be boolean"),
    ],
)
def test_u4_config_rejects_invalid_combinations(overrides, match):
    with pytest.raises(ValueError, match=match):
        configuration(**overrides)


def test_u4_config_defaults_and_json_roundtrip():
    import json
    from dataclasses import asdict

    default = configuration()
    assert not default.coordinated_resident_query
    assert not default.coordinated_head_vabp
    assert not default.coordinated_cot
    assert default.coordinated_pipeline_depth == 1
    assert default.coordinated_pinned_bytes == 0
    config = configuration(
        coordinated_max_running_requests=2,
        coordinated_resident_query=True,
        coordinated_head_vabp=True,
        coordinated_pipeline_depth=2,
        coordinated_pinned_bytes=64,
        coordinated_cot=True,
    )
    decoded = json.loads(json.dumps({"memt_runtime": asdict(config)}))
    assert RuntimeConfig.from_hf_config(decoded) == config
    with pytest.raises(ValueError, match="all three coordinated"):
        RuntimeConfig(coordinated_resident_query=True)


def test_u4_factory_wires_combined_profile_and_prepares_real_writer():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires real CUDA")
    config = configuration(
        coordinated_max_running_requests=2,
        coordinated_resident_query=True,
        coordinated_head_vabp=True,
        coordinated_pipeline_depth=2,
        coordinated_pinned_bytes=64,
        coordinated_cot=True,
    )
    runtime = create_state_runtime({0: (1, 1, 2, 2)}, config, "cuda:0")
    sessions = runtime.worker_sessions
    store = runtime._owned_matrix_runtime
    try:
        assert runtime.coordinated_head_vabp and runtime.coordinated_cot
        assert runtime.coordinated_pipeline_depth == 2
        assert store.retain_backed_outputs
        assert store.device_residency._residency_authority is not None
        assert store.budget.pinned_bytes == 64
        assert (
            runtime.backing_coordinator.physical.budgets["host"]
            == store.page_store.cache.capacity_bytes
        )
        assert runtime.backing_coordinator.physical._pinned_cap == 64
        sessions.create("alice")
        sessions.begin("alice", "t")
        rid = "memt|alice|commit:1|u4"
        sessions.prepare(rid, "t")
        runtime.prepare_coordinated_request(rid)
        assert rid in runtime._prepared_matrix_steps
        observed = runtime.metrics_snapshot()
        assert observed["coordinated_state"]["optimizations"] == {
            "host_vabp": False,
            "resident_query": True,
            "head_vabp": True,
            "pipeline_depth": 2,
            "cot": True,
            "pinned_budget_bytes": 64,
        }
        sessions.fence("alice", rid)
        sessions.abort("alice", "t")
    finally:
        runtime.close()
    assert runtime._owned_matrix_closed
    assert not any(runtime.backing_coordinator.physical.snapshot()["backing_commitments"].values())
