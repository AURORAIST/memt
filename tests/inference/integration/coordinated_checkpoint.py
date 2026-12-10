"""U3.3: real trained Qwen memory layers, alternating tenant requests.

Reference: ordinary resident MemT. Candidate: coordinated native Head Pages.
Uses real projections, read kernels and recurrence (no numerical mocks).
This is a worker-level test, not HTTP/SGLang scheduling or a fairness claim.
"""
import argparse
import gc
import json
import os
import traceback
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from checkpoint_fixture import load_memory_blocks
from matrix_memory_vabp_checkpoint import _compare, _digest, _read_layer
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state.paged import PagedStatePool
from memt_stack.inference.runtime.state_coordination import CostProfile, StateCoordinator
from memt_stack.inference.runtime.tenancy import TenantQuota
from memt_stack.matrix_memory import ResourceBudget, Runtime
from tests.inference.fixtures.state_fixtures import batch


def check_accounting(runtime, coordinator):
    if coordinator is None:
        return
    store = runtime._matrix_bridge.runtime
    observed = store.backing_accounting()
    ledger = coordinator.physical.snapshot()
    if runtime.coordinated_resident_query:
        store.device_residency._residency_authority.assert_tracked()
        assert ledger["pools"]["hbm"]["active"] == store.device_pool.stats().allocated_bytes
    else:
        assert store.device_pool.stats().allocated_bytes == 0
        assert ledger["pools"]["hbm"]["active"] == 0
    assert ledger["pools"]["hbm"]["reserved"] == 0
    assert ledger["pools"]["hbm"]["quarantine"] == 0
    assert coordinator.snapshot()["state"] == "idle"
    assert not coordinator.snapshot()["frozen"]
    for tier in ("ssd", "host"):
        total = sum(row["used_bytes"] + row.get("reserved_bytes", 0)
                    for row in observed["tenants"][tier].values())
        assert total == ledger["backing_commitments"][tier]


def forward(runtime, blocks, session, label, hidden, *, transaction=None):
    sessions = runtime.worker_sessions
    count = len(hidden)
    rid = (f"memt|{session}|commit:{count}|{label}" if transaction is not None
           else f"memt|{session}|query|{label}")
    sessions.prepare(rid, transaction)
    runtime.prepare_coordinated_request(rid)
    runtime.begin(batch([rid], [count]))
    outputs = {}
    try:
        for layer, block in blocks.items():
            output = hidden.new_empty((count, block.value_dim))
            runtime.run_layer(layer, hidden, output, block)
            torch.cuda.synchronize()
            outputs[layer] = output.detach().cpu().contiguous()
            check_accounting(runtime, runtime.backing_coordinator)
        runtime.finish(True)
    finally:
        if runtime.plan is not None:
            runtime.finish(False)
    sessions.fence(session, rid)
    check_accounting(runtime, runtime.backing_coordinator)
    return outputs


def forward_batch(runtime, blocks, items):
    """Actual independent requests share model-forward row buffers."""
    sessions = runtime.worker_sessions
    rids, lengths, tensors = [], [], []
    for name, label, hidden, transaction in items:
        length = len(hidden)
        rid = (f"memt|{name}|commit:{length}|{label}" if transaction is not None
               else f"memt|{name}|query|{label}")
        sessions.prepare(rid, transaction)
        runtime.prepare_coordinated_request(rid)
        rids.append(rid)
        lengths.append(length)
        tensors.append(hidden)
    joined = torch.cat(tensors, dim=0)
    runtime.begin(batch(rids, lengths))
    outputs = {item[0]: {} for item in items}
    try:
        for layer, block in blocks.items():
            output = joined.new_empty((len(joined), block.value_dim))
            runtime.run_layer(layer, joined, output, block)
            torch.cuda.synchronize()
            for item, result in zip(items, output.split(lengths), strict=True):
                outputs[item[0]][layer] = result.detach().cpu().contiguous()
            check_accounting(runtime, runtime.backing_coordinator)
        runtime.finish(True)
    finally:
        if runtime.plan is not None:
            runtime.finish(False)
    for item, rid in zip(items, rids, strict=True):
        sessions.fence(item[0], rid)
    check_accounting(runtime, runtime.backing_coordinator)
    return outputs


def capture(runtime, blocks, session):
    return {layer: _read_layer(runtime, runtime.worker_sessions, session, layer)
            for layer in blocks}


def failure_probe(runtime, blocks, hidden):
    from memt_stack.inference.models.common import matrix_memory_head_scan

    sessions = runtime.worker_sessions
    before = {name: capture(runtime, blocks, name) for name in ("a", "b")}
    handles = dict(sessions.sessions)
    generations = dict(sessions.published_generations)
    c = runtime.backing_coordinator
    store = runtime._matrix_bridge.runtime
    ssd_before = c.physical.snapshot()["backing_commitments"]["ssd"]
    original = matrix_memory_head_scan.launch_prepared_head
    launches = 0

    def fail_after_launch(*args, **kwargs):
        nonlocal launches
        result = original(*args, **kwargs)
        launches += 1
        if launches == 2:
            raise RuntimeError("U3_INJECTED_NATIVE_FAILURE")
        return result

    sessions.begin("a", "failure")
    try:
        with patch.object(matrix_memory_head_scan, "launch_prepared_head", fail_after_launch):
            forward(runtime, blocks, "a", "failure", hidden, transaction="failure")
    except RuntimeError as error:
        if "U3_INJECTED_NATIVE_FAILURE" not in str(error):
            raise
    else:
        raise AssertionError("injected failure did not propagate")
    sessions.abort("a", "failure")
    store.collect_garbage()
    assert launches == 2
    assert sessions.sessions == handles
    assert sessions.published_generations == generations
    for name in before:
        _compare(before[name], capture(runtime, blocks, name),
                 label=f"rollback/{name}", atol=0.0)
    assert store.device_pool.stats().allocated_bytes == 0
    assert c.snapshot()["frozen"] and c.snapshot()["unknown"]
    assert c.physical.snapshot()["pools"]["hbm"]["quarantine"] > 0
    assert c.physical.snapshot()["backing_commitments"]["ssd"] == ssd_before
    # A frozen worker must refuse another forward rather than retry unknown work.
    rid = "memt|b|query|blocked"
    sessions.prepare(rid)
    try:
        runtime.begin(batch([rid]))
    except Exception as error:
        if "requires recovery" not in str(error):
            raise
    else:
        runtime.finish(False)
        raise AssertionError("frozen worker admitted another request")
    finally:
        sessions.fence("b", rid)
    return {"injected_launches": launches, "published_unchanged": True,
            "ssd_returned": True, "hbm_physically_freed": True,
            "unknown_work_quarantined": True, "new_forward_blocked": True}


def run_arm(config, blocks, inputs, *, coordinated, pool_bytes, batched=False,
            heads=False, pipeline=False, resident=None, cot=False, pinned_bytes=None,
            performance=False, cold=False):
    resident = heads if resident is None else resident
    geometry = {layer: config.state_shapes[layer] for layer in blocks}
    state_bytes = sum(shape[1] * shape[2] * shape[3] * 4
                      for shape in geometry.values())
    page_bytes = next(iter(geometry.values()))[-2] * next(iter(geometry.values()))[-1] * 4
    import os
    depth = (int(os.environ.get("MEMT_CI_PIPELINE_DEPTH", "2"))
             if pipeline else 1)
    store = None
    c = None
    if coordinated:
        budget = ResourceBudget(device_bytes=pool_bytes,
                                host_payload_bytes=max(64 << 20, 8 * page_bytes),
                                pinned_bytes=(2 * depth * page_bytes if pipeline else 0)
                                if pinned_bytes is None else pinned_bytes,
                                storage_bytes=8 * state_bytes)
        store = Runtime.open(device="cuda:0", budget=budget)
        host = store.page_store.cache.capacity_bytes
        c = StateCoordinator(
            {"hbm": pool_bytes, "host": host, "ssd": budget.storage_bytes},
            [TenantQuota(t, (("hbm", pool_bytes // 2), ("host", host // 2),
                             ("ssd", 4 * state_bytes))) for t in ("a", "b")],
            CostProfile("u3-checkpoint-logical-work", (1,) * 8),
            quantum=page_bytes, max_cost=16 * state_bytes,
            pinned_bytes=budget.pinned_bytes,
        )
    pool = PagedStatePool(
        geometry, max_sessions_per_rank=2, max_inflight_commits_per_rank=2 if batched else 1,
        device="cuda:0", external_storage=coordinated,
    )
    runtime = MemoryRuntime(
        pool, gmmr_runtime=store, gmmr_page_bytes=page_bytes,
        gmmr_native=coordinated, backing_coordinator=c,
        tenant_resolver=(lambda name: name) if coordinated else None,
        coordinated_batch=batched, coordinated_resident_query=resident,
        coordinated_head_vabp=heads, coordinated_cot=cot,
        coordinated_pipeline_depth=depth,
    )
    sessions = runtime.worker_sessions
    tensors = {}
    metrics = {}
    try:
        for name in ("a", "b"):
            sessions.create(name)
        torch.cuda.synchronize()
        started = perf_counter()
        for turn in range(2):
            if batched:
                txn = f"turn-{turn}"
                names = ("a", "b") if turn == 0 else ("b", "a")
                query_items = [(name, f"q{turn}", inputs[name, turn][0], None) for name in names]
                before = forward_batch(runtime, blocks, query_items)
                for name in names:
                    sessions.begin(name, txn)
                if cold:
                    # Force commit inputs to be re-staged from backing storage
                    # so H2D overlap is actually measurable.
                    store.device_residency._residency_authority.flush()
                committed = forward_batch(runtime, blocks, [
                    (name, f"c{turn}", inputs[name, turn][1], txn) for name in names
                ])
                for name in names:
                    sessions.publish(name, txn)
                    for layer, value in capture(runtime, blocks, name).items():
                        tensors[f"{name}/{turn}/state/{layer}"] = value
                after = forward_batch(runtime, blocks, [
                    (name, f"post{turn}", inputs[name, turn][0], None) for name in names
                ])
                for label, outputs in (("query", before), ("commit", committed), ("post", after)):
                    for name, values in outputs.items():
                        for layer, value in values.items():
                            tensors[f"{name}/{turn}/{label}/{layer}"] = value
                check_accounting(runtime, c)
                continue
            # Distinct inputs per tenant and turn; switch owner at every commit.
            for name in ("a", "b"):
                query, commit = inputs[name, turn]
                txn = f"turn-{turn}"
                for layer, value in forward(runtime, blocks, name, f"q{turn}", query).items():
                    tensors[f"{name}/{turn}/query/{layer}"] = value
                sessions.begin(name, txn)
                for layer, value in forward(runtime, blocks, name, f"c{turn}", commit,
                                            transaction=txn).items():
                    tensors[f"{name}/{turn}/commit/{layer}"] = value
                sessions.publish(name, txn)
                for layer, value in capture(runtime, blocks, name).items():
                    tensors[f"{name}/{turn}/state/{layer}"] = value
                for layer, value in forward(runtime, blocks, name, f"post{turn}", query).items():
                    tensors[f"{name}/{turn}/post/{layer}"] = value
            if c is not None:
                check_accounting(runtime, c)
        torch.cuda.synchronize()
        metrics["workload_ms"] = (perf_counter() - started) * 1000
        if c is not None:
            metrics["raw_work"] = c.snapshot()["raw"]
            metrics["budgets"] = {
                "hbm": budget.device_bytes, "host_payload": budget.host_payload_bytes,
                "host_entitlement": host, "pinned": budget.pinned_bytes, "ssd": budget.storage_bytes,
            }
            metrics["peak_hbm_bytes"] = store.device_pool.stats().peak_allocated_bytes
            stats = store.device_residency.stats()
            metrics["resident_upload_bytes"] = stats.upload_bytes
            metrics["resident_hits"] = stats.cache_hit_count
            metrics["adopted_candidate_bytes"] = stats.adopted_candidate_bytes
            metrics["reclaimed_candidate_bytes"] = stats.reclaimed_candidate_bytes
            metrics["pipeline_depth_two_layers"] = runtime.metrics.counters().get(
                "memt_u4_pipeline_depth_two_layers_total", 0)
            metrics["joint_pipeline_groups"] = runtime.metrics.counters().get(
                "memt_u4_joint_pipeline_groups_total", 0)
            if performance:
                if heads:
                    assert runtime.metrics.counters().get("memt_u4_head_joint_choices_total", 0) > 0
                if pipeline:
                    assert metrics["pipeline_depth_two_layers"] + metrics["joint_pipeline_groups"] > 0
                if cot:
                    assert metrics["adopted_candidate_bytes"] > 0
                if resident:
                    assert metrics["resident_hits"] > 0
                metrics["joint_head_choices"] = runtime.metrics.counters().get(
                    "memt_u4_head_joint_choices_total", 0)
                return tensors, metrics
            # Tenant's next reservation must not use the other tenant's floor.
            handle = sessions.sessions["a"]
            record = sessions.states.resolve(handle)
            matrix = runtime._matrix_bridge._slot(record.external_slot.slot_id).handle
            snapshot = matrix.snapshot()
            try:
                coordinates = tuple((i,) for i in range(matrix.descriptor(snapshot).page_count))
                # A whole-state write consumes another state-sized pack.
                # Hold successive old versions to exhaust A's four-state quota.
                # Do not mutate published states during the admission probe:
                # reserve directly on three pristine concurrent transactions.
                txs = []
                try:
                    from memt_stack.matrix_memory.errors import ResourceBudgetExceeded

                    for _ in range(3):
                        tx = matrix.begin_transaction()
                        txs.append(tx)
                        tx.reserve_update_pages(coordinates)
                    tx = matrix.begin_transaction()
                    txs.append(tx)
                    try:
                        tx.reserve_update_pages(coordinates)
                    except ResourceBudgetExceeded:
                        metrics["tenant_quota_rejection"] = True
                    else:
                        raise AssertionError("tenant SSD quota was not enforced")
                finally:
                    for tx in reversed(txs):
                        tx.rollback()
            finally:
                snapshot.close()
            check_accounting(runtime, c)
            metrics["service"] = c.snapshot()["service"]
            if batched:
                counters = runtime.metrics.counters()
                metrics["multi_sample_layers"] = counters["memt_coordinated_batch_layers_total"]
                metrics["multi_sample_executions"] = counters["memt_coordinated_batch_samples_total"]
                assert metrics["multi_sample_layers"] == 6 * len(blocks)
                assert metrics["multi_sample_executions"] == 12 * len(blocks)
            if heads:
                metrics["joint_head_layers"] = counters["memt_u4_joint_head_layers_total"]
                metrics["joint_head_choices"] = counters["memt_u4_head_joint_choices_total"]
                metrics["head_executions"] = counters["memt_u4_head_executions_total"]
                assert metrics["joint_head_layers"] == 6 * len(blocks)
                assert metrics["joint_head_choices"] > 0
                metrics["raw_work"] = c.snapshot()["raw"]
                metrics["resident_upload_bytes"] = store.device_residency.stats().upload_bytes
                # Keep U3's fault-injection arm unchanged; the resident arm
                # needs a separate quarantined-replica recovery regression.
                store.device_residency._residency_authority.flush()
                check_accounting(runtime, c)
            else:
                if pipeline:
                    metrics["pipeline_depth_two_layers"] = runtime.metrics.counters().get(
                        "memt_u4_pipeline_depth_two_layers_total", 0)
                    assert metrics["pipeline_depth_two_layers"] > 0, "pipeline fell back to single slot"
                    metrics["raw_work"] = c.snapshot()["raw"]
                metrics["failure_probe"] = failure_probe(runtime, blocks, inputs["a", 0][1])
        return tensors, metrics
    finally:
        if runtime.plan is not None:
            runtime.finish(False)
        runtime.close()
        if store is not None:
            assert not any(c.physical.snapshot()["backing_commitments"].values())
            store.close()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()


def _u4_arm_sweep(config, blocks, inputs, reference, *, repeats, atol, arms,
                  pool_bytes, pinned_bytes):
    """Run one full arm matrix under a fixed pool/pinned budget."""
    results = {name: [] for name in arms}
    budgets = None
    order = {}
    for repeat in range(repeats):
        # Rotate arm order to reduce fixed-order bias in repeated manual runs.
        names = list(arms)
        shift = repeat % len(names)
        order[str(repeat)] = names[shift:] + names[:shift]
        for name in order[str(repeat)]:
            outputs, metrics = run_arm(
                config, blocks, inputs, coordinated=True, pool_bytes=pool_bytes,
                pinned_bytes=pinned_bytes, performance=True, **arms[name],
            )
            metrics["comparison"] = _compare(reference, outputs, label=name, atol=atol)
            if budgets is None:
                budgets = metrics["budgets"]
            assert metrics["budgets"] == budgets, "unequal ablation resource budgets"
            metrics["h2d_bytes"] = sum(work[1] for work in metrics["raw_work"].values())
            metrics["d2h_bytes"] = sum(work[2] for work in metrics["raw_work"].values())
            results[name].append(metrics)
    return {
        "budgets": budgets, "repeats": repeats, "order": order, "arms": {
            name: {
                "runs": rows,
                "median_workload_ms": median(r["workload_ms"] for r in rows),
                "median_h2d_bytes": median(r["h2d_bytes"] for r in rows),
                "median_d2h_bytes": median(r["d2h_bytes"] for r in rows),
            } for name, rows in results.items()
        },
    }


def u4_ablation(config, blocks, inputs, reference, *, repeats, atol,
                budget_multipliers=(1.0,)):
    """Compare managed-state arms with identical quotas, workload and budgets.

    Each multiplier rescales pool/pinned for the whole arm matrix; failed
    points keep their real exception text instead of being silently dropped.
    """
    page_bytes = next(iter(config.state_shapes.values()))[-2] * next(iter(config.state_shapes.values()))[-1] * 4
    state_bytes = sum(config.state_shapes[layer][1] * config.state_shapes[layer][2]
                      * config.state_shapes[layer][3] * 4 for layer in blocks)
    # Room for every arm to exercise its optional optimization. This is a
    # roomy correctness/activation point, not the oversize pressure experiment.
    base_pool_bytes = max(2 * (state_bytes + 6 * page_bytes), 4096)
    base_pinned_bytes = 4 * page_bytes
    arms = {
        "u3_joint": {"batched": True},
        "residency": {"batched": True, "resident": True},
        "residency_vabp": {"batched": True, "resident": True, "heads": True},
        "pipeline": {"batched": True, "pipeline": True},
        "residency_cot": {"batched": True, "resident": True, "cot": True},
        "combined": {
            "batched": True, "resident": True, "heads": True,
            "pipeline": True, "cot": True,
        },
        # 强基线：不跨请求合并 forward，也不启用候选写回；预算与其他臂相同。
        "no_cross_request": {"batched": False, "resident": False, "cot": False},
    }
    sweep = []
    primary = None
    for multiplier in budget_multipliers:
        pool_bytes = max(int(base_pool_bytes * multiplier), 4096)
        pinned_bytes = int(base_pinned_bytes * multiplier)
        entry = {
            "multiplier": multiplier,
            "pool_bytes": pool_bytes,
            "pinned_bytes": pinned_bytes,
        }
        try:
            data = _u4_arm_sweep(
                config, blocks, inputs, reference, repeats=repeats, atol=atol,
                arms=arms, pool_bytes=pool_bytes, pinned_bytes=pinned_bytes,
            )
        except Exception as error:
            # 预算过小等真实失败必须留下类型、原因与位置，供报告降级使用。
            frame = traceback.extract_tb(error.__traceback__)[-1]
            entry.update(
                status="failed",
                reason=(
                    f"{type(error).__name__}: {error} "
                    f"@ {Path(frame.filename).name}:{frame.lineno}"
                ),
            )
        else:
            entry.update(status="passed", **data)
            if primary is None or multiplier == 1.0:
                primary = data
        sweep.append(entry)
    if primary is None:
        raise RuntimeError("budget sweep 没有任何成功预算点")
    primary = dict(primary)
    primary["budget_sweep"] = sweep
    primary["scope"] = (
        "worker memory-layer workload including state capture and fences; "
        "not end-to-end inference or measured CUDA overlap"
    )
    return primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer-count", type=int, default=2)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--head-vabp", action="store_true")
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--u4-ablation", action="store_true")
    parser.add_argument("--u4-repeats", type=int, default=1)
    parser.add_argument("--u4-budget-multipliers", default="1")
    args = parser.parse_args()
    if args.u4_repeats < 1:
        parser.error("--u4-repeats must be positive")
    budget_multipliers = tuple(
        float(item) for item in args.u4_budget_multipliers.split(",") if item.strip()
    )
    if not budget_multipliers or any(value <= 0 for value in budget_multipliers):
        parser.error("--u4-budget-multipliers must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("U3 checkpoint regression requires real CUDA")
    config, blocks = load_memory_blocks(args.checkpoint, layer_count=args.layer_count)
    assert len(blocks) >= 2, "checkpoint must provide at least two memory layers"
    page_bytes = next(iter(config.state_shapes.values()))[-2] * next(iter(config.state_shapes.values()))[-1] * 4
    assert config.num_heads >= 2
    pool_bytes = max(8 * page_bytes, 4096)
    generator = torch.Generator().manual_seed(20261209)
    inputs = {
        (name, turn): tuple(torch.randn((1, config.hidden_size), generator=generator)
                            .to(device="cuda:0", dtype=torch.bfloat16) for _ in range(2))
        for name in ("a", "b") for turn in range(2)
    }
    reference, _ = run_arm(config, blocks, inputs, coordinated=False, pool_bytes=pool_bytes)
    actual, metrics = run_arm(config, blocks, inputs, coordinated=True, pool_bytes=pool_bytes)
    comparison = _compare(reference, actual, label="resident_vs_coordinated", atol=args.atol)
    batched, batch_metrics = run_arm(
        config, blocks, inputs, coordinated=True, pool_bytes=pool_bytes, batched=True,
    )
    batch_comparison = _compare(reference, batched, label="resident_vs_joint_forward", atol=args.atol)
    model_type = json.loads((args.checkpoint / "config.json").read_text())["model_type"]
    result = {"checkpoint": str(args.checkpoint), "model_type": model_type,
              "git_sha": os.environ.get("GITHUB_SHA"), "run_id": os.environ.get("GITHUB_RUN_ID"),
              "layers": list(blocks),
              "device": torch.cuda.get_device_name(0), "tenants": ["a", "b"],
              "turns_per_tenant": 2, "pool_bytes": pool_bytes,
              "comparison": comparison, "metrics": metrics,
              "joint_forward": {"comparison": batch_comparison, "metrics": batch_metrics},
              "tensors": {key: _digest(value) for key, value in actual.items()},
              "scope": "real trained memory blocks, serial windows with single and joint forwards; not HTTP serving or fairness"}
    if args.head_vabp:
        joint_heads, head_metrics = run_arm(
            config, blocks, inputs, coordinated=True,
            pool_bytes=max(pool_bytes, 64 * page_bytes),
            batched=True, heads=True, pipeline=True, cold=True,
            pinned_bytes=8 * page_bytes,
        )
        result["joint_heads"] = {
            "comparison": _compare(reference, joint_heads, label="resident_vs_joint_heads", atol=args.atol),
            "metrics": head_metrics,
        }
    if args.pipeline:
        streamed, pipeline_metrics = run_arm(
            config, blocks, inputs, coordinated=True, pool_bytes=pool_bytes, pipeline=True,
        )
        result["pipeline"] = {
            "comparison": _compare(reference, streamed, label="resident_vs_pipeline", atol=args.atol),
            "metrics": pipeline_metrics,
        }
    if args.u4_ablation:
        result["u4_ablation"] = u4_ablation(
            config, blocks, inputs, reference, repeats=args.u4_repeats, atol=args.atol,
            budget_multipliers=budget_multipliers,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "tensors"}, indent=2))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
