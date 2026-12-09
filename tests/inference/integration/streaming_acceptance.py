"""Sequential four-arm checkpoint acceptance, measured budgets and lifecycle.

Resident and whole-state cache are unconstrained reference arms: their minimum
allocation is explicitly reported against the *same* streaming HBM ceiling.
No full GPU oracle survives into the bounded arms. All fingerprints live on CPU.
"""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from checkpoint_fixture import load_memory_blocks

from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state.geometry import state_bytes_per_session
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig
from memt_stack.inference.runtime.state.paged import PagedStatePool
from tests.inference.fixtures.state_fixtures import batch

WINDOW, HBM, HOST = 524288, 8 << 20, 128 << 20


def fingerprint(tensor):
    host = tensor.detach().cpu().contiguous()
    return hashlib.sha256(host.view(torch.uint8).numpy().tobytes()).hexdigest()


def run_arm(name, blocks, shapes, hidden, *, warmup=False):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    started_arm = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    streaming = name.startswith("window")
    buffers = 2 if name == "window2" else 1
    host = (
        HostStatePool(
            shapes,
            config=HostPoolConfig(4, HOST, reserve_bytes=0, staging_bytes=WINDOW),
        )
        if name == "whole_host"
        else None
    )
    pool = PagedStatePool(
        shapes,
        max_sessions_per_rank=4,
        max_inflight_commits_per_rank=1,
        gpu_slots=2 if host is not None else 5,
        device="cuda",
        backend_layout="contiguous" if name == "resident" else "paged",
        matrix_hbm_bytes=HBM if streaming else 0,
        matrix_host_bytes=HOST if streaming else 0,
        matrix_window_bytes=WINDOW if streaming else 0,
        matrix_buffers=buffers,
    )
    runtime = MemoryRuntime(pool, host_pool=host)
    sessions = runtime.worker_sessions
    for user in ("a", "b", "c"):
        sessions.create(user)
    results, latencies = {}, []
    sequence = 0

    def slot(user):
        sessions.states.materialize(sessions.sessions[user])
        record = sessions.states.resolve(sessions.sessions[user])
        if record.gpu_slot is None:
            request = __import__(
                "memt_stack.inference.runtime.residency.types", fromlist=["ResidencyRequest"]
            ).ResidencyRequest
            lease = runtime.residency.acquire((request(record.handle),))
            try:
                return sessions.states.resolve(record.handle).physical.slot_id
            finally:
                runtime.residency.cancel(lease)
        return record.physical.slot_id

    def snapshot(label, user):
        results[label] = {
            str(layer): fingerprint(pool.read_layer(slot(user), layer))
            for layer in shapes
        }

    def forward(user, commit, nonce, transaction=None):
        nonlocal sequence
        rid = (
            f"memt|{user}|commit:{len(hidden)}|{nonce}"
            if commit
            else f"memt|{user}|query|{nonce}"
        )
        sessions.prepare(rid, transaction)
        started = time.perf_counter()
        runtime.begin(batch([rid], [len(hidden)]))
        try:
            for layer, block in blocks.items():
                output = torch.empty(
                    len(hidden), block.value_dim, dtype=hidden.dtype, device="cuda"
                )
                runtime.run_layer(layer, hidden, output, block)
                results[f"output/{sequence}/{layer}"] = fingerprint(output)
            runtime.finish(True)
        except BaseException:
            if runtime.plan is not None:
                runtime.finish(False)
            raise
        torch.cuda.synchronize()
        latencies.append(time.perf_counter() - started)
        sessions.fence(user)
        sequence += 1

    # Three users force whole-state eviction, and two commits in one
    # transaction verify that the first private candidate becomes the next base.
    for user in ("a", "b", "c"):
        sessions.begin(user, "t0")
        forward(user, True, f"{user}-0", "t0")
        sessions.publish(user, "t0")
    for user in ("a", "b", "c", "a", "b", "c"):
        forward(user, False, f"q{sequence}")
    sessions.begin("a", "t1")
    forward("a", True, "a-1", "t1")
    forward("a", True, "a-2", "t1")
    sessions.publish("a", "t1")
    snapshot("published", "a")
    sessions.begin("a", "aborted")
    forward("a", True, "discard", "aborted")
    sessions.abort("a", "aborted")
    snapshot("after_abort", "a")
    assert results["published"] == results["after_abort"]
    sessions.create("clone", source="a")
    snapshot("clone", "clone")
    assert results["clone"] == results["published"]
    sessions.reset("a")
    snapshot("clone_after_source_reset", "clone")
    assert results["clone_after_source_reset"] == results["clone"]
    for user in ("b", "c", "clone"):
        forward(user, False, f"final{sequence}")
    metrics = runtime.metrics_snapshot()
    pages = runtime._matrix_bridge.pages
    page_metrics = pages.metrics()
    allocated_peak = torch.cuda.max_memory_allocated() - before
    reserved = torch.cuda.max_memory_reserved()
    migration_counters = metrics["counters"]
    report = dict(
        allocated_peak_bytes=allocated_peak,
        allocator_reserved_bytes=reserved,
        process_absolute_cuda_peak_bytes=torch.cuda.max_memory_allocated(),
        common_cuda_baseline_bytes=before,
        process_rss_bytes=psutil.Process().memory_info().rss,
        allocated_pool_byte_seconds=pool.nbytes * (time.perf_counter() - started_arm),
        total_h2d_bytes=page_metrics["h2d_bytes"]
        + migration_counters.get('memt_transfer_bytes_total{direction="h2d"}', 0),
        total_d2h_bytes=page_metrics["d2h_bytes"]
        + migration_counters.get('memt_transfer_bytes_total{direction="d2h"}', 0),
        full_state_bytes=state_bytes_per_session(shapes),
        physical_pool_bytes=pool.nbytes,
        physical_host_bytes=pool.host_nbytes + (host.nbytes if host is not None else 0),
        fixed_hbm_budget=HBM,
        fixed_host_budget=HOST,
        fits_fixed_hbm=allocated_peak <= HBM,
        latencies_seconds=latencies,
        p95_seconds=float(np.percentile(latencies, 95)),
        p99_seconds=float(np.percentile(latencies, 99)),
        forwards_per_second=len(latencies) / sum(latencies),
        page_metrics=page_metrics,
        ledger=metrics["matrix_ledger"],
        runtime_metrics=metrics,
    )
    if streaming:
        assert state_bytes_per_session(shapes) > HBM, (
            "Full single-object state must exceed the budget"
        )
        if not warmup:
            assert allocated_peak <= HBM, (name, allocated_peak, HBM)
        assert pool.host_nbytes + pages.replicas.staging_bytes + pages.metadata_budget_bytes < HOST
        assert pages.replicas.nbytes == buffers * WINDOW
        assert not pages.replicas._live and not pages.replicas.quarantine
        assert all(
            adapter._tiled_read is None and adapter._tiled_proj is None
            for adapter in runtime._matrix_adapters.values()
        )
    runtime.close()
    assert not pages.records and not pages._pending and not pages._scratch_quarantine
    assert not runtime.worker_sessions.states.records
    report["cleaned"] = True
    return results, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    config, blocks = load_memory_blocks(args.checkpoint, layer_count=None)
    shapes = {layer: config.state_shapes[layer] for layer in blocks}
    torch.manual_seed(51)
    hidden = torch.randn(16, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    reference, reports = None, {}
    with torch.inference_mode():
        for name in ("resident", "whole_host", "window1", "window2"):
            _, cold = run_arm(name, blocks, shapes, hidden, warmup=True)
            observations, reports[name] = run_arm(name, blocks, shapes, hidden)
            reports[name]["cold_autotune_peak_bytes"] = cold["allocated_peak_bytes"]
            if reference is None:
                reference = observations
            assert observations == reference, name
            print(
                f"Passed {name}: {len(observations)} exact observations; peak={reports[name]['allocated_peak_bytes']}",
                flush=True,
            )
    args.output.write_text(
        json.dumps(
            dict(
                passed=True,
                checkpoint=str(args.checkpoint),
                layers=list(blocks),
                window=WINDOW,
                arms=reports,
                observations=reference,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
