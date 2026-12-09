"""R4 CUDA checkpoint regression: resident MemT vs GMMR FIFO vs live VABP.

This exercises real Qwen MemT memory blocks from a local checkpoint. It does
not load the full language-model backbone or claim SGLang serving integration.
The only experimental difference between the two GMMR arms is Page dispatch:
FIFO order versus R3 live PageVersion-aware VABP selection.
"""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch

from checkpoint_fixture import load_memory_blocks
from memt_stack.matrix_memory import ResourceBudget, Runtime as GMMRRuntime
from memt_stack.inference.runtime.execution.executor import MemoryRuntime
from memt_stack.inference.runtime.state.paged import PagedStatePool
from tests.inference.fixtures.state_fixtures import batch


def _slot_id(runtime, sessions, name):
    handle = sessions.sessions[name]
    record = sessions.states.resolve(handle)
    if runtime.external_storage:
        return record.external_slot.slot_id
    sessions.states.materialize(handle)
    record = sessions.states.resolve(handle)
    return record.physical.slot_id


def _read_layer(runtime, sessions, name, layer):
    slot_id = _slot_id(runtime, sessions, name)
    if not runtime.external_storage:
        return runtime.pool.read_layer(slot_id, layer).detach().cpu().contiguous()

    backend = runtime._matrix_bridge
    with backend._snapshot(slot_id) as snapshot:
        heads = [
            backend._read(
                slot_id, snapshot, backend.contract.descriptors[matrix_id].region
            )
            for matrix_id in backend.groups[layer]
        ]
    return torch.stack(heads, dim=0).unsqueeze(0).contiguous()


def _prime_tail_pages(runtime, sessions, name, warm_pages):
    """Create a deterministic warm set in each Layer's tail Head Pages."""
    if not runtime.external_storage or warm_pages <= 0:
        return 0
    backend = runtime._matrix_bridge
    slot_id = _slot_id(runtime, sessions, name)
    stream = torch.cuda.current_stream(torch.device("cuda:0"))
    primed = 0
    with backend._snapshot(slot_id) as snapshot:
        handle = backend._slot(slot_id).handle
        for layer, matrix_ids in backend.groups.items():
            for matrix_id in matrix_ids[-warm_pages:]:
                head = backend._heads[matrix_id]
                coordinate = (head.start // (head.rows * head.columns),)
                lease = handle.lease_device_page(
                    coordinate, snapshot=snapshot, owner="r4-vabp-warmup"
                )
                try:
                    with lease.use_on(stream):
                        lease.view()
                finally:
                    lease.close(wait=True)
                    backend.runtime.device_residency.reap(wait=True)
                primed += 1
    return primed


def _forward(runtime, sessions, blocks, hidden, *, label, transaction=None):
    rid = (
        f"memt|a|commit:1|{label}"
        if transaction is not None
        else f"memt|a|query|{label}"
    )
    sessions.prepare(rid, transaction)
    runtime.begin(batch([rid]))
    outputs = {}
    layer_metrics = {}
    forward_started = time.perf_counter()
    for layer, block in blocks.items():
        layer_started = time.perf_counter()
        before = None
        if runtime.external_storage:
            before = runtime._matrix_bridge.runtime.device_residency.stats()
        output = hidden.new_empty((len(hidden), block.value_dim))
        runtime.run_layer(layer, hidden, output, block)
        torch.cuda.synchronize()
        layer_elapsed_ms = (time.perf_counter() - layer_started) * 1000.0
        outputs[layer] = output.detach().cpu().contiguous()
        if before is not None:
            after = runtime._matrix_bridge.runtime.device_residency.stats()
            report = runtime.last_gmmr_page_report
            layer_metrics[layer] = {
                "upload_bytes": after.upload_bytes - before.upload_bytes,
                "upload_count": after.upload_count - before.upload_count,
                "evictions": after.eviction_count - before.eviction_count,
                "scheduler_report": _report_summary(report),
                "elapsed_ms": layer_elapsed_ms,
            }
        else:
            layer_metrics[layer] = {"elapsed_ms": layer_elapsed_ms}
    runtime.finish(True)
    torch.cuda.synchronize()
    sessions.fence("a", rid)
    total_elapsed_ms = (time.perf_counter() - forward_started) * 1000.0
    return outputs, layer_metrics, total_elapsed_ms


def _report_summary(report):
    if report is None:
        return None
    names = (
        "completed_tiles",
        "candidate_count",
        "max_ready_tiles",
        "estimated_missing_input_bytes",
        "observed_upload_bytes",
        "observed_upload_count",
        "observed_evictions",
        "resource_blocked_candidates",
        "pipeline_depth",
        "pipeline_pool_bytes",
        "pipeline_staging_bytes",
        "backpressure_drains",
        "deferred_scan_candidates",
        "deferred_queue_peak",
        "depth",
        "pool_bytes",
        "staging_bytes",
    )
    return {name: getattr(report, name) for name in names if hasattr(report, name)}


def _digest(tensor):
    value = tensor.detach().cpu().contiguous()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(
            value.view(torch.uint8).numpy().tobytes()
        ).hexdigest(),
    }


def _compare(reference, observed, *, label, atol):
    if reference.keys() != observed.keys():
        raise RuntimeError(f"{label}: tensor key sets differ")
    max_abs = 0.0
    for key in reference:
        left, right = reference[key], observed[key]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise RuntimeError(f"{label}/{key}: shape or dtype differs")
        if not torch.equal(left, right):
            delta = (left.float() - right.float()).abs()
            error = float(delta.max().item()) if delta.numel() else 0.0
            max_abs = max(max_abs, error)
            if not torch.allclose(left, right, rtol=0.0, atol=atol):
                raise RuntimeError(
                    f"{label}/{key}: numerical mismatch (max_abs={error})"
                )
    return {"passed": True, "max_abs_difference": max_abs, "atol": atol}


def _failure_rollback_probe(runtime, sessions, blocks, hidden):
    """Fail the second native Head launch and verify the published state survives."""
    from memt_stack.inference.models.common import matrix_memory_head_scan

    layers = tuple(blocks)
    if not layers:
        raise RuntimeError("Failure probe requires at least one MemT Layer")
    layer = layers[0]
    if len(runtime._matrix_bridge.groups[layer]) < 2:
        raise RuntimeError("Failure probe requires at least two Head Pages")

    published_handle = sessions.sessions["a"]
    published_record = sessions.states.resolve(published_handle)
    published_slot = published_record.external_slot.slot_id
    published_version = published_record.content_version
    published_manifest = runtime._matrix_bridge._slot(published_slot).manifest_id
    before = {
        item: _read_layer(runtime, sessions, "a", item)
        for item in layers
    }
    sessions.begin("a", "r4-failure")
    rid = "memt|a|commit:1|r4-failure"
    sessions.prepare(rid, "r4-failure")
    runtime.begin(batch([rid]))

    original = matrix_memory_head_scan.launch_prepared_head
    calls = 0

    def fail_second_head(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("R4_INJECTED_HEAD_FAILURE")
        return original(*args, **kwargs)

    injected = False
    try:
        output = hidden.new_empty((len(hidden), blocks[layer].value_dim))
        with patch.object(
            matrix_memory_head_scan, "launch_prepared_head", new=fail_second_head
        ):
            runtime.run_layer(layer, hidden, output, blocks[layer])
    except RuntimeError as exc:
        if "R4_INJECTED_HEAD_FAILURE" not in str(exc):
            raise
        injected = True
    finally:
        if runtime.plan is not None:
            runtime.finish(False)

    if not injected or calls < 2:
        raise RuntimeError("Native Page pipeline did not reach the injected failure")
    sessions.abort("a", "r4-failure")
    after_record = sessions.states.resolve(sessions.sessions["a"])
    after_slot = after_record.external_slot.slot_id
    after_manifest = runtime._matrix_bridge._slot(after_slot).manifest_id
    after = {
        item: _read_layer(runtime, sessions, "a", item)
        for item in layers
    }
    _compare(before, after, label="failure_rollback", atol=0.0)
    if (
        after_slot != published_slot
        or after_record.content_version != published_version
        or after_manifest != published_manifest
    ):
        raise RuntimeError(
            "Failed VABP candidate changed the published slot, Manifest or content version"
        )
    return {
        "injected_head_calls": calls,
        "published_state_unchanged": True,
        "published_slot_unchanged": True,
        "published_manifest_unchanged": True,
        "content_version_unchanged": True,
        "content_version": published_version,
        "manifest_id": published_manifest,
        "aborted_transaction": "r4-failure",
    }


def _run_arm(
    name, config, blocks, query_hidden, commit_hidden, *,
    device_pool_bytes, device_pool_pages, page_bytes, warm_pages, ready_window,
):
    layers = tuple(blocks)
    geometry = {layer: config.state_shapes[layer] for layer in layers}
    store = None
    if name == "resident":
        pool = PagedStatePool(
            geometry,
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1,
            device="cuda:0",
            gpu_slots=4,
        )
        runtime = MemoryRuntime(pool)
    else:
        store = GMMRRuntime.open(
            device="cuda:0",
            budget=ResourceBudget(device_bytes=device_pool_bytes),
        )
        pool = PagedStatePool(
            geometry,
            max_sessions_per_rank=2,
            max_inflight_commits_per_rank=1,
            device="cuda:0",
            external_storage=True,
        )
        runtime = MemoryRuntime(
            pool,
            gmmr_runtime=store,
            gmmr_page_bytes=page_bytes,
            gmmr_native=True,
            gmmr_pipeline=True,
            matrix_memory_vabp=(name in ("gmmr-vabp", "gmmr-vabp-adopt")),
            gmmr_retain_backed_outputs=(name == "gmmr-vabp-adopt"),
            gmmr_ready_window=ready_window,
        )

    sessions = runtime.worker_sessions
    try:
        sessions.create("a")
        query_outputs, query_layer_metrics, query_elapsed_ms = _forward(
            runtime, sessions, blocks, query_hidden, label="r4-query"
        )
        primed = _prime_tail_pages(runtime, sessions, "a", warm_pages)

        if name != "resident":
            before = store.device_residency.stats()
            capacity = store.device_pool.capacity_bytes
        else:
            before = None
            capacity = None

        sessions.begin("a", "r4-commit")
        commit_outputs, layer_metrics, commit_elapsed_ms = _forward(
            runtime, sessions, blocks, commit_hidden,
            label="r4-commit", transaction="r4-commit",
        )
        sessions.publish("a", "r4-commit")

        states = {
            layer: _read_layer(runtime, sessions, "a", layer)
            for layer in layers
        }
        if before is not None:
            after_commit = store.device_residency.stats()
            total_upload_bytes = after_commit.upload_bytes - before.upload_bytes
            total_upload_count = after_commit.upload_count - before.upload_count
            total_evictions = after_commit.eviction_count - before.eviction_count
            adopted_count = (
                after_commit.adopted_candidate_count - before.adopted_candidate_count
            )
            adopted_bytes = (
                after_commit.adopted_candidate_bytes - before.adopted_candidate_bytes
            )
            resident_bytes = getattr(after_commit, "resident_bytes", None)
            peak_pool_bytes = getattr(store.device_pool, "peak_allocated_bytes", None)
            query_before = store.device_residency.stats()
        else:
            total_upload_bytes = total_upload_count = total_evictions = 0
            adopted_count = adopted_bytes = 0
            resident_bytes = peak_pool_bytes = None
            query_before = None

        post_query_outputs, post_query_layers, post_query_elapsed_ms = _forward(
            runtime, sessions, blocks, query_hidden, label="r7.6-post-commit-query"
        )
        if query_before is not None:
            query_after = store.device_residency.stats()
            post_query_upload_bytes = query_after.upload_bytes - query_before.upload_bytes
            post_query_upload_count = query_after.upload_count - query_before.upload_count
        else:
            post_query_upload_bytes = post_query_upload_count = 0

        failure_probe = (
            _failure_rollback_probe(runtime, sessions, blocks, commit_hidden)
            if name in ("gmmr-vabp", "gmmr-vabp-adopt") else None
        )
        if failure_probe is not None and name == "gmmr-vabp-adopt":
            retained_after_abort = store.device_residency.stats().retained_candidate_count
            if retained_after_abort != 0:
                raise RuntimeError(
                    "R7.6 failure probe left transaction-owned Candidates after abort"
                )
            failure_probe["retained_candidates_after_abort"] = retained_after_abort

        metrics = {
            "device_pool_capacity_bytes": capacity,
            "device_pool_pages": device_pool_pages if name != "resident" else None,
            "primed_pages": primed,
            "query_elapsed_ms": query_elapsed_ms,
            "query_layers": query_layer_metrics,
            "commit_elapsed_ms": commit_elapsed_ms,
            "commit_upload_bytes": total_upload_bytes,
            "commit_upload_count": total_upload_count,
            "commit_evictions": total_evictions,
            "adopted_candidate_count": adopted_count,
            "adopted_candidate_bytes": adopted_bytes,
            "backed_output_retention": name == "gmmr-vabp-adopt",
            "post_commit_query_elapsed_ms": post_query_elapsed_ms,
            "post_commit_query_upload_bytes": post_query_upload_bytes,
            "post_commit_query_upload_count": post_query_upload_count,
            "post_commit_query_layers": post_query_layers,
            "resident_bytes_after_commit": resident_bytes,
            "device_pool_peak_allocated_bytes": peak_pool_bytes,
            "layers": layer_metrics,
            "failure_probe": failure_probe,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        tensors = {}
        tensors.update({f"query/{layer}": value for layer, value in query_outputs.items()})
        tensors.update({f"commit/{layer}": value for layer, value in commit_outputs.items()})
        tensors.update({f"state/{layer}": value for layer, value in states.items()})
        tensors.update({
            f"post_commit_query/{layer}": value
            for layer, value in post_query_outputs.items()
        })
        return tensors, metrics
    finally:
        if runtime.plan is not None:
            runtime.finish(False)
        runtime.close()
        if store is not None:
            store.close()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer-count", type=int, default=2,
                        help="number of real MemT layers; 0 loads all layers")
    parser.add_argument("--device-pool-pages", type=int, default=16,
                        help="GMMR DevicePool capacity in Head Pages")
    parser.add_argument("--device-pool-bytes", type=int, default=0,
                        help="optional byte capacity override (e.g. 1073741824)")
    parser.add_argument("--warm-pages", type=int, default=4,
                        help="tail Head Pages to warm per layer before commit")
    parser.add_argument("--ready-window", type=int, default=0,
                        help="0 means all Heads in the current Layer")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--require-transfer-win", action="store_true")
    parser.add_argument(
        "--candidate-adoption", action="store_true",
        help="add the R7.6 GMMR-VABP arm with version-continuous Candidate adoption",
    )
    parser.add_argument(
        "--require-adoption-win", action="store_true",
        help="fail unless adoption reduces next-query H2D bytes versus GMMR-VABP",
    )
    args = parser.parse_args()

    if args.require_adoption_win and not args.candidate_adoption:
        raise ValueError("--require-adoption-win requires --candidate-adoption")
    if not torch.cuda.is_available():
        raise RuntimeError("R7.6 checkpoint regression requires a CUDA device")
    if args.device_pool_pages < 8 and not args.device_pool_bytes:
        raise ValueError("Two-slot pipeline stress mode requires at least 8 Head Pages")
    if args.warm_pages < 0 or args.atol < 0:
        raise ValueError("warm-pages and atol must be nonnegative")

    torch.set_num_threads(4)
    torch.manual_seed(20261207)
    layer_count = None if args.layer_count == 0 else args.layer_count
    config, blocks = load_memory_blocks(args.checkpoint, layer_count=layer_count)
    layers = tuple(blocks)
    if not layers:
        raise RuntimeError("Checkpoint contains no selected MemT layers")

    first_shape = config.state_shapes[layers[0]]
    page_bytes = int(first_shape[-2] * first_shape[-1] * 4)
    if any(
        tuple(config.state_shapes[layer][-2:]) != tuple(first_shape[-2:])
        for layer in layers
    ):
        raise ValueError("GMMR Head-page integration requires uniform K x V geometry across selected Layers")
    pool_bytes = (
        args.device_pool_bytes
        if args.device_pool_bytes > 0
        else args.device_pool_pages * page_bytes
    )
    if pool_bytes < 8 * page_bytes:
        raise ValueError("DevicePool budget is below the conservative 8-Page minimum")
    pool_pages = pool_bytes // page_bytes
    head_count = max(int(config.state_shapes[layer][1]) for layer in layers)
    ready_window = args.ready_window or head_count
    warm_pages = min(
        args.warm_pages,
        max(0, pool_pages // max(2, 2 * len(layers))),
        max(0, head_count - 1),
    )

    query_hidden = torch.randn(
        (1, config.hidden_size), generator=torch.Generator().manual_seed(41)
    ).to(device="cuda:0", dtype=torch.bfloat16)
    commit_hidden = torch.randn(
        (1, config.hidden_size), generator=torch.Generator().manual_seed(73)
    ).to(device="cuda:0", dtype=torch.bfloat16)

    arms = {}
    tensor_sets = {}
    arm_names = ["resident", "gmmr-fifo", "gmmr-vabp"]
    if args.candidate_adoption:
        arm_names.append("gmmr-vabp-adopt")
    for name in arm_names:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tensors, metrics = _run_arm(
            name, config, blocks, query_hidden, commit_hidden,
            device_pool_bytes=pool_bytes,
            device_pool_pages=pool_pages,
            page_bytes=page_bytes,
            warm_pages=warm_pages,
            ready_window=ready_window,
        )
        tensor_sets[name] = tensors
        arms[name] = {
            "tensors": {key: _digest(value) for key, value in tensors.items()},
            "metrics": metrics,
        }

    checks = {
        "resident_vs_gmmr_fifo": _compare(
            tensor_sets["resident"], tensor_sets["gmmr-fifo"],
            label="resident_vs_gmmr_fifo", atol=args.atol,
        ),
        "gmmr_fifo_vs_vabp": _compare(
            tensor_sets["gmmr-fifo"], tensor_sets["gmmr-vabp"],
            label="gmmr_fifo_vs_vabp", atol=args.atol,
        ),
    }
    if args.candidate_adoption:
        checks["matrix_memory_vabp_vs_candidate_adoption"] = _compare(
            tensor_sets["gmmr-vabp"], tensor_sets["gmmr-vabp-adopt"],
            label="matrix_memory_vabp_vs_candidate_adoption", atol=args.atol,
        )
        baseline_query_upload = arms["gmmr-vabp"]["metrics"]["post_commit_query_upload_bytes"]
        adopted_query_upload = arms["gmmr-vabp-adopt"]["metrics"]["post_commit_query_upload_bytes"]
        adoption = {
            "baseline_post_commit_query_upload_bytes": baseline_query_upload,
            "adopted_post_commit_query_upload_bytes": adopted_query_upload,
            "saved_post_commit_query_upload_bytes": baseline_query_upload - adopted_query_upload,
            "strict_reduction": adopted_query_upload < baseline_query_upload,
            "adopted_candidate_count": arms["gmmr-vabp-adopt"]["metrics"]["adopted_candidate_count"],
            "adopted_candidate_bytes": arms["gmmr-vabp-adopt"]["metrics"]["adopted_candidate_bytes"],
        }
        if args.require_adoption_win and not adoption["strict_reduction"]:
            raise RuntimeError(
                "Candidate adoption did not reduce next-query H2D bytes for this pool/residency pattern"
            )
    else:
        adoption = None

    fifo_upload = arms["gmmr-fifo"]["metrics"]["commit_upload_bytes"]
    vabp_upload = arms["gmmr-vabp"]["metrics"]["commit_upload_bytes"]
    transfer = {
        "fifo_commit_upload_bytes": fifo_upload,
        "vabp_commit_upload_bytes": vabp_upload,
        "saved_upload_bytes": fifo_upload - vabp_upload,
        "strict_reduction": vabp_upload < fifo_upload,
    }
    if args.require_transfer_win and not transfer["strict_reduction"]:
        raise RuntimeError(
            "VABP did not reduce commit H2D bytes for this residency pattern"
        )

    result = {
        "experiment": (
            "R7.6 MemT Native Candidate Adoption integration"
            if args.candidate_adoption
            else "R4 real MemT Head Page VABP integration"
        ),
        "checkpoint": str(args.checkpoint),
        "layers": list(layers),
        "device": "cuda:0",
        "page_bytes": page_bytes,
        "device_pool_capacity_bytes": pool_bytes,
        "device_pool_pages": pool_pages,
        "ready_window": ready_window,
        "warm_pages_per_layer": warm_pages,
        "checks": checks,
        "transfer": transfer,
        "candidate_adoption": adoption,
        "arms": arms,
        "scope": (
            "Real Qwen MemT memory blocks and native kernels; not full backbone "
            "generation or SGLang serving."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "checks": checks, "transfer": transfer,
        "candidate_adoption": adoption,
    }, indent=2))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
