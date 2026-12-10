"""Replay deterministic U5.3 traces against general and inference matrix runtimes.

The general Runtime can use CPU or CUDA. Patch-bearing traces additionally run
all operations through the inference COW transaction path and its real
InvalidationCoordinator on a bounded CPU PageManager. This is correctness
coverage, not model-serving or inference-GPU performance evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from memt_stack.matrix_memory import (
    LayoutDescriptor,
    MatrixDescriptor,
    Region,
    ResourceBudget,
    Runtime,
)
from memt_stack.matrix_memory.observability.cost_model import build_resource_cost_report
from memt_stack.matrix_memory.observability.resource_ledger import ResourceCostLedger


def _row_region(page: int, page_side: int) -> Region:
    return Region((page * page_side, 0), ((page + 1) * page_side, page_side))


def _row_payload(page_side: int, seed: int, dtype: str = "float32") -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((page_side, page_side)).astype(dtype)


def _latency_summary(values: list[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "total_ns": 0,
            "mean_ns": None,
            "min_ns": None,
            "max_ns": None,
            "p50_ns": None,
            "p95_ns": None,
            "p99_ns": None,
        }
    return {
        "count": len(values),
        "total_ns": int(sum(values)),
        "mean_ns": float(np.mean(values)),
        "min_ns": int(min(values)),
        "max_ns": int(max(values)),
        "p50_ns": float(np.percentile(values, 50)),
        "p95_ns": float(np.percentile(values, 95)),
        "p99_ns": float(np.percentile(values, 99)),
    }



def _nvtx_push(label: str, enabled: bool) -> bool:
    if not enabled:
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        torch.cuda.nvtx.range_push(label)
        return True
    except (ImportError, RuntimeError, AttributeError):
        return False


def _nvtx_pop(pushed: bool) -> None:
    if not pushed:
        return
    import torch

    torch.cuda.nvtx.range_pop()


def _load_trace(path: Path) -> list[dict[str, Any]]:
    events = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}") from exc
            if not isinstance(event, dict) or event.get("seq") != len(events):
                raise ValueError(f"non-contiguous sequence at line {line_number}")
            events.append(event)
    if not events:
        raise ValueError("workload trace is empty")
    return events


def replay_runtime_workload(
    trace_path: Path,
    output_dir: Path,
    *,
    page_side: int = 8,
    device: str = "cpu",
    device_budget_bytes: int = 1 << 20,
) -> dict[str, Any]:
    if type(page_side) is not int or page_side < 1:
        raise ValueError("page_side must be a positive integer")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if type(device_budget_bytes) is not int or device_budget_bytes < 1:
        raise ValueError("device_budget_bytes must be a positive integer")

    events = _load_trace(trace_path)
    manifest_path = trace_path.with_name("workload_manifest.json")
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    initial_pages = int(manifest.get("initial_pages", events[0]["logical_pages_before"]))
    workload_id = manifest.get("trace_sha256", trace_path.stem)
    ledger = ResourceCostLedger(workload_id=workload_id)
    budget = ResourceBudget(
        device_bytes=device_budget_bytes,
        host_payload_bytes=max(8 << 20, device_budget_bytes * 4),
        pinned_bytes=0,
        storage_bytes=1 << 30,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    expected = np.zeros((initial_pages * page_side, page_side), dtype=np.float32)
    descriptor = MatrixDescriptor(
        dtype="float32",
        shape=expected.shape,
        page_shape=(page_side, page_side),
        layout=LayoutDescriptor("u53-row-pages", (0, 1)),
    )
    maximum_pages = max(
        (
            int(event["count"])
            if event["op"] == "resize"
            else int(event["logical_pages_before"]) + int(event.get("count") or 0)
            if event["op"] == "append"
            else int(event["logical_pages_before"])
        )
        for event in events
    )
    inference_patch = None
    if any(event["op"] == "patch_invalidate" for event in events):
        from tools.experiments.inference_patch_replay import InferencePatchReplay

        inference_patch = InferencePatchReplay(
            expected,
            page_side=page_side,
            max_pages=maximum_pages,
            resource_ledger=ledger,
        )
    operation_latencies: list[int] = []
    runtime_operation_latencies: list[int] = []
    inference_operation_latencies: list[int] = []
    inference_invalidation_latencies: list[int] = []
    inference_rebuild_latencies: list[int] = []
    nvtx_requested = device == "cuda"
    nvtx_range_count = 0
    read_checks = 0
    inference_read_checks = 0
    commits = 0
    invalidation_markers = 0
    rebuilds = 0
    started = perf_counter_ns()

    with Runtime.open(
        device=device,
        budget=budget,
        resource_ledger=ledger,
    ) as runtime:
        handle = runtime.create_matrix(descriptor, expected)
        for event in events:
            op = event["op"]
            page = event.get("page")
            payload_seed = int(event.get("payload_seed", event["seq"]))
            op_started = perf_counter_ns()
            event_nvtx = _nvtx_push(
                f"u53:seq={event['seq']}:op={op}", nvtx_requested
            )
            if event_nvtx:
                nvtx_range_count += 1
            general_nvtx = _nvtx_push(
                f"u53:general:seq={event['seq']}:op={op}", nvtx_requested
            )
            if general_nvtx:
                nvtx_range_count += 1
            runtime_started = perf_counter_ns()

            if op == "patch_invalidate":
                invalidation_markers += 1
                if inference_patch is None:
                    raise RuntimeError("Patch replay adapter was not initialized")
            elif op == "rebuild":
                replacement = np.full_like(expected, float(event["generation"]))
                with handle.begin_transaction() as transaction:
                    transaction.overwrite(replacement)
                    transaction.commit()
                expected = replacement
                commits += 1
                rebuilds += 1
                if inference_patch is None:
                    raise RuntimeError("Patch replay adapter was not initialized")
                ledger.record(
                    "rebuild",
                    object_id=handle.object_id,
                    logical_version=str(event["generation"]),
                    status="success",
                    metadata={"measurement_kind": "workload_replay"},
                )
            elif op == "append":
                count = int(event["count"])
                addition = np.vstack(
                    [_row_payload(page_side, payload_seed + index) for index in range(count)]
                )
                with handle.begin_transaction() as transaction:
                    transaction.append(0, addition)
                    transaction.commit()
                expected = np.concatenate((expected, addition), axis=0)
                commits += 1
            elif op == "resize":
                target_pages = int(event["count"])
                new_shape = (target_pages * page_side, page_side)
                with handle.begin_transaction() as transaction:
                    transaction.resize(new_shape, fill_value=0)
                    transaction.commit()
                resized = np.zeros(new_shape, dtype=np.float32)
                rows = min(expected.shape[0], new_shape[0])
                resized[:rows] = expected[:rows]
                expected = resized
                commits += 1
            elif op == "write_sparse":
                column = payload_seed % page_side
                row = int(page) * page_side + ((payload_seed // page_side) % page_side)
                value = np.float32((payload_seed % 997) / 997.0)
                with handle.begin_transaction() as transaction:
                    transaction.write_sparse(
                        np.asarray([[row, column]], dtype=np.int64),
                        np.asarray([value], dtype=np.float32),
                    )
                    transaction.commit()
                expected[row, column] = value
                commits += 1
            elif op == "write_page":
                row_data = _row_payload(page_side, payload_seed)
                region = _row_region(int(page), page_side)
                with handle.begin_transaction() as transaction:
                    transaction.write(region, row_data)
                    transaction.commit()
                expected[region.starts[0]:region.stops[0], :] = row_data
                commits += 1
            elif op == "write_all":
                replacement = np.vstack(
                    [
                        _row_payload(page_side, payload_seed + index)
                        for index in range(expected.shape[0] // page_side)
                    ]
                )
                with handle.begin_transaction() as transaction:
                    transaction.overwrite(replacement)
                    transaction.commit()
                expected = replacement
                commits += 1
            elif op == "read":
                region = _row_region(int(page), page_side)
                actual = handle.read(region)
                wanted = expected[region.starts[0]:region.stops[0], :]
                if not np.array_equal(actual, wanted):
                    raise AssertionError(
                        f"read mismatch at seq={event['seq']} page={page}"
                    )
                read_checks += 1
            else:
                raise ValueError(f"unsupported operation {op!r} at seq={event['seq']}")

            if op != "patch_invalidate":
                runtime_operation_latencies.append(perf_counter_ns() - runtime_started)
            _nvtx_pop(general_nvtx)

            inference_nvtx = _nvtx_push(
                f"u53:inference:seq={event['seq']}:op={op}",
                nvtx_requested and inference_patch is not None,
            )
            if inference_nvtx:
                nvtx_range_count += 1
            if inference_patch is not None and op == "patch_invalidate":
                inference_started = perf_counter_ns()
                inference_patch.invalidate(
                    expected,
                    patch_id=f"patch-{event['generation']}",
                    model_version=str(event["generation"]),
                )
                inference_invalidation_latencies.append(
                    perf_counter_ns() - inference_started
                )
            elif inference_patch is not None and op == "rebuild":
                inference_started = perf_counter_ns()
                inference_patch.rebuild(
                    expected,
                    patch_id=f"patch-{event['generation']}",
                    model_version=str(event["generation"]),
                )
                inference_rebuild_latencies.append(
                    perf_counter_ns() - inference_started
                )

            if inference_patch is not None and op not in ("patch_invalidate", "rebuild"):
                inference_started = perf_counter_ns()
                if inference_patch.apply_event(event, page_side=page_side):
                    inference_read_checks += 1
                inference_operation_latencies.append(
                    perf_counter_ns() - inference_started
                )

            _nvtx_pop(inference_nvtx)
            operation_latencies.append(perf_counter_ns() - op_started)
            _nvtx_pop(event_nvtx)

        runtime.sample_resource_usage()
        final_readback = handle.read()
        if not np.array_equal(final_readback, expected):
            raise AssertionError("final full-matrix readback mismatch")
        runtime.delete_matrix(handle)
        runtime.collect_garbage()
        runtime.sample_resource_usage()

    if inference_patch is not None:
        inference_patch.verify_current(expected)
        inference_patch.close()
    elapsed_ns = perf_counter_ns() - started
    events_path = output_dir / "resource_events.jsonl"
    ledger.write_jsonl(events_path)
    cost_report = build_resource_cost_report(ledger)
    cost_report_path = output_dir / "resource_cost_report.json"
    cost_report_path.write_text(
        json.dumps(cost_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    event_counts_by_object: dict[str, dict[str, int]] = {}
    events_by_object = {}
    for resource_event in ledger.events():
        object_key = resource_event.object_id or "unattributed"
        object_counts = event_counts_by_object.setdefault(object_key, {})
        object_counts[resource_event.event_type] = (
            object_counts.get(resource_event.event_type, 0) + 1
        )
        events_by_object.setdefault(object_key, []).append(resource_event)
    cost_by_object = {}
    for object_key, object_events in sorted(events_by_object.items()):
        object_ledger = ResourceCostLedger(run_id=ledger.run_id)
        for resource_event in object_events:
            object_ledger.append(resource_event)
        object_cost = build_resource_cost_report(object_ledger)
        cost_by_object[object_key] = {
            "event_count": object_cost["event_count"],
            "successful_commits": object_cost["successful_commits"],
            "failed_commits": object_cost["failed_commits"],
            "operation_counts": object_cost["operation_counts"],
            "peak_allocated_bytes_by_tier": object_cost[
                "peak_allocated_bytes_by_tier"
            ],
            "occupancy_byte_seconds": object_cost["occupancy_byte_seconds"],
            "transfer_bytes": object_cost["transfer_bytes"],
        }
    report = {
        "schema_version": 1,
        "measurement_kind": "runtime_replay",
        "device": device,
        "nvtx_requested": nvtx_requested,
        "nvtx_ranges_recorded": nvtx_range_count,
        "status": "passed",
        "trace_file": str(trace_path),
        "trace_sha256": manifest.get("trace_sha256"),
        "operation_count": len(events),
        "read_checks": read_checks,
        "transaction_commits": commits,
        "patch_invalidation_markers": invalidation_markers,
        "rebuilds": rebuilds,
        "inference_invalidation_count": (
            0 if inference_patch is None else inference_patch.invalidation_count
        ),
        "inference_rebuild_count": (
            0 if inference_patch is None else inference_patch.rebuild_count
        ),
        "inference_operation_count": (
            0 if inference_patch is None else inference_patch.operation_count
        ),
        "inference_read_checks": inference_read_checks,
        "inference_final_readback": (
            "not_requested" if inference_patch is None else "exact_match"
        ),
        "inference_generations": (
            [] if inference_patch is None else inference_patch.generations
        ),
        "inference_rebuild_readback": (
            "not_requested" if inference_patch is None else "exact_match"
        ),
        "final_shape": list(expected.shape),
        "final_readback": "exact_match",
        "elapsed_ns": elapsed_ns,
        "operation_latency_ns": {
            "p50": float(np.percentile(operation_latencies, 50)),
            "p95": float(np.percentile(operation_latencies, 95)),
            "p99": float(np.percentile(operation_latencies, 99)),
        },
        "latency_breakdown_ns": {
            "end_to_end_trace_event": _latency_summary(operation_latencies),
            "general_runtime_event": _latency_summary(runtime_operation_latencies),
            "inference_runtime_event": _latency_summary(inference_operation_latencies),
            "inference_invalidation": _latency_summary(inference_invalidation_latencies),
            "inference_rebuild": _latency_summary(inference_rebuild_latencies),
        },
        "resource_events_file": events_path.name,
        "resource_cost_report_file": cost_report_path.name,
        "resource_cost_summary": {
            "event_count": cost_report["event_count"],
            "successful_commits": cost_report["successful_commits"],
            "failed_commits": cost_report["failed_commits"],
            "operation_counts": cost_report["operation_counts"],
            "peak_allocated_bytes_by_tier": cost_report[
                "peak_allocated_bytes_by_tier"
            ],
            "sampled_peak_bytes_by_tier": cost_report[
                "sampled_peak_bytes_by_tier"
            ],
            "occupancy_byte_seconds": cost_report["occupancy_byte_seconds"],
            "sampled_occupancy_byte_seconds": cost_report[
                "sampled_occupancy_byte_seconds"
            ],
            "transfer_bytes": cost_report["transfer_bytes"],
        },
        "resource_event_counts_by_object": event_counts_by_object,
        "resource_cost_by_object": cost_by_object,
        "ledger_event_count": len(ledger),
        "runtime_measurement_note": (
            "CPU replay timings are Runtime host-side measurements; they are not "
            "GPU kernel timings. "
            + (
                "Patch boundaries invoke the inference-layer InvalidationCoordinator "
                "and rebuild through SegmentManager; the separate generic Runtime "
                "also performs its own full-matrix rebuild transaction."
                if inference_patch is not None
                else "This trace contains no patch boundaries, so inference patch replay was not initialized."
            )
        ),
    }
    (output_dir / "runtime_replay_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--page-side", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--device-budget-bytes", type=int, default=1 << 20)
    args = parser.parse_args()
    print(
        json.dumps(
            replay_runtime_workload(
                args.trace,
                args.output_dir,
                page_side=args.page_side,
                device=args.device,
                device_budget_bytes=args.device_budget_bytes,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
