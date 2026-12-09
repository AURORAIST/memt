"""Four-mode controlled execution, with identical transaction boundaries."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import platform
from pathlib import Path
import subprocess
from uuid import uuid4
from time import perf_counter

import numpy as np

from memt_stack.matrix_memory import ResourceBudget, Runtime
from memt_stack.matrix_memory.device.device_pool import BytearrayDeviceBackend, DevicePool
from memt_stack.matrix_memory.execution.page_output_executor import execute_page_output_plan
from memt_stack.matrix_memory.execution.page_output_pipeline import execute_page_output_pipeline
from memt_stack.matrix_memory.execution.page_output_plan import BoundSource, PageOutputPlan
from memt_stack.matrix_memory.planning.live_pages import execute_live_page_plan, execute_live_page_pipeline
from .control import mode_order, require_clean_checkout, telemetry
from .metrics import check_clean, counter_delta, resource_report
from .schema import SCHEMA_VERSION, save_sample
from .workloads import (PATTERNS, TracePolicy, Workload, page_index,
                        source_chunks, verify_output)

MODES = ("fifo-serial", "vabp-serial", "fifo-pipe2", "vabp-pipe2")


def git_sha():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True,
        cwd=Path(__file__).resolve().parents[2],
    ).strip()


def run_sample(workload, mode, device="cpu", *, commit=None, trace_window=None):
    if mode not in MODES:
        raise ValueError("unknown execution mode")
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError("device must be cpu or cuda")
    cuda = device.startswith("cuda")
    if trace_window is not None and not cuda:
        raise ValueError("physical trace requires CUDA")
    torch = None
    if cuda:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; no CPU fallback")
    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    budget = ResourceBudget(device_bytes=workload.pool_bytes,
                            host_payload_bytes=max(64 << 20, 32 * workload.page_bytes),
                            pinned_bytes=max(8 << 20, 4 * workload.page_bytes),
                            storage_bytes=max(16 << 30, 4 * workload.tiles * workload.page_bytes),
                            cached_metadata_entries=max(65536, 8 * workload.tiles))
    backend = None if cuda else BytearrayDeviceBackend()
    order = []
    started = perf_counter()
    # Caller owns pool; Runtime closes its residency manager first.
    with DevicePool(budget.device_bytes, backend=backend, device=device,
                    alignment=256 if cuda else 1) as pool:
        with Runtime((budget.host_payload_bytes - budget.pinned_bytes) // 2,
                     budget=budget, device_pool=pool,
                     device_cache_bytes=workload.residency_bytes) as rt:
            source = rt.create_matrix(
                workload.descriptor(workload.source_pages),
                chunks=source_chunks(workload),
            )
            dest = rt.create_empty_matrix(workload.descriptor(workload.tiles))
            with source.snapshot() as snapshot, dest.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(source, snapshot),),
                                      workload.descriptor(workload.tiles), TracePolicy(workload))
                def kernel(inputs, output, workspace, tile, stream):
                    order.append(page_index(workload, tile.output))
                    # Explicit elementwise kernel, not an ambiguous D2D copy.
                    ops = torch if cuda else np
                    if workload.pattern == "scale":
                        multiply = torch.mul if cuda else np.multiply
                        multiply(inputs.pages[0], 2, out=output)
                        ops.add(output, 1, out=output)
                    else:
                        ops.add(inputs.pages[0], 0, out=output)

                sync()
                preparation_seconds = perf_counter() - started
                before = rt.device_residency.stats()
                if before.resident_pages:
                    raise RuntimeError("sample must start with cold residency")
                with (nullcontext() if trace_window is None else trace_window()):
                    t0 = perf_counter()
                    if mode == "fifo-serial":
                        report = execute_page_output_plan(tx, plan, kernel)
                    elif mode == "vabp-serial":
                        report = execute_live_page_plan(tx, plan, kernel,
                                                        ready_window=workload.ready_window)
                    elif mode == "fifo-pipe2":
                        report = execute_page_output_pipeline(tx, plan, kernel)
                    else:
                        report = execute_live_page_pipeline(tx, plan, kernel,
                                                            ready_window=workload.ready_window)
                    sync()
                    execution_seconds = perf_counter() - t0
                after_execution = rt.device_residency.stats()
                t0 = perf_counter()
                publication = tx.commit()
                sync()
                commit_seconds = perf_counter() - t0
                if publication.cleanup_errors:
                    raise RuntimeError(
                        "publication succeeded but transaction cleanup failed: "
                        + "; ".join(publication.cleanup_errors)
                    )
                after_commit = rt.device_residency.stats()
                resources = resource_report(rt)
                check_clean(resources)
            if sorted(order) != list(range(workload.tiles)):
                raise RuntimeError("incomplete or duplicate output coordinates")
            if mode.startswith("fifo") and order != list(range(workload.tiles)):
                raise RuntimeError("FIFO order changed")
            # Full validation, after all timed intervals and counter sampling.
            verified_pages = verify_output(dest, workload)
            if not publication.committed or publication.changed_pages != workload.tiles:
                raise RuntimeError("incomplete atomic publication")
            execution_delta = counter_delta(before, after_execution)
            commit_delta = counter_delta(after_execution, after_commit)
            if mode.startswith("vabp") and (
                    report.observed_upload_bytes != execution_delta["upload_bytes"]
                    or report.observed_upload_count != execution_delta["upload_count"]):
                raise RuntimeError("live report disagrees with residency counters")
            sample = {
                "schema_version": SCHEMA_VERSION, "status": "ok",
                "profiled": trace_window is not None,
                "git_sha": commit or git_sha(), "mode": mode, "device": device,
                "environment": {"python": platform.python_version(),
                                "platform": platform.platform(), "numpy": np.__version__,
                                "torch": torch.__version__ if cuda else None,
                                "cuda": torch.version.cuda if cuda else None,
                                "gpu": torch.cuda.get_device_name(device) if cuda else None},
                "workload": asdict(workload),
                "pool_bytes": workload.pool_bytes,
                "residency_bytes": workload.residency_bytes,
                "pipeline_depth": 2 if mode.endswith("pipe2") else 1,
                "trace": list(workload.trace), "dispatch_order": order,
                "preparation_seconds": preparation_seconds,
                "execution_seconds": execution_seconds, "commit_seconds": commit_seconds,
                "execution_counters": execution_delta, "commit_counters": commit_delta,
                "selection_seconds": getattr(report, "selection_seconds", None),
                "deferred_queue_peak": getattr(report, "deferred_queue_peak", None),
                "deferred_scan_candidates": getattr(report, "deferred_scan_candidates", None),
                "physical_h2d_bytes": None, "physical_d2h_bytes": None,
                "resources": resources, "output_verified": True,
                "verified_pages": verified_pages,
                "publication_generation": publication.generation,
                "logical_output_bytes": workload.tiles * workload.page_bytes,
                "host_budget_bytes": budget.host_payload_bytes,
                "storage_budget_bytes": budget.storage_bytes,
                "metadata_budget_entries": budget.cached_metadata_entries,
            }
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pattern", choices=PATTERNS, default="cyclic")
    parser.add_argument("--page-bytes", type=int, default=1 << 20)
    parser.add_argument("--tiles", type=int, default=64)
    parser.add_argument("--ready-window", type=int, default=8)
    parser.add_argument("--pool-bytes", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="non-formal control run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    minimum = 5 if args.pattern == "scale" else 10
    repeats = args.repeats if args.repeats is not None else (1 if args.smoke else minimum)
    if repeats < 1 or args.warmups < 0:
        parser.error("invalid repeats or warmups")
    if not args.smoke and (args.warmups < 1 or repeats < minimum):
        parser.error("formal candidate requires warmup and minimum trial count")
    if not args.smoke and args.device == "cpu":
        parser.error("CPU runs must use --smoke; they are not GPU performance evidence")
    require_clean_checkout(Path(__file__).resolve().parents[2])
    workload = Workload(args.pattern, args.page_bytes, args.tiles, args.ready_window,
                        args.pool_bytes)
    commit = git_sha()
    run_id = uuid4().hex
    root = args.out / commit / args.pattern / run_id
    root.mkdir(parents=True, exist_ok=False)
    save_sample(root / "manifest.json", {
        "kind": "manifest", "run_id": run_id, "git_sha": commit,
        "workload": asdict(workload), "device": args.device,
        "repeats": repeats, "warmups": args.warmups, "smoke": args.smoke,
        "orders": [list(mode_order(i)) for i in range(repeats)],
    })
    for phase, count in (("warmup", args.warmups), ("measured", repeats)):
        for index in range(count):
            for position, mode in enumerate(mode_order(index)):
                path = root / phase / mode / f"{index:04d}.json"
                metadata = {"kind": "sample", "run_id": run_id, "phase": phase,
                            "trial": index, "position": position, "smoke": args.smoke}
                before = telemetry(args.device)
                try:
                    sample = run_sample(workload, mode, args.device, commit=commit)
                except Exception as error:
                    save_sample(path, {**metadata, "schema_version": SCHEMA_VERSION,
                                       "status": "failed", "git_sha": commit,
                                       "mode": mode, "device": args.device,
                                       "workload": asdict(workload),
                                       "telemetry_before": before,
                                       "error_type": type(error).__name__, "error": str(error)})
                    raise
                sample.update(metadata, telemetry_before=before,
                              telemetry_after=telemetry(args.device))
                save_sample(path, sample)
    save_sample(root / "complete.json", {"kind": "complete", "run_id": run_id})


if __name__ == "__main__":
    main()
