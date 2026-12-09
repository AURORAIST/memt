"""Bounded-memory effectiveness harness: GMMR versus in-memory baselines.

The claim under test is that peak *process* memory stays flat as the logical
matrix grows, because the runtime only ever holds a bounded Host window and a
bounded device pool. Every ``(engine, size)`` point therefore runs in its own
child process: peak RSS is attributable to that run alone, and a baseline that
runs out of memory cannot take the harness down with it.

Engines:

``gmmr``    ``Runtime.open(budget=...)`` build + optional map/reduce.
``numpy``   One full ``np.full`` allocation, the unbounded reference.
``memmap``  A file-backed ``np.memmap`` processed in bounded row blocks. This
            one is also bounded, but its pages are reclaimable file cache and it
            gives none of the versioning or transactional guarantees.
``torch``   One full device tensor plus a reduction: the unbounded GPU reference
            that the bounded DevicePool competes with.

Usage::

    python -m benchmarks.effectiveness --sizes 1024,2048 --device cpu
    python -m benchmarks.effectiveness --sizes 4096 --device cuda:0 --pool-mib 1024
    python -m benchmarks.effectiveness --sizes 512 --workload update-loop --steps 5
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import memt_stack.matrix_memory
from benchmarks.standalone_e2e import _environment, _shape_for

PAGE_SIDE = 256
MIB = 1 << 20


def _mib(value):
    return None if value is None else round(value / MIB, 1)


def _peak_rss_bytes() -> int:
    """Peak resident set size of this process, cross-platform."""
    if sys.platform == "win32":
        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_Counters), ctypes.c_uint32,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        process = ctypes.c_void_p(kernel32.GetCurrentProcess())
        if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)
    import resource

    usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return usage if sys.platform == "darwin" else usage * 1024


def _peak_cuda_bytes():
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.max_memory_allocated(0))


def _step_stats(seconds):
    """Summarise per-step durations (seconds) in milliseconds."""
    millis = [value * 1000.0 for value in seconds]
    if not millis:
        return None
    return {
        "count": len(millis),
        "min_ms": round(min(millis), 3),
        "median_ms": round(median(millis), 3),
        "max_ms": round(max(millis), 3),
        "total_ms": round(sum(millis), 3),
    }


def _page_chunks(descriptor):
    """Yield one page-sized array per logical Page: never a full matrix."""
    for coordinate in itertools.product(*[range(n) for n in descriptor.page_grid]):
        region = descriptor.page_valid_region(coordinate)
        yield region, np.full(region.shape, 1.0, dtype=descriptor.dtype)


def _budget(device_mib, host_mib, logical_bytes, page_count):
    pooled = host_mib * MIB
    return memt_stack.matrix_memory.ResourceBudget(
        device_bytes=device_mib * MIB,
        host_payload_bytes=pooled,
        pinned_bytes=min(8 * MIB, pooled // 4),
        storage_bytes=max(3 * logical_bytes, 256 * MIB),
        cached_metadata_entries=max(65_536, 4 * page_count + 16),
    )


def _run_gmmr(size_mib, device, pool_mib, host_mib, page_side, workload, steps):
    shape = _shape_for(size_mib, page_side)
    logical_bytes = int(shape[0] * shape[1] * 4)
    page_count = (shape[0] // page_side) * (shape[1] // page_side)
    descriptor = memt_stack.matrix_memory.MatrixDescriptor(
        dtype="float32",
        shape=shape,
        page_shape=(page_side, page_side),
        layout=memt_stack.matrix_memory.LayoutDescriptor("logical-c-order", (0, 1), 0),
    )
    budget = _budget(pool_mib, host_mib, logical_bytes, page_count)

    detail = {}
    runtime = memt_stack.matrix_memory.Runtime.open(device=device, budget=budget)
    try:
        started = perf_counter()
        handle = runtime.create_matrix(descriptor, chunks=_page_chunks(descriptor))
        detail["create_seconds"] = round(perf_counter() - started, 3)

        if workload == "map":
            started = perf_counter()
            result = runtime.map(memt_stack.matrix_memory.AffineOperation(2.0, 1.0), handle)
            detail["map_seconds"] = round(perf_counter() - started, 3)
            report = result.report
            sample = result.handle.read(memt_stack.matrix_memory.Region((0, 0), (2, 2)))
            detail["sample_matches_expected"] = bool(np.allclose(sample, 3.0))
            detail["tiles_processed"] = report.tiles_processed
            detail["peak_pool_bytes"] = report.peak_pool_allocated_bytes
        elif workload == "reduce":
            started = perf_counter()
            reduction = runtime.reduce(handle)
            detail["reduce_seconds"] = round(perf_counter() - started, 3)
            detail["reduction_matches_area"] = bool(
                np.isclose(reduction.value, float(shape[0] * shape[1]), rtol=1e-6)
            )
            report = reduction.report
            detail["tiles_processed"] = report.tiles_processed
            detail["peak_pool_bytes"] = report.peak_pool_allocated_bytes
        elif workload == "update-loop":
            step_seconds = []
            report = None
            for _ in range(steps):
                step_started = perf_counter()
                result = runtime.map(
                    memt_stack.matrix_memory.AffineOperation(2.0, 1.0), handle, destination=handle
                )
                step_seconds.append(perf_counter() - step_started)
                handle = result.handle
                report = result.report
            expected = float(2 ** (steps + 1) - 1)
            sample = handle.read(memt_stack.matrix_memory.Region((0, 0), (2, 2)))
            detail["steps"] = steps
            detail["step_seconds"] = [round(value, 4) for value in step_seconds]
            detail["per_step_ms"] = _step_stats(step_seconds)
            detail["update_seconds"] = round(sum(step_seconds), 3)
            detail["sample_matches_expected"] = bool(np.allclose(sample, expected))
            detail["tiles_processed"] = report.tiles_processed
            detail["peak_pool_bytes"] = report.peak_pool_allocated_bytes

        stats = runtime.stats()
        detail["host_peak_bytes"] = stats.host_peak_bytes
        metrics = runtime.metrics()
        detail["device_peak_bytes"] = metrics.get("device.peak_allocated_bytes")
        detail["device_within_budget"] = (
            detail["device_peak_bytes"] is None
            or detail["device_peak_bytes"] <= budget.device_bytes
        )
    finally:
        runtime.close(wait=True)

    status = "ok"
    if not all([
        detail.get("sample_matches_expected", True),
        detail.get("reduction_matches_area", True),
        detail["device_within_budget"],
    ]):
        status = "failed_checks"
    total_seconds = round(
        detail["create_seconds"]
        + detail.get("map_seconds", 0.0)
        + detail.get("reduce_seconds", 0.0)
        + detail.get("update_seconds", 0.0),
        3,
    )
    return {
        "engine": "memt_stack.matrix_memory",
        "size_mib": size_mib,
        "shape": list(shape),
        "logical_mib": _mib(logical_bytes),
        "status": status,
        "seconds": total_seconds,
        "peak_rss_mib": _mib(_peak_rss_bytes()),
        "peak_device_pool_mib": _mib(detail["device_peak_bytes"]),
        "peak_cuda_mib": _mib(_peak_cuda_bytes()),
        "detail": {key: (_mib(value) if key.endswith("_bytes") else value)
                   for key, value in detail.items()},
    }


def _run_numpy(size_mib, page_side, workload, steps):
    shape = _shape_for(size_mib, page_side)
    logical_bytes = int(shape[0] * shape[1] * 4)
    detail = {}
    started = perf_counter()
    try:
        data = np.full(shape, 1.0, dtype=np.float32)
        detail["create_seconds"] = round(perf_counter() - started, 3)
        if workload == "update-loop":
            step_seconds = []
            for _ in range(steps):
                step_started = perf_counter()
                np.multiply(data, 2.0, out=data)
                np.add(data, 1.0, out=data)
                step_seconds.append(perf_counter() - step_started)
            detail["steps"] = steps
            detail["step_seconds"] = [round(value, 4) for value in step_seconds]
            detail["per_step_ms"] = _step_stats(step_seconds)
            detail["update_seconds"] = round(sum(step_seconds), 3)
            total = float(data[0, 0])
        else:
            total = float(data.sum(dtype=np.float64))
        seconds = perf_counter() - started
        del data
    except MemoryError:
        return {
            "engine": "numpy",
            "size_mib": size_mib,
            "shape": list(shape),
            "logical_mib": _mib(logical_bytes),
            "status": "memory_error",
            "seconds": round(perf_counter() - started, 3),
            "peak_rss_mib": _mib(_peak_rss_bytes()),
            "peak_device_pool_mib": None,
            "peak_cuda_mib": None,
            "detail": {"note": "one full host allocation; MemoryError is the expected outcome past RAM"},
        }
    detail["sum"] = total
    return {
        "engine": "numpy",
        "size_mib": size_mib,
        "shape": list(shape),
        "logical_mib": _mib(logical_bytes),
        "status": "ok",
        "seconds": round(seconds, 3),
        "peak_rss_mib": _mib(_peak_rss_bytes()),
        "peak_device_pool_mib": None,
        "peak_cuda_mib": None,
        "detail": detail,
    }


def _run_memmap(size_mib, page_side, workload, steps):
    shape = _shape_for(size_mib, page_side)
    logical_bytes = int(shape[0] * shape[1] * 4)
    rows = max(1, (256 * MIB) // (shape[1] * 4))
    detail = {
        "note": "file-backed pages are reclaimable file cache, not guaranteed-resident memory",
    }
    started = perf_counter()
    total = 0.0
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "matrix.bin"
        matrix = np.memmap(path, dtype=np.float32, mode="w+", shape=shape)
        try:
            for start in range(0, shape[0], rows):
                block = np.full((min(rows, shape[0] - start), shape[1]), 1.0, np.float32)
                matrix[start:start + block.shape[0]] = block
                total += float(block.sum(dtype=np.float64))
            detail["create_seconds"] = round(perf_counter() - started, 3)
            if workload == "update-loop":
                step_seconds = []
                for _ in range(steps):
                    step_started = perf_counter()
                    for start in range(0, shape[0], rows):
                        block = matrix[start:start + rows]
                        np.multiply(block, 2.0, out=block)
                        np.add(block, 1.0, out=block)
                        del block  # release the mapping view before temp cleanup
                    matrix.flush()
                    step_seconds.append(perf_counter() - step_started)
                detail["steps"] = steps
                detail["step_seconds"] = [round(value, 4) for value in step_seconds]
                detail["per_step_ms"] = _step_stats(step_seconds)
                detail["update_seconds"] = round(sum(step_seconds), 3)
                detail["sample"] = float(matrix[0, 0])
            matrix.flush()
        finally:
            del matrix
    detail["sum"] = total
    return {
        "engine": "memmap",
        "size_mib": size_mib,
        "shape": list(shape),
        "logical_mib": _mib(logical_bytes),
        "status": "ok",
        "seconds": round(perf_counter() - started, 3),
        "peak_rss_mib": _mib(_peak_rss_bytes()),
        "peak_device_pool_mib": None,
        "peak_cuda_mib": None,
        "detail": detail,
    }


def _empty(size_mib, shape, logical_bytes, engine, status, **extra):
    payload = {
        "engine": engine,
        "size_mib": size_mib,
        "shape": list(shape),
        "logical_mib": _mib(logical_bytes),
        "status": status,
        "seconds": None,
        "peak_rss_mib": _mib(_peak_rss_bytes()),
        "peak_device_pool_mib": None,
        "peak_cuda_mib": None,
        "detail": {},
    }
    payload.update(extra)
    return payload


def _run_torch(size_mib, page_side, device="cpu", workload="map", steps=5):
    """One full device tensor: the unbounded GPU reference the pool competes with."""
    shape = _shape_for(size_mib, page_side)
    logical_bytes = int(shape[0] * shape[1] * 4)
    try:
        import torch
    except ImportError:
        return _empty(size_mib, shape, logical_bytes, "torch", "unavailable",
                      reason="torch is not installed")
    wants_cuda = device.startswith("cuda")
    if wants_cuda and not torch.cuda.is_available():
        return _empty(size_mib, shape, logical_bytes, "torch", "unavailable",
                      reason="torch cannot see a CUDA device")
    if wants_cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(torch.device(device))
    started = perf_counter()
    try:
        tensor = torch.ones(shape, dtype=torch.float32, device=device)
        detail = {"device": device}
        if workload == "update-loop":
            step_seconds = []
            for _ in range(steps):
                step_started = perf_counter()
                tensor.mul_(2.0).add_(1.0)
                if wants_cuda:
                    torch.cuda.synchronize(torch.device(device))
                step_seconds.append(perf_counter() - step_started)
            total = float(tensor[0, 0].item())
            detail["steps"] = steps
            detail["step_seconds"] = [round(value, 4) for value in step_seconds]
            detail["per_step_ms"] = _step_stats(step_seconds)
            detail["update_seconds"] = round(sum(step_seconds), 3)
            detail["sample"] = total
        else:
            total = float(tensor.sum().item())
            if wants_cuda:
                torch.cuda.synchronize(torch.device(device))
            detail["sum"] = total
        seconds = round(perf_counter() - started, 3)
        peak_cuda = _peak_cuda_bytes() if wants_cuda else None
        del tensor
        if wants_cuda:
            torch.cuda.empty_cache()
    except (MemoryError, RuntimeError) as exc:
        out_of_memory = isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()
        return _empty(size_mib, shape, logical_bytes, "torch",
                      "out_of_memory" if out_of_memory else "crashed",
                      seconds=round(perf_counter() - started, 3),
                      detail={"error": str(exc)[:200]})
    return {
        "engine": "torch",
        "size_mib": size_mib,
        "shape": list(shape),
        "logical_mib": _mib(logical_bytes),
        "status": "ok",
        "seconds": seconds,
        "peak_rss_mib": _mib(_peak_rss_bytes()),
        "peak_device_pool_mib": None,
        "peak_cuda_mib": _mib(peak_cuda),
        "detail": detail,
    }


ENGINES = ("memt_stack.matrix_memory", "numpy", "memmap", "torch")


def _measure(args) -> dict:
    if args.engine == "memt_stack.matrix_memory":
        return _run_gmmr(args.size_mib, args.device, args.pool_mib, args.host_mib,
                         args.page_side, args.workload, args.steps)
    if args.engine == "torch":
        return _run_torch(args.size_mib, args.page_side, args.device,
                          args.workload, args.steps)
    return {"numpy": _run_numpy, "memmap": _run_memmap}[args.engine](
        args.size_mib, args.page_side, args.workload, args.steps
    )


def _spawn(args, engine, size_mib, directory: Path) -> dict:
    out_path = directory / f"{engine}-{size_mib}.json"
    command = [
        sys.executable, "-m", "benchmarks.effectiveness", "--single",
        "--engine", engine, "--size-mib", str(size_mib), "--device", args.device,
        "--pool-mib", str(args.pool_mib), "--host-mib", str(args.host_mib),
        "--page-side", str(args.page_side), "--workload", args.workload,
        "--steps", str(args.steps), "--out", str(out_path),
    ]
    started = perf_counter()
    try:
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return {"engine": engine, "size_mib": size_mib, "status": "timeout",
                "wall_seconds": args.timeout}
    wall = round(perf_counter() - started, 3)
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        payload["wall_seconds"] = wall
        return payload
    tail = [line for line in (completed.stderr or "").strip().splitlines() if line][-4:]
    return {"engine": engine, "size_mib": size_mib, "status": "crashed",
            "returncode": completed.returncode, "wall_seconds": wall,
            "stderr_tail": tail}


def _table(runs) -> str:
    header = (f"{'size_mib':>9}  {'engine':<7}  {'status':<13}"
              f"{'seconds':>9}{'peak_rss_mib':>14}{'peak_pool_mib':>15}{'peak_vram_mib':>15}")
    lines = [header, "-" * len(header)]
    for run in runs:
        def cell(key):
            value = run.get(key)
            return "-" if value is None else str(value)

        lines.append(
            f"{run['size_mib']:>9}  {run['engine']:<7}  {run['status']:<13}"
            f"{cell('seconds'):>9}{cell('peak_rss_mib'):>14}"
            f"{cell('peak_device_pool_mib'):>15}{cell('peak_cuda_mib'):>15}"
        )
    return "\n".join(lines)


def _summarise(runs) -> dict:
    def of(engine):
        return [run for run in runs if run["engine"] == engine]

    gmmr_runs = of("memt_stack.matrix_memory")
    peaks = [run["peak_rss_mib"] for run in gmmr_runs if run.get("peak_rss_mib") is not None]
    return {
        "gmmr_all_ok": all(run["status"] == "ok" for run in gmmr_runs),
        "gmmr_peak_rss_mib": {"min": min(peaks) if peaks else None,
                              "max": max(peaks) if peaks else None},
        "gmmr_device_within_budget": all(
            run.get("detail", {}).get("device_within_budget", True) for run in gmmr_runs
        ),
        "numpy_status": {run["size_mib"]: run["status"] for run in of("numpy")},
        "memmap_peak_rss_mib": {run["size_mib"]: run.get("peak_rss_mib") for run in of("memmap")},
        "torch_status": {run["size_mib"]: run["status"] for run in of("torch")},
        "torch_peak_vram_mib": {run["size_mib"]: run.get("peak_cuda_mib") for run in of("torch")},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GMMR bounded-memory effectiveness run")
    parser.add_argument("--engine", choices=ENGINES, default="memt_stack.matrix_memory",
                        help="engine for --single mode")
    parser.add_argument("--single", action="store_true",
                        help="internal: run one measurement in this process")
    parser.add_argument("--sizes", default="1024,2048",
                        help="comma separated logical matrix sizes in MiB")
    parser.add_argument("--engines", default="gmmr,numpy",
                        help="comma separated engines to compare")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pool-mib", type=int, default=256)
    parser.add_argument("--host-mib", type=int, default=256)
    parser.add_argument("--page-side", type=int, default=PAGE_SIDE)
    parser.add_argument("--workload", choices=("create", "map", "reduce", "update-loop"),
                        default="map")
    parser.add_argument("--steps", type=int, default=5,
                        help="number of in-place updates for --workload update-loop")
    parser.add_argument("--baseline-limit-mib", type=int, default=2048,
                        help="skip baselines above this size (0 disables the limit)")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--size-mib", type=int, default=1024, help="internal: --single size")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.single:
        payload = _measure(args)
        text = json.dumps(payload, indent=2, sort_keys=True)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 0

    sizes = [int(item) for item in args.sizes.split(",") if item.strip()]
    engines = [item for item in (name.strip() for name in args.engines.split(",")) if item]
    for engine in engines:
        if engine not in ENGINES:
            parser.error(f"unknown engine {engine!r}")

    runs = []
    with tempfile.TemporaryDirectory() as directory:
        workspace = Path(directory)
        for size_mib in sizes:
            for engine in engines:
                # Host-memory baselines are capped; a CUDA tensor may simply OOM.
                guarded = engine in ("numpy", "memmap") or (
                    engine == "torch" and not args.device.startswith("cuda")
                )
                if guarded and args.baseline_limit_mib and size_mib > args.baseline_limit_mib:
                    runs.append({
                        "engine": engine, "size_mib": size_mib, "status": "skipped",
                        "reason": f"above --baseline-limit-mib {args.baseline_limit_mib}",
                    })
                    continue
                print(f"running {engine} {size_mib} MiB ({args.device}) ...", flush=True)
                runs.append(_spawn(args, engine, size_mib, workspace))

    payload = {
        "schema": 1,
        "environment": _environment(
            probe_torch=args.device.startswith("cuda") or "torch" in engines
        ),
        "experiment": "bounded_memory",
        "config": {
            "device": args.device,
            "pool_mib": args.pool_mib,
            "host_mib": args.host_mib,
            "page_side": args.page_side,
            "workload": args.workload,
            "steps": args.steps,
            "sizes_mib": sizes,
            "engines": engines,
        },
        "runs": runs,
        "summary": _summarise(runs),
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    print(_table(runs))
    return 0 if payload["summary"]["gmmr_all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
