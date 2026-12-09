"""End-to-end standalone run: a matrix larger than the device pool.

Creates a logical matrix of ``--size-mib``, transforms it through a bounded
device pool of ``--pool-mib``, and checks the invariants that the runtime
claims: bounded device usage, page-level sampling after transform, snapshot
pinning, exact reduction and garbage collection.

Usage::

    python -m benchmarks.standalone_e2e --size-mib 4096 --pool-mib 1024 \
        --device cuda:0 --out benchmarks/results/standalone_e2e.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

import memt_stack.matrix_memory

PAGE_SIDE = 256


def _shape_for(size_mib: int, page_side: int = PAGE_SIDE):
    side = int((size_mib * 1024 * 1024 / 4) ** 0.5)
    side -= side % page_side
    if side <= 0:
        raise ValueError("size-mib is too small")
    return (side, side)


def _environment(probe_torch=False):
    torch_version = None
    device_name = None
    cuda_available = False
    if probe_torch:
        try:
            import torch

            torch_version = torch.__version__
            cuda_available = torch.cuda.is_available()
            device_name = torch.cuda.get_device_name(0) if cuda_available else None
        except ImportError:
            pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "memt_stack.matrix_memory": memt_stack.matrix_memory.__version__,
        "torch": torch_version,
        "cuda_available": cuda_available,
        "device_name": device_name,
    }


def _sample_pages(handle, count=3):
    """Return the first ``count`` page payloads as arrays."""
    pages = itertools.islice(handle.iter_pages(), count)
    return [np.asarray(payload) for _, payload in pages]


def run(size_mib: int, pool_mib: int, device: str, page_side: int = PAGE_SIDE) -> dict:
    shape = _shape_for(size_mib, page_side)
    logical_bytes = int(shape[0] * shape[1] * 4)
    pool_bytes = int(pool_mib) << 20
    budget = memt_stack.matrix_memory.ResourceBudget(device_bytes=pool_bytes)
    descriptor = memt_stack.matrix_memory.MatrixDescriptor(
        dtype="float32",
        shape=shape,
        page_shape=(page_side, page_side),
        layout=memt_stack.matrix_memory.LayoutDescriptor("logical-c-order", (0, 1), 0),
    )

    checks = {}
    timings = {}

    started = perf_counter()
    runtime = memt_stack.matrix_memory.Runtime.open(device=device, budget=budget)
    try:
        handle = runtime.create_matrix(descriptor, np.zeros(shape, dtype=np.float32))
        timings["create_seconds"] = perf_counter() - started
        timings["logical_bytes"] = logical_bytes

        snapshot = handle.snapshot()
        checks["snapshot_pins_one_root"] = runtime.stats().active_snapshot_count == 1
        checks["snapshot_generation"] = snapshot.generation

        started = perf_counter()
        result = runtime.map(memt_stack.matrix_memory.AffineOperation(2.0, 1.0), handle)
        timings["map_seconds"] = perf_counter() - started
        report = result.report

        pages = _sample_pages(result.handle)
        checks["page_samples_all_one"] = len(pages) == 3 and all(
            np.allclose(page, 1.0) for page in pages
        )
        corner = result.handle.read(memt_stack.matrix_memory.Region((0, 0), (2, 2)))
        checks["corner_read_is_one"] = bool(np.allclose(corner, 1.0))

        started = perf_counter()
        reduction = runtime.reduce(result.handle)
        timings["reduce_seconds"] = perf_counter() - started
        checks["reduction_matches_area"] = bool(
            np.isclose(reduction.value, float(shape[0] * shape[1]), rtol=1e-6)
        )

        checks["pool_bound"] = report.peak_pool_allocated_bytes <= pool_bytes
        if device.startswith("cuda"):
            # 双槽重叠只在真实 CUDA 后端成立；CPU 参考后端不承诺。
            checks["overlap_enabled"] = report.overlap_enabled
        checks["tiles_processed"] = report.tiles_processed
        checks["minimum_pool_bytes"] = report.minimum_pool_bytes
        checks["peak_pool_allocated_bytes"] = report.peak_pool_allocated_bytes
        checks["peak_resident_page_bytes"] = report.peak_resident_page_bytes
        checks["h2d_bytes"] = report.h2d_bytes
        checks["commit_generation"] = report.commit_generation

        snapshot.close()
        gc_report = runtime.collect_garbage()
        checks["snapshot_released"] = runtime.stats().active_snapshot_count == 0
        checks["gc_reclaimed_page_versions"] = gc_report.page_versions_reclaimed

        metrics = runtime.metrics()
        checks["device_peak_allocated_bytes"] = metrics["device.peak_allocated_bytes"]
        checks["device_bound"] = metrics["device.peak_allocated_bytes"] <= pool_bytes
    finally:
        runtime.close(wait=True)

    failures = [name for name, value in checks.items() if value is False]
    return {
        "workload": {
            "name": "standalone_e2e",
            "shape": list(shape),
            "size_mib": size_mib,
            "pool_mib": pool_mib,
            "page_shape": [page_side, page_side],
            "logical_bytes": logical_bytes,
        },
        "device": device,
        "checks": checks,
        "failures": failures,
        "timings": timings,
        "passed": not failures,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GMMR end-to-end standalone run")
    parser.add_argument("--size-mib", type=int, default=4096)
    parser.add_argument("--pool-mib", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--page-side", type=int, default=PAGE_SIDE)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    payload = {
        "schema": 1,
        "environment": _environment(probe_torch=args.device.startswith("cuda")),
    }
    payload.update(run(args.size_mib, args.pool_mib, args.device, args.page_side))
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    print("PASSED" if payload["passed"] else f"FAILED: {payload['failures']}")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
