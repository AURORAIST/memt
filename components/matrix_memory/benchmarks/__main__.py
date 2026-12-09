"""Command line benchmarks for GMMR.

Usage::

    python -m benchmarks --list
    python -m benchmarks --run scan --size-mib 16 --repeats 3 --out results/scan.json

Results are JSON so they can be archived and compared instead of hand-editing
numbers into VALIDATION.md.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import memt_stack.matrix_memory

WORKLOADS = ("scan", "map", "reduce")


def _descriptor(shape, page_shape):
    rank = len(shape)
    return memt_stack.matrix_memory.MatrixDescriptor(
        dtype="float32",
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=memt_stack.matrix_memory.LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


def _shape_for(size_mib):
    side = int((size_mib * 1024 * 1024 / 4) ** 0.5)
    side -= side % 256
    if side <= 0:
        raise ValueError("size-mib is too small; use at least 1")
    return side, side


def _environment(probe_torch=False):
    torch_version = None
    cuda_available = False
    if probe_torch:
        try:
            import torch

            torch_version = torch.__version__
            cuda_available = torch.cuda.is_available()
        except ImportError:
            pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "memt_stack.matrix_memory": memt_stack.matrix_memory.__version__,
        "torch": torch_version,
        "cuda_available": cuda_available,
    }


def _summary(samples, key="seconds"):
    values = [sample[key] for sample in samples]
    return {
        f"median_{key}": median(values),
        f"min_{key}": min(values),
        f"max_{key}": max(values),
    }


def run_scan(size_mib, repeats, device):
    shape = _shape_for(size_mib)
    data = np.zeros(shape, dtype=np.float32)
    page_shape = (256, 256)
    samples = []
    for _ in range(repeats):
        runtime = memt_stack.matrix_memory.Runtime.open(device=device)
        try:
            handle = runtime.create_matrix(_descriptor(shape, page_shape), data)
            started = perf_counter()
            total = sum(int(payload.nbytes) for _, payload in handle.iter_pages())
            elapsed = perf_counter() - started
            stats = runtime.stats()
            samples.append(
                {
                    "seconds": elapsed,
                    "bytes": total,
                    "checksum_verified": stats.checksum_verified_count,
                    "checksum_skipped": stats.checksum_skipped_count,
                }
            )
        finally:
            runtime.close()
    return {
        "workload": {
            "name": "scan",
            "shape": list(shape),
            "size_mib": size_mib,
            "page_shape": list(page_shape),
        },
        "samples": samples,
        "summary": _summary(samples),
    }


def run_map(size_mib, repeats, device):
    shape = _shape_for(size_mib)
    data = np.zeros(shape, dtype=np.float32)
    page_shape = (256, 256)
    operation = memt_stack.matrix_memory.AffineOperation(2.0, 1.0)
    samples = []
    for _ in range(repeats):
        runtime = memt_stack.matrix_memory.Runtime.open(device=device)
        try:
            handle = runtime.create_matrix(_descriptor(shape, page_shape), data)
            started = perf_counter()
            result = runtime.map(operation, handle)
            elapsed = perf_counter() - started
            samples.append(
                {
                    "seconds": elapsed,
                    "bytes": int(shape[0] * shape[1] * 4),
                    "commit_generation": result.report.commit_generation,
                    "tile_count": result.report.tile_count,
                }
            )
        finally:
            runtime.close()
    return {
        "workload": {
            "name": "map",
            "shape": list(shape),
            "size_mib": size_mib,
            "page_shape": list(page_shape),
        },
        "samples": samples,
        "summary": _summary(samples),
    }


def run_reduce(size_mib, repeats, device):
    shape = _shape_for(size_mib)
    data = np.ones(shape, dtype=np.float32)
    page_shape = (256, 256)
    samples = []
    for _ in range(repeats):
        runtime = memt_stack.matrix_memory.Runtime.open(device=device)
        try:
            handle = runtime.create_matrix(_descriptor(shape, page_shape), data)
            started = perf_counter()
            result = runtime.reduce(handle)
            elapsed = perf_counter() - started
            samples.append(
                {
                    "seconds": elapsed,
                    "bytes": int(shape[0] * shape[1] * 4),
                    "tile_count": result.report.tile_count,
                }
            )
        finally:
            runtime.close()
    return {
        "workload": {
            "name": "reduce",
            "shape": list(shape),
            "size_mib": size_mib,
            "page_shape": list(page_shape),
        },
        "samples": samples,
        "summary": _summary(samples),
    }


RUNNERS = {"scan": run_scan, "map": run_map, "reduce": run_reduce}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GMMR benchmarks")
    parser.add_argument("--list", action="store_true", help="list workloads and exit")
    parser.add_argument("--run", choices=WORKLOADS, help="workload to run")
    parser.add_argument("--size-mib", type=int, default=16, help="logical matrix size")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None, help="write JSON here")
    args = parser.parse_args(argv)

    if args.list:
        for name in WORKLOADS:
            print(name)
        return 0
    if args.run is None:
        parser.error("--run is required unless --list is used")

    payload = {
        "schema": 1,
        "environment": _environment(probe_torch=args.device.startswith("cuda")),
        "device": args.device,
        "repeats": args.repeats,
    }
    payload.update(RUNNERS[args.run](args.size_mib, args.repeats, args.device))
    text = json.dumps(payload, indent=2, sort_keys=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
