"""Real CUDA validation and benchmark for GMMR v1.0 overlapped streaming.

Run with CUDA-enabled PyTorch on a machine with a working NVIDIA GPU.
The example compares the v0.9 sequential path with the v1.0 two-slot path.
It records measurements but does not assume overlap is faster for every shape.
"""

import argparse
import time
from contextlib import nullcontext
from statistics import median

import numpy as np


def run_once(
    data,
    descriptor,
    *,
    overlapped,
    device,
    pool_bytes,
    page_bytes,
    trace_label=None,
    operation=None,
):
    import torch

    from memt_stack.matrix_memory import (
        AffineOperation,
        DevicePool,
        OverlappedStreamingExecutor,
        Runtime,
        StreamingExecutor,
    )

    pool = DevicePool(pool_bytes, device=device)
    runtime = Runtime(
        working_set_bytes=max(page_bytes * 2, 1024 * 1024),
        device_pool=pool,
        device_cache_bytes=2 * page_bytes,
        owns_device_pool=True,
    )
    try:
        source = runtime.create_matrix(descriptor, data)
        executor_type = OverlappedStreamingExecutor if overlapped else StreamingExecutor
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        trace_range = torch.cuda.nvtx.range(trace_label) if trace_label else nullcontext()
        with trace_range:
            with executor_type(runtime) as executor:
                result = executor.transform(
                    source,
                    operation if operation is not None else AffineOperation(scale=0.75, bias=-1.5),
                )
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        expected = data * 0.75 - 1.5
        actual = result.handle.read()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
        assert result.report.peak_pool_allocated_bytes <= pool_bytes
        assert result.report.peak_resident_page_bytes <= 2 * page_bytes
        return elapsed, result.report
    finally:
        runtime.close(wait=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats", type=int, default=1, help="Paired affine runs with alternating order"
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Mark GPU trace ranges and run a separate diagnostic with a longer kernel",
    )
    parser.add_argument(
        "--cupti-dll", help="Collect device activity with the Windows CUDA 12.6 CUPTI DLL"
    )
    parser.add_argument(
        "--trace-output", default="cuda-timeline.json", help="CUPTI trace output path"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    try:
        import torch
    except ImportError:
        print("SKIP: PyTorch is not installed")
        return
    if not torch.cuda.is_available():
        print("SKIP: CUDA unavailable; run this example on a CUDA-enabled host")
        return

    device = "cuda:0"
    torch.zeros(1, device=device).add_(1)
    torch.cuda.synchronize(device)
    context = nullcontext()
    if args.cupti_dll:
        from .cuda_overlap_trace import CuptiTrace

        context = CuptiTrace(args.cupti_dll, args.trace_output)
    with context as capture:
        _run_cases(args, torch, device, capture)


def _run_cases(args, torch, device, capture):
    from memt_stack.matrix_memory import AffineOperation, LayoutDescriptor, MatrixDescriptor

    def measure(data, descriptor, *, label, **kwargs):
        window = capture.window(label, data.nbytes) if capture is not None else nullcontext()
        with window:
            return run_once(
                data, descriptor, device=device, trace_label=label if args.trace else None, **kwargs
            )

    data = np.arange(2048 * 2048, dtype=np.float32).reshape(2048, 2048)
    descriptor = MatrixDescriptor(
        dtype="float32",
        shape=data.shape,
        page_shape=(64, 64),
        layout=LayoutDescriptor("overlap-cuda", (0, 1), 0),
    )
    page_bytes = 64 * 64 * np.dtype("float32").itemsize
    pool_bytes = 64 * 1024  # 2 x (input Page + output Page) = 64 KiB.

    times = {"sequential": [], "overlapped": []}
    reports = {}
    for repeat in range(args.repeats):
        for overlapped in (False, True) if repeat % 2 == 0 else (True, False):
            mode = "overlapped" if overlapped else "sequential"
            elapsed, report = measure(
                data,
                descriptor,
                overlapped=overlapped,
                pool_bytes=pool_bytes,
                page_bytes=page_bytes,
                label=f"memt_stack.matrix_memory.affine.{mode}.{repeat}",
            )
            times[mode].append(elapsed)
            reports[mode] = report
    sequential_seconds = median(times["sequential"])
    overlap_seconds = median(times["overlapped"])

    print("CUDA DEVICE:", torch.cuda.get_device_name(device))
    print("CUDA/PYTORCH:", torch.version.cuda, torch.__version__)
    print("MATRIX_BYTES:", data.nbytes)
    print("DEVICE_POOL_BYTES:", pool_bytes)
    print("AFFINE_SECONDS_BY_RUN:", times)
    print("SEQUENTIAL_SECONDS:", sequential_seconds)
    print("OVERLAPPED_SECONDS:", overlap_seconds)
    print("SPEEDUP:", sequential_seconds / overlap_seconds if overlap_seconds else None)
    print("SEQUENTIAL_REPORT:", reports["sequential"])
    overlap_report = reports["overlapped"]
    print("OVERLAPPED_REPORT:", overlap_report)
    assert overlap_report.overlap_enabled is True
    assert overlap_report.pipeline_depth == 2
    print("REAL CUDA OVERLAPPED STREAMING CORRECTNESS PASSED")

    if args.trace or capture is not None:

        class AffineWithDiagnosticKernel(AffineOperation):
            def process_tile(self, inputs, output, workspace, tile, stream):
                torch.cuda._sleep(50_000_000)
                return super().process_tile(inputs, output, workspace, tile, stream)

        # This artificial kernel widens the capture window without adding a
        # DevicePool allocation. Its runtime is excluded from the affine results.
        diagnostic_data = data[:1024, :1024].copy()
        diagnostic_descriptor = MatrixDescriptor(
            dtype="float32",
            shape=diagnostic_data.shape,
            page_shape=(128, 128),
            layout=descriptor.layout,
        )
        diagnostic_page_bytes = 128 * 128 * data.itemsize
        for overlapped in (False, True):
            mode = "overlapped" if overlapped else "sequential"
            measure(
                diagnostic_data,
                diagnostic_descriptor,
                overlapped=overlapped,
                pool_bytes=4 * diagnostic_page_bytes,
                page_bytes=diagnostic_page_bytes,
                label=f"memt_stack.matrix_memory.diagnostic.{mode}",
                operation=AffineWithDiagnosticKernel(scale=0.75, bias=-1.5),
            )
        print("CUDA TRACE DIAGNOSTIC CORRECTNESS PASSED")


if __name__ == "__main__":
    main()
