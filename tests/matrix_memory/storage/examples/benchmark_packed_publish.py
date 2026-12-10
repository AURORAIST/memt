"""Compare per-Page and packed publication with the same CUDA workload."""

import argparse
import json
from statistics import median

import numpy as np

from memt_stack.matrix_memory import (
    AffineOperation,
    DevicePool,
    LayoutDescriptor,
    MatrixDescriptor,
    OverlappedStreamingExecutor,
    ResourceBudget,
    Runtime,
)


def run_once(data, descriptor, packed):
    capacity = 64 << 10
    if packed:
        budget = ResourceBudget(
            device_bytes=capacity,
            host_payload_bytes=(2 << 20) + capacity,
            pinned_bytes=capacity,
            storage_bytes=128 << 20,
        )
        runtime = Runtime.open(device="cuda:0", budget=budget)
    else:
        pool = DevicePool(capacity)
        runtime = Runtime(1 << 20, device_pool=pool, owns_device_pool=True)

    with runtime:
        source = runtime.create_matrix(descriptor, data)
        operation = AffineOperation(0.75, -1.5)
        if packed:
            result = runtime.map(operation, source, execution="overlapped")
        else:
            with OverlappedStreamingExecutor(runtime) as executor:
                result = executor.transform(source, operation)
        expected = data * 0.75 - 1.5
        if packed:
            for region, page in result.handle.iter_pages():
                slices = tuple(slice(a, b) for a, b in zip(region.starts, region.stops))
                np.testing.assert_array_equal(page, expected[slices])
            assert result.report.candidate_payload_bytes_written == data.nbytes
            assert result.report.published_payload_bytes == data.nbytes
        else:
            np.testing.assert_array_equal(result.handle.read(), expected)
        assert result.report.overlap_enabled
        return {
            "elapsed_seconds": result.report.elapsed_seconds,
            "commit_seconds": result.report.commit_seconds,
            "max_pool_bytes": result.report.peak_pool_allocated_bytes,
            "backing_files": len(list(runtime.disk_store.directory.iterdir())),
        }


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.zeros(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    data = np.arange(2048**2, dtype=np.float32).reshape(2048, 2048)
    descriptor = MatrixDescriptor(
        "float32", data.shape, (64, 64), LayoutDescriptor("logical-c", (0, 1), 0)
    )
    reports = {"per_page": [], "packed": []}
    for index in range(args.repeats):
        order = (False, True) if index % 2 == 0 else (True, False)
        for packed in order:
            mode = "packed" if packed else "per_page"
            report = run_once(data, descriptor, packed)
            reports[mode].append(report)
            print(f"{mode} run {index + 1}: {json.dumps(report)}", flush=True)
    for name, items in reports.items():
        print(
            f"{name} median: total={median(item['elapsed_seconds'] for item in items):.3f}s "
            f"commit={median(item['commit_seconds'] for item in items):.3f}s"
        )


if __name__ == "__main__":
    main()
