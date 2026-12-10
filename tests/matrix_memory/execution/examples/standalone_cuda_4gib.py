"""Verify the standalone CUDA runtime with a 4 GiB matrix and 1 GiB device pool."""

import json
from dataclasses import asdict

import numpy as np

from memt_stack.matrix_memory import (
    AffineOperation,
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
)


def main():
    import torch

    side, row_stride = 32768, 9
    page_shape = (1024, 4096)
    # Synthetic input with distinct rows and columns, without a 4 GiB Host allocation.
    axis = np.arange((side - 1) * row_stride + side, dtype=np.float32)
    data = np.lib.stride_tricks.sliding_window_view(axis, side)[::row_stride]
    descriptor = MatrixDescriptor(
        "float32", data.shape, page_shape, LayoutDescriptor("logical-c", (0, 1), 0)
    )
    budget = ResourceBudget(
        device_bytes=1 << 30,
        host_payload_bytes=256 << 20,
        pinned_bytes=64 << 20,
        storage_bytes=10 << 30,
    )
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    with Runtime.open(device="cuda:0", budget=budget) as runtime:
        source = runtime.create_matrix(descriptor, data)
        print(
            f"Imported {descriptor.logical_nbytes} bytes as {descriptor.page_count} Pages",
            flush=True,
        )
        with source.snapshot() as original:
            transformed = runtime.map(AffineOperation(2, 1), source, destination=source)
            report = transformed.report
            assert report.committed and report.overlap_enabled
            assert report.tiles_processed == descriptor.page_count
            assert (
                report.candidate_payload_bytes_written
                == report.published_payload_bytes
                == descriptor.logical_nbytes
            )
            print("TRANSFORM:", json.dumps(asdict(report)), flush=True)
            count = 0
            for region, payload in source.iter_pages():
                slices = tuple(slice(a, b) for a, b in zip(region.starts, region.stops))
                np.testing.assert_array_equal(payload, data[slices] * 2 + 1)
                count += 1
            assert count == descriptor.page_count
            for coordinate in ((0, 0), tuple(axis - 1 for axis in descriptor.page_grid)):
                region = descriptor.page_valid_region(coordinate)
                slices = tuple(slice(a, b) for a, b in zip(region.starts, region.stops))
                np.testing.assert_array_equal(source.read(region, snapshot=original), data[slices])
            total = runtime.reduce(source)
            expected = (row_stride + 1) * side**2 * (side - 1) + side**2
            assert total.value == expected
            print("REDUCTION:", json.dumps(asdict(total.report)), flush=True)
            print("SUM:", total.value, flush=True)
        runtime.collect_garbage()
        assert runtime.stats().disk_bytes == descriptor.logical_nbytes
        print("4 GiB STANDALONE CUDA PASSED", flush=True)


if __name__ == "__main__":
    main()
