"""CPU reference example for the v1.0 two-slot streaming pipeline.

This validates bounded staging ownership and pipeline scheduling. It does not
simulate CUDA transfer/compute overlap.
"""
import numpy as np

from memt_stack.matrix_memory import (
    AffineOperation,
    BytearrayDeviceBackend,
    DevicePool,
    LayoutDescriptor,
    MatrixDescriptor,
    OverlappedStreamingExecutor,
    Runtime,
)


def main():
    data = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    descriptor = MatrixDescriptor(
        dtype="float32",
        shape=data.shape,
        page_shape=(8, 8),
        layout=LayoutDescriptor("overlap-cpu", (0, 1), 0),
    )
    # One input + one output per in-flight slot; two slots are budgeted.
    page_bytes = 8 * 8 * np.dtype("float32").itemsize
    pool = DevicePool(
        4 * page_bytes,
        backend=BytearrayDeviceBackend(),
        alignment=1,
    )
    runtime = Runtime(
        working_set_bytes=1024,
        device_pool=pool,
        device_cache_bytes=2 * page_bytes,
        owns_device_pool=False,
    )
    try:
        source = runtime.create_matrix(descriptor, data)
        with OverlappedStreamingExecutor(runtime) as executor:
            result = executor.transform(
                source, AffineOperation(scale=1.25, bias=2.0)
            )
        expected = data * 1.25 + 2.0
        np.testing.assert_array_equal(result.handle.read(), expected)
        assert result.report.pipeline_depth == 2
        assert result.report.peak_pool_allocated_bytes <= pool.capacity_bytes
        assert result.report.tiles_processed == descriptor.page_count
        print("SOURCE_BYTES:", data.nbytes)
        print("DEVICE_POOL_BYTES:", pool.capacity_bytes)
        print("REPORT:", result.report)
        print("CPU REFERENCE OVERLAP PIPELINE PASSED (synchronous backend)")
    finally:
        runtime.close()
        pool.close()


if __name__ == "__main__":
    main()
