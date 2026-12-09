"""CPU reference example: process a matrix much larger than the DevicePool."""

import numpy as np

from memt_stack.matrix_memory import (
    AffineOperation,
    BytearrayDeviceBackend,
    DevicePool,
    LayoutDescriptor,
    MatrixDescriptor,
    Runtime,
    StreamingExecutor,
    SumReducer,
)


def main():
    source_array = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
    descriptor = MatrixDescriptor(
        dtype="float32",
        shape=source_array.shape,
        page_shape=(4, 4),
        layout=LayoutDescriptor("logical-c", (0, 1), 0),
    )

    # One 4x4 float32 input Page (64 B) + one output Page (64 B).
    # The complete matrix is 4 KiB, 32 times larger than this 128 B pool.
    pool = DevicePool(128, backend=BytearrayDeviceBackend(), alignment=1)
    runtime = Runtime(
        working_set_bytes=256,
        device_pool=pool,
        device_cache_bytes=64,
        owns_device_pool=False,
    )
    try:
        source = runtime.create_matrix(descriptor, source_array)
        with StreamingExecutor(runtime) as executor:
            transformed = executor.transform(
                source, AffineOperation(scale=2.0, bias=1.0)
            )
            queried = executor.reduce(source, SumReducer())

        expected = source_array * 2.0 + 1.0
        np.testing.assert_array_equal(transformed.handle.read(), expected)
        assert queried.value == float(np.sum(source_array, dtype=np.float64))
        assert transformed.report.peak_pool_allocated_bytes <= pool.capacity_bytes
        assert transformed.report.tiles_processed == descriptor.page_count

        print("TRANSFORM REPORT:", transformed.report)
        print("REDUCTION REPORT:", queried.report)
        print("SOURCE_BYTES:", source_array.nbytes)
        print("DEVICE_POOL_BYTES:", pool.capacity_bytes)
        print("SEQUENTIAL STREAMING CPU REFERENCE PASSED")
    finally:
        runtime.close()
        pool.close()


if __name__ == "__main__":
    main()
