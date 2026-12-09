"""End-to-end CPU reference example for PageVersion -> DevicePool residency.

BytearrayDeviceBackend is a deterministic allocator/transfer test backend,
not a GPU simulator. The same Runtime and residency APIs use TorchCudaBackend
when a real CUDA DevicePool is supplied.
"""

import numpy as np

from memt_stack.matrix_memory import (
    BytearrayDeviceBackend,
    DevicePool,
    LayoutDescriptor,
    MatrixDescriptor,
    Runtime,
)


def main():
    source = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
    descriptor = MatrixDescriptor(
        dtype="float32",
        shape=source.shape,
        page_shape=(2, 2),
        layout=LayoutDescriptor("logical-c", (0, 1), 0),
    )

    pool = DevicePool(64, backend=BytearrayDeviceBackend(), alignment=1)
    runtime = Runtime(
        working_set_bytes=32,
        device_pool=pool,
        device_cache_bytes=64,
        owns_device_pool=True,
    )
    try:
        handle = runtime.create_matrix(descriptor, source)

        # Materialize one immutable PageVersion in the bounded device cache.
        replica = handle.prefetch_device_page((0, 0))
        print("Prefetched replica:", replica)

        # Acquire both logical and physical protection while a device consumer
        # uses the Page. The CPU test backend executes synchronously.
        with handle.lease_device_page((0, 0), owner="example-consumer") as lease:
            page_view = lease.view()
            np.testing.assert_array_equal(page_view, source[:2, :2])

        # Readback is synchronous and verifies the immutable Page checksum.
        restored_page = handle.read_device_page((0, 0))
        np.testing.assert_array_equal(restored_page, source[:2, :2])

        # Commit a new matrix version. The old PageVersion can be retired once
        # no Snapshot/Lease references it; its device replica is invalidated too.
        with handle.begin_transaction() as tx:
            tx.overwrite(source + 10)
            tx.commit()
        gc_report = runtime.collect_garbage()
        np.testing.assert_array_equal(handle.read(), source + 10)

        print("GC:", gc_report)
        print("Residency:", runtime.stats().device_residency)
        print("PAGE RESIDENCY EXAMPLE PASSED")
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
