import numpy as np

from memt_stack.matrix_memory import BytearrayDeviceBackend, DevicePool


def main():
    # CPU test backend exercises allocator semantics without requiring CUDA.
    pool = DevicePool(
        4096,
        backend=BytearrayDeviceBackend(),
        alignment=256,
    )
    try:
        with pool.allocate(64, owner="tenant-a") as first:
            values = np.arange(16, dtype=np.float32)
            first.write(values)
            round_trip = np.frombuffer(first.read(), dtype=np.float32)
            np.testing.assert_array_equal(round_trip, values)

            typed_view = first.view("float32", (4, 4))
            typed_view[0, :] = -1
            np.testing.assert_array_equal(
                np.frombuffer(first.read(), dtype=np.float32)[:4],
                np.full(4, -1, dtype=np.float32),
            )

            second = pool.allocate(128, owner="tenant-b")
            print("First allocation:", first)
            print("Second allocation:", second)
            second.close()

        print("After release:", pool.stats())
        assert pool.stats().allocated_bytes == 0
        assert pool.stats().largest_free_block == 4096
        print("DEVICE POOL EXAMPLE PASSED")
    finally:
        pool.close()


if __name__ == "__main__":
    main()
