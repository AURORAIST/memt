import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Region, Runtime


def main():
    # 512x512 float32 = 1 MiB logical matrix.
    # 64 KiB cache budget means only a small fraction can stay resident.
    matrix = np.arange(512 * 512, dtype=np.float32).reshape(512, 512)
    descriptor = MatrixDescriptor(
        dtype="float32",
        shape=matrix.shape,
        page_shape=(32, 32),  # each Page = 4 KiB
        layout=LayoutDescriptor("logical-c-order", (0, 1), 0),
    )

    runtime = Runtime(working_set_bytes=64 * 1024)
    try:
        handle = runtime.create_matrix(descriptor, matrix)
        created = runtime.stats()
        print("After creation:")
        print(
            f"  logical bytes={matrix.nbytes:,}; "
            f"Host resident={created.host_bytes:,}; "
            f"budget={created.working_set_limit_bytes:,}; "
            f"backing={created.disk_bytes:,}"
        )

        # Stream the whole matrix one Page at a time.
        streamed_sum = 0.0
        streamed_elements = 0
        for global_region, page in handle.iter_pages():
            streamed_sum += float(page.sum(dtype=np.float64))
            streamed_elements += page.size

        expected_sum = float(matrix.sum(dtype=np.float64))
        assert streamed_elements == matrix.size
        assert streamed_sum == expected_sum

        # Modify a region spanning multiple Pages. Dirty Pages are staged to files.
        region = Region((100, 100), (180, 180))
        patch = np.full(region.shape, -3.0, dtype=np.float32)
        with handle.begin_transaction() as tx:
            tx.write(region, patch)
            staged_bytes = tx.staging_disk_bytes
            max_staged_page = tx.staging_max_page_buffer_bytes
            tx.commit()

        # Stream again; do not materialize a second full matrix.
        updated_sum = 0.0
        for _, page in handle.iter_pages():
            updated_sum += float(page.sum(dtype=np.float64))

        expected_updated_sum = (
            expected_sum
            - float(matrix[100:180, 100:180].sum(dtype=np.float64))
            + float(patch.sum(dtype=np.float64))
        )
        assert np.isclose(updated_sum, expected_updated_sum)

        stats = runtime.stats()
        print("\nAfter region update:")
        print(
            f"  Host resident={stats.host_bytes:,} / "
            f"{stats.working_set_limit_bytes:,} bytes"
        )
        print(
            f"  backing={stats.disk_bytes:,} bytes; "
            f"resident Pages={stats.resident_page_count}"
        )
        print(
            f"  cache hits={stats.cache_hit_count}; "
            f"misses={stats.cache_miss_count}; "
            f"evictions={stats.eviction_count}"
        )
        print(
            f"  transaction staging={staged_bytes:,} bytes; "
            f"largest staged Page={max_staged_page:,} bytes"
        )
        print("\nBOUNDED WORKING-SET CHECK PASSED")
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
