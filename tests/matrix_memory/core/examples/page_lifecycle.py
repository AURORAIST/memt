import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Runtime


def main():
    source = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
    descriptor = MatrixDescriptor(
        dtype="float32",
        shape=source.shape,
        page_shape=(2, 2),
        layout=LayoutDescriptor("logical-c-order", (0, 1), 0),
    )

    runtime = Runtime(working_set_bytes=16)  # one 2x2 float32 Page
    old_snapshot = None
    old_lease = None
    try:
        handle = runtime.create_matrix(descriptor, source)
        old_snapshot = handle.snapshot()
        old_lease = handle.lease_page(
            (0, 0), snapshot=old_snapshot, owner="example-reader"
        )
        old_page_version_id = old_lease.page_version_id

        replacement = source + 100
        with handle.begin_transaction() as tx:
            tx.overwrite(replacement)
            tx.commit()

        # The old Snapshot is still a root, so its PageVersions remain readable.
        first_gc = runtime.collect_garbage()
        assert first_gc.page_versions_reclaimed == 0
        np.testing.assert_array_equal(
            handle.read(snapshot=old_snapshot), source
        )

        # Close the Snapshot, but keep one physical PageLease alive.
        old_snapshot.close()
        second_gc = runtime.collect_garbage()
        assert second_gc.page_versions_deferred == 1
        assert second_gc.page_versions_reclaimed == 15
        assert runtime.lifecycle.state(old_page_version_id) == "RETIRING"
        np.testing.assert_array_equal(old_lease.read(), source[:2, :2])

        # Final Lease release completes deferred physical reclamation.
        old_lease.close()
        assert runtime.lifecycle.state(old_page_version_id) == "UNREGISTERED"

        third_gc = runtime.collect_garbage()
        np.testing.assert_array_equal(handle.read(), replacement)

        print("First GC:", first_gc)
        print("Second GC:", second_gc)
        print("Third GC:", third_gc)
        print("Lifecycle metrics:", runtime.stats())
        print("PAGE LIFECYCLE EXAMPLE PASSED")
    finally:
        if old_lease is not None and not old_lease.closed:
            old_lease.close()
        if old_snapshot is not None and not old_snapshot.closed:
            old_snapshot.close()
        runtime.close()


if __name__ == "__main__":
    main()
