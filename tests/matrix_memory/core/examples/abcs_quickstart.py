import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Region, Runtime


def descriptor(data, page_shape):
    return MatrixDescriptor(
        dtype=str(data.dtype),
        shape=tuple(data.shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor(
            layout_id="logical-c-order",
            axis_order=tuple(range(data.ndim)),
            layout_epoch=0,
        ),
    )


def main():
    runtime = Runtime()
    try:
        # A — fixed-shape full overwrite.
        a0 = np.arange(24, dtype=np.float32).reshape(4, 6)
        a = runtime.create_matrix(descriptor(a0, (2, 3)), a0)
        old_a = a.snapshot()
        a1 = np.full_like(a0, 7)
        with a.begin_transaction() as tx:
            tx.overwrite(a1)
            a_result = tx.commit()
        np.testing.assert_array_equal(a.read(), a1)
        np.testing.assert_array_equal(a.read(snapshot=old_a), a0)
        old_a.close()
        print(
            "A/full-overwrite:",
            f"generation={a_result.generation}",
            f"changed_pages={a_result.changed_pages}",
            f"reused_pages={a_result.reused_pages}",
        )

        # B — append along axis 0, including a partial boundary Page.
        b0 = np.arange(15, dtype=np.float32).reshape(3, 5)
        b = runtime.create_matrix(descriptor(b0, (4, 3)), b0)
        b_append = np.full((2, 5), 100, dtype=np.float32)
        b_expected = np.concatenate([b0, b_append], axis=0)
        with b.begin_transaction() as tx:
            tx.append(axis=0, data=b_append)
            b_result = tx.commit()
        np.testing.assert_array_equal(b.read(), b_expected)
        print(
            "B/append:",
            f"shape={b.descriptor().shape}",
            f"changed_pages={b_result.changed_pages}",
            f"reused_pages={b_result.reused_pages}",
        )

        # C — sparse point update and a dense region update through the same Core.
        c0 = np.zeros((6, 6, 4), dtype=np.float32)
        c = runtime.create_matrix(descriptor(c0, (3, 3, 2)), c0)
        coords = np.array([[0, 0, 0], [5, 5, 3], [2, 4, 1]], dtype=np.int64)
        values = np.array([1, 2, 3], dtype=np.float32)
        c_expected = c0.copy()
        for coordinate, value in zip(coords, values):
            c_expected[tuple(coordinate)] = value
        c_expected[1:3, 1:3, 1:3] = 9
        with c.begin_transaction() as tx:
            tx.write_sparse(coords, values)
            tx.write(Region((1, 1, 1), (3, 3, 3)), np.full((2, 2, 2), 9, np.float32))
            c_result = tx.commit()
        np.testing.assert_array_equal(c.read(), c_expected)
        print(
            "C/sparse+region:",
            f"changed_pages={c_result.changed_pages}",
            f"reused_pages={c_result.reused_pages}",
        )

        print("ALL A/B/C REFERENCE CHECKS PASSED")
        print("Runtime stats:", runtime.stats())
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
