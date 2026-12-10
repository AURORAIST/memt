import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from memt_stack.matrix_memory import (
    AddOperation,
    AffineOperation,
    BytearrayDeviceBackend,
    DevicePool,
    LayoutDescriptor,
    MatrixDescriptor,
    OverlappedStreamingExecutor,
    Region,
    Runtime,
    StreamingExecutionError,
    StreamingExecutor,
    StreamingPlanError,
)
from memt_stack.matrix_memory.storage.staging import StagingStore


def backends():
    yield "bytearray", BytearrayDeviceBackend()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        yield "cuda", None


def descriptor(dtype="float32", *, size=2, page=1):
    return MatrixDescriptor(dtype, (size,), (page,), LayoutDescriptor("test", (0,), 0))


@contextmanager
def executor_for(backend, *, capacity=2048, executor_type=StreamingExecutor):
    pool = DevicePool(capacity, backend=backend, alignment=256 if backend is None else 1)
    runtime = Runtime(
        64, device_pool=pool, device_cache_bytes=min(32, capacity), owns_device_pool=True
    )
    try:
        with executor_type(runtime) as executor:
            yield runtime, executor
    finally:
        runtime.close(wait=True)


class Step9CorrectnessTests(unittest.TestCase):
    executor_type = StreamingExecutor
    depth = 1

    def make_executor(self, backend, **kwargs):
        return executor_for(backend, executor_type=self.executor_type, **kwargs)

    def test_narrow_output_cast_happens_once_and_workspace_is_budgeted(self):
        for name, backend in backends():
            with self.subTest(backend=name), self.make_executor(backend) as (runtime, executor):
                source = runtime.create_matrix(descriptor(), [1.0004, 1.0004])
                other = runtime.create_matrix(descriptor(), [0.0004, 0.0004])
                output_desc = descriptor("float16")
                added = executor.transform(
                    (source, other), AddOperation(), output_descriptor=output_desc
                )
                affine = executor.transform(
                    source, AffineOperation(1.0, 0.0004), output_descriptor=output_desc
                )
                expected = (source.read() + other.read()).astype(np.float16)
                for result in (added, affine):
                    np.testing.assert_array_equal(result.handle.read(), expected)
                    self.assertEqual(result.report.workspace_bytes_per_tile, 4)

        with self.make_executor(BytearrayDeviceBackend(), capacity=14 * self.depth - 1) as (
            runtime,
            executor,
        ):
            source = runtime.create_matrix(descriptor(), [1.0004] * 2)
            other = runtime.create_matrix(descriptor(), [0.0004] * 2)
            with self.assertRaises(StreamingPlanError):
                executor.transform((source, other), AddOperation(), output_descriptor=output_desc)
            self.assertEqual(runtime.object_store.count(), 2)

    def test_mixed_inputs_and_wider_output_use_common_dtype(self):
        for name, backend in backends():
            with self.subTest(backend=name), self.make_executor(backend) as (runtime, executor):
                left = runtime.create_matrix(descriptor("int32"), [16777217, -16777217])
                right = runtime.create_matrix(descriptor(), [0.25, 0.25])
                output_desc = descriptor("float64")
                added = executor.transform(
                    (left, right), AddOperation(), output_descriptor=output_desc
                )
                np.testing.assert_array_equal(added.handle.read(), [16777217.25, -16777216.75])
                scale = 1 + 2**-40
                mapped = executor.transform(
                    right, AffineOperation(scale, 0.0), output_descriptor=output_desc
                )
                np.testing.assert_array_equal(
                    mapped.handle.read(), right.read().astype("float64") * scale
                )

    def test_integer_affine_preserves_low_bits_and_wraps_signed_overflow(self):
        data = [2**53, 2**63 - 1]
        for name, backend in backends():
            with self.subTest(backend=name), self.make_executor(backend) as (runtime, executor):
                source = runtime.create_matrix(descriptor("int64"), data)
                mapped = executor.transform(source, AffineOperation(2.0, 1.0))
                np.testing.assert_array_equal(mapped.handle.read(), [2**54 + 1, -1])

    def test_integer_sum_stays_exact_through_tile_and_global_overflow(self):
        data = [2**53, 1, 2**63 - 1, 2**63 - 1]
        for name, backend in backends():
            with self.subTest(backend=name), self.make_executor(backend) as (runtime, executor):
                source = runtime.create_matrix(descriptor("int64", size=4, page=2), data)
                result = executor.reduce(source)
                self.assertIs(type(result.value), int)
                self.assertEqual(result.value, sum(data))
                booleans = runtime.create_matrix(descriptor("bool", page=2), [True, False])
                self.assertEqual(executor.reduce(booleans).value, 1)

    def test_reducer_rejects_borrowed_partials_and_accepts_owned_host_arrays(self):
        class ArrayPartial:
            workspace_bytes = 4

            def __init__(self, kind):
                self.kind = kind

            def initial(self):
                return []

            def consume_tile(self, page, workspace, tile, stream):
                if self.kind == "page":
                    return {"values": [page[:1]]}
                if self.kind == "workspace":
                    return {"values": [workspace[:1]]}
                snapshot = page.copy() if isinstance(page, np.ndarray) else page.cpu().numpy()
                return {"values": [snapshot]}

            def combine(self, accumulator, partial):
                return accumulator + partial["values"]

        for name, backend in backends():
            with self.subTest(backend=name), self.make_executor(backend) as (runtime, executor):
                source = runtime.create_matrix(descriptor(), [1.0, 2.0])
                for kind in ("page", "workspace"):
                    with self.assertRaisesRegex(StreamingExecutionError, "borrow|detached host"):
                        executor.reduce(source, ArrayPartial(kind))
                    self.assertEqual(runtime.stats().device_residency.active_page_leases, 0)
                result = executor.reduce(source, ArrayPartial("owned"))
                np.testing.assert_array_equal(np.concatenate(result.value), [1.0, 2.0])

    def test_input_snapshots_block_publication_until_all_inputs_are_captured(self):
        with self.make_executor(BytearrayDeviceBackend()) as (runtime, executor):
            left = runtime.create_matrix(descriptor(), [1, 1])
            right = runtime.create_matrix(descriptor(), [10, 10])
            with left.begin_transaction() as first, right.begin_transaction() as second:
                first.write(Region.full((2,)), [2, 2])
                second.write(Region.full((2,)), [20, 20])

                def publish_if_unlocked():
                    if runtime._metadata_lock.acquire(blocking=False):
                        try:
                            first.commit()
                            second.commit()
                        finally:
                            runtime._metadata_lock.release()

                original_snapshot = left.snapshot
                with ThreadPoolExecutor(max_workers=1) as writer:

                    def snapshot_then_try_to_publish():
                        snapshot = original_snapshot()
                        writer.submit(publish_if_unlocked).result(timeout=5)
                        return snapshot

                    with patch.object(left, "snapshot", side_effect=snapshot_then_try_to_publish):
                        result = executor.transform((left, right), AddOperation())
                np.testing.assert_array_equal(result.handle.read(), [11, 11])

    def test_duplicate_handles_share_a_snapshot(self):
        with self.make_executor(BytearrayDeviceBackend()) as (runtime, executor):
            source = runtime.create_matrix(descriptor(), [1, 2])
            alias = runtime.open_matrix(source.object_id)
            with patch.object(alias, "snapshot", side_effect=AssertionError("duplicate Snapshot")):
                result = executor.transform((source, alias), AddOperation())
            np.testing.assert_array_equal(result.handle.read(), [2, 4])

    def test_cleanup_error_after_cas_keeps_the_commit_result(self):
        original_close = StagingStore.close

        def close_then_fail(store):
            original_close(store)
            raise OSError("injected staging cleanup failure")

        with self.make_executor(BytearrayDeviceBackend()) as (runtime, executor):
            source = runtime.create_matrix(descriptor(), [1, 2])
            for destination in (None, source):
                with self.subTest(existing=destination is not None):
                    with patch.object(StagingStore, "close", close_then_fail):
                        result = executor.transform(
                            source, AffineOperation(2, 0), destination=destination
                        )
                    self.assertTrue(result.report.committed)
                    self.assertEqual(result.report.commit_generation, 1)
                    self.assertIn(
                        "injected staging cleanup failure", result.report.cleanup_errors[0]
                    )
                    np.testing.assert_array_equal(result.handle.read(), [2, 4])

    def test_commit_failure_before_cas_preserves_old_root(self):
        with self.make_executor(BytearrayDeviceBackend()) as (runtime, executor):
            source = runtime.create_matrix(descriptor(), [1, 2])
            original_root = runtime.object_store.get(source.object_id).published_manifest_id
            with patch.object(
                runtime.object_store,
                "compare_and_swap_root",
                side_effect=OSError("injected publish failure"),
            ):
                with self.assertRaisesRegex(OSError, "injected publish failure"):
                    executor.transform(source, AffineOperation(2, 0), destination=source)
            self.assertEqual(
                runtime.object_store.get(source.object_id).published_manifest_id, original_root
            )
            np.testing.assert_array_equal(source.read(), [1, 2])

    def test_second_tile_kernel_failure_rolls_back_on_each_backend(self):
        class FailSecondTile(AffineOperation):
            def process_tile(self, inputs, output, workspace, tile, stream):
                super().process_tile(inputs, output, workspace, tile, stream)
                if tile.coordinate == (1,):
                    raise RuntimeError("failure after second tile kernel submission")

        for name, backend in backends():
            with self.subTest(backend=name), self.make_executor(backend) as (runtime, executor):
                source = runtime.create_matrix(descriptor(), [1, 2])
                with source.snapshot() as original:
                    with self.assertRaisesRegex(
                        (RuntimeError, StreamingExecutionError),
                        "failure after second tile kernel submission",
                    ):
                        executor.transform(source, FailSecondTile(2, 1), destination=source)
                    with source.snapshot() as after:
                        self.assertEqual(after.manifest_id, original.manifest_id)
                    np.testing.assert_array_equal(source.read(), [1, 2])
                    self.assertEqual(runtime.stats().device_residency.active_page_leases, 0)
                    self.assertEqual(runtime.device_pool.stats().active_leases, 0)


class OverlappedCorrectnessTests(Step9CorrectnessTests):
    executor_type = OverlappedStreamingExecutor
    depth = 2


if __name__ == "__main__":
    unittest.main()
