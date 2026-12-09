"""Bounded two-slot scheduling and transaction semantics on CPU test backend."""
import unittest
import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.errors import StreamingPlanError
from memt_stack.matrix_memory.execution.page_output_plan import BoundSource, PageOutputPlan, ReadRegion
from memt_stack.matrix_memory.execution.page_output_pipeline import execute_page_output_pipeline


class Policy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class PipelineTests(unittest.TestCase):
    def test_selected_pages_staged_without_publication(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=4096)) as rt:
            desc = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            initial = np.arange(8, dtype=np.float32)
            handle = rt.create_matrix(desc, initial)
            with handle.snapshot() as old, handle.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(handle, tx.base_snapshot),), desc, Policy())
                def kernel(inputs, out, scratch, tile, stream):
                    self.assertFalse(inputs.pages[0].flags.writeable)
                    with self.assertRaisesRegex(RuntimeError, "active device pipeline"):
                        tx.commit()
                    np.add(inputs.pages[0], 10, out=out)
                report = execute_page_output_pipeline(tx, plan, kernel, coordinates=((0,), (2,)))
                self.assertEqual(report.depth, 2)
                self.assertEqual(report.tile_count, 2)
                np.testing.assert_array_equal(handle.read(), initial)
                tx.commit()
                expected = initial.copy()
                expected[:2] += 10
                expected[4:6] += 10
                np.testing.assert_array_equal(handle.read(), expected)
                np.testing.assert_array_equal(handle.read(snapshot=old), initial)

    def test_pipeline_candidates_adopt_same_allocations_without_h2d(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=4096)) as rt:
            rt.retain_backed_outputs = True
            desc = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            initial = np.arange(8, dtype=np.float32)
            handle = rt.create_matrix(desc, initial)
            manager = rt.device_residency
            with handle.snapshot() as old, handle.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(handle, tx.base_snapshot),), desc, Policy())

                def kernel(inputs, out, scratch, tile, stream):
                    np.add(inputs.pages[0], 10, out=out)

                report = execute_page_output_pipeline(
                    tx, plan, kernel, coordinates=((0,), (2,))
                )
                self.assertEqual(report.depth, 2)
                retained = {
                    key.coordinate: (record.buffer.allocation_id, record.buffer.generation)
                    for key, record in manager._backed_candidates.items()
                    if key.transaction_id == tx.transaction_id
                }
                self.assertEqual(set(retained), {(0,), (2,)})
                self.assertEqual(manager.stats().retained_candidate_count, 2)
                uploads_after_pipeline = manager.stats().upload_count
                result = tx.commit()
                self.assertTrue(result.committed)
                self.assertEqual(result.cleanup_errors, ())
                self.assertEqual(manager.stats().upload_count, uploads_after_pipeline)

                for coordinate, (allocation_id, generation) in retained.items():
                    with handle.lease_device_page(coordinate) as lease:
                        self.assertEqual(lease.allocation_id, allocation_id)
                        self.assertEqual(lease.allocation_generation, generation)
                self.assertEqual(manager.stats().upload_count, uploads_after_pipeline)
                expected = initial.copy()
                expected[:2] += 10
                expected[4:6] += 10
                np.testing.assert_array_equal(handle.read(), expected)
                np.testing.assert_array_equal(handle.read(snapshot=old), initial)

            self.assertEqual(manager.stats().retained_candidate_count, 0)
            self.assertEqual(manager.stats().adopted_candidate_count, 2)

    def test_pipeline_retained_candidate_is_released_when_later_tile_fails(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=4096)) as rt:
            rt.retain_backed_outputs = True
            desc = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            initial = np.zeros(8, dtype=np.float32)
            handle = rt.create_matrix(desc, initial)
            manager = rt.device_residency
            with handle.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(handle, tx.base_snapshot),), desc, Policy())

                def kernel(inputs, out, scratch, tile, stream):
                    out.fill(7)
                    if tile.coordinate == (2,):
                        raise ValueError("injected later Flight failure")

                with self.assertRaisesRegex(ValueError, "later Flight"):
                    execute_page_output_pipeline(
                        tx, plan, kernel, coordinates=((0,), (1,), (2,))
                    )
                self.assertEqual(manager.stats().retained_candidate_count, 1)
                tx.rollback()
                self.assertEqual(manager.stats().retained_candidate_count, 0)
            np.testing.assert_array_equal(handle.read(), initial)

    def test_pipeline_stage_rewrite_invalidates_retained_receipt(self):
        from memt_stack.matrix_memory import Region

        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=4096)) as rt:
            rt.retain_backed_outputs = True
            desc = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            initial = np.zeros(8, dtype=np.float32)
            handle = rt.create_matrix(desc, initial)
            manager = rt.device_residency
            with handle.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(handle, tx.base_snapshot),), desc, Policy())

                def kernel(inputs, out, scratch, tile, stream):
                    out.fill(4)

                execute_page_output_pipeline(tx, plan, kernel, coordinates=((0,),))
                self.assertEqual(manager.stats().retained_candidate_count, 1)
                tx.write(Region((0,), (2,)), np.full(2, 9, dtype=np.float32))
                self.assertEqual(manager.stats().retained_candidate_count, 0)
                result = tx.commit()
                self.assertTrue(result.committed)
                self.assertEqual(manager.stats().adopted_candidate_count, 0)
            expected = initial.copy()
            expected[:2] = 9
            np.testing.assert_array_equal(handle.read(), expected)

    def test_second_tile_failure_aborts_first_and_previous_staging(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=4096)) as rt:
            desc = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            initial = np.zeros(8, dtype=np.float32)
            handle = rt.create_matrix(desc, initial)
            with handle.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(handle, tx.base_snapshot),), desc, Policy())
                def kernel(inputs, out, scratch, tile, stream):
                    out.fill(7)
                    if tile.coordinate == (2,):
                        raise ValueError("injected kernel failure")
                execute_page_output_pipeline(tx, plan, kernel, coordinates=((0,),))
                with self.assertRaisesRegex(ValueError, "injected"):
                    execute_page_output_pipeline(tx, plan, kernel, coordinates=((1,), (2,)))
                with self.assertRaisesRegex(RuntimeError, "must roll back"):
                    tx.commit()
            np.testing.assert_array_equal(handle.read(), initial)
