"""R7.5 real-CUDA acceptance for dual-slot Pipeline Candidate ownership.

Run on a CUDA-enabled PyTorch host:
    python -m unittest tests.execution.test_page_output_pipeline_cuda -v

These tests are intentionally skipped on CPU-only hosts. A skip is not CUDA
acceptance; retain_backed_outputs remains opt-in until these tests pass on GPU.
"""

import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from memt_stack.matrix_memory.execution.page_output_pipeline import execute_page_output_pipeline
from memt_stack.matrix_memory.execution.page_output_plan import (
    BoundSource,
    PageOutputPlan,
    ReadRegion,
)

CUDA_AVAILABLE = torch is not None and torch.cuda.is_available()


class _IdentityPolicy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


def _descriptor(page_elements=1024, pages=4):
    return MatrixDescriptor(
        "float32",
        (page_elements * pages,),
        (page_elements,),
        LayoutDescriptor("r75-cuda-pipeline", (0,), 0),
    )


def _assert_no_pool_leaks(test, runtime):
    pool = runtime.device_pool.stats()
    residency = runtime.device_residency.stats()
    test.assertEqual(pool.active_leases, 0)
    test.assertEqual(pool.deferred_release_allocations, 0)
    test.assertEqual(residency.active_page_leases, 0)
    test.assertEqual(pool.allocated_bytes, residency.resident_bytes)


@unittest.skipUnless(CUDA_AVAILABLE, "requires CUDA-enabled PyTorch and a real GPU")
class DualSlotPipelineCandidateCudaTests(unittest.TestCase):
    def test_two_slot_pipeline_adopts_original_output_allocations(self):
        page_elements = 1024
        values = np.arange(4 * page_elements, dtype=np.float32)
        expected = values + 3

        with Runtime.open(
            device="cuda:0",
            budget=ResourceBudget(device_bytes=16 << 20),
        ) as runtime:
            runtime.retain_backed_outputs = True
            handle = runtime.create_matrix(_descriptor(), values)
            manager = runtime.device_residency
            with handle.snapshot() as old, handle.begin_transaction() as tx:
                plan = PageOutputPlan(
                    runtime,
                    (BoundSource(handle, tx.base_snapshot),),
                    tx.descriptor,
                    _IdentityPolicy(),
                )

                def add_three(inputs, output, workspace, tile, stream):
                    torch.add(inputs.pages[0], 3, out=output)

                report = execute_page_output_pipeline(
                    tx, plan, add_three, coordinates=((0,), (1,), (2,), (3,))
                )
                self.assertEqual(report.depth, 2)
                self.assertEqual(report.tile_count, 4)
                self.assertEqual(manager.stats().retained_candidate_count, 4)

                retained = {
                    key.coordinate: (
                        record.buffer.allocation_id,
                        record.buffer.generation,
                    )
                    for key, record in manager._backed_candidates.items()
                    if key.transaction_id == tx.transaction_id
                }
                self.assertEqual(set(retained), {(0,), (1,), (2,), (3,)})
                uploads_before_commit = manager.stats().upload_count

                result = tx.commit()
                self.assertTrue(result.committed)
                self.assertEqual(result.cleanup_errors, ())
                self.assertEqual(manager.stats().retained_candidate_count, 0)
                self.assertEqual(manager.stats().adopted_candidate_count, 4)

                # The published PageVersion must use the exact producer
                # Allocation, not a second allocation populated by H2D.
                for coordinate, (allocation_id, generation) in retained.items():
                    with handle.lease_device_page(coordinate) as lease:
                        self.assertEqual(lease.allocation_id, allocation_id)
                        self.assertEqual(lease.allocation_generation, generation)
                        actual = lease.view()
                        expected_page = torch.as_tensor(
                            expected[
                                coordinate[0] * page_elements : (coordinate[0] + 1) * page_elements
                            ],
                            device="cuda:0",
                        )
                        torch.testing.assert_close(actual, expected_page, rtol=0, atol=0)

                self.assertEqual(manager.stats().upload_count, uploads_before_commit)
                np.testing.assert_array_equal(handle.read(), expected)
                np.testing.assert_array_equal(handle.read(snapshot=old), values)

            _assert_no_pool_leaks(self, runtime)

    def test_later_flight_failure_rolls_back_earlier_retained_candidate(self):
        values = np.arange(4 * 1024, dtype=np.float32)

        with Runtime.open(
            device="cuda:0",
            budget=ResourceBudget(device_bytes=16 << 20),
        ) as runtime:
            runtime.retain_backed_outputs = True
            handle = runtime.create_matrix(_descriptor(), values)
            manager = runtime.device_residency
            with handle.begin_transaction() as tx:
                plan = PageOutputPlan(
                    runtime,
                    (BoundSource(handle, tx.base_snapshot),),
                    tx.descriptor,
                    _IdentityPolicy(),
                )

                def fail_third(inputs, output, workspace, tile, stream):
                    torch.add(inputs.pages[0], 1, out=output)
                    if tile.coordinate == (2,):
                        raise ValueError("R7.5 CUDA injected third-Tile failure")

                with self.assertRaisesRegex(ValueError, "R7.5 CUDA injected third-Tile failure"):
                    execute_page_output_pipeline(
                        tx,
                        plan,
                        fail_third,
                        coordinates=((0,), (1,), (2,), (3,)),
                    )

                # The first Flight may already have transferred its output.
                # It must remain transaction-owned until rollback.
                self.assertEqual(manager.stats().retained_candidate_count, 1)
                tx.rollback()
                self.assertEqual(manager.stats().retained_candidate_count, 0)

            np.testing.assert_array_equal(handle.read(), values)
            _assert_no_pool_leaks(self, runtime)


if __name__ == "__main__":
    unittest.main()
