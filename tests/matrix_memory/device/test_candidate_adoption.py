"""R7.4 atomic post-publication Candidate adoption tests."""
import unittest
import tempfile
from pathlib import Path
from dataclasses import replace

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime, StorageConfig


def descriptor():
    return MatrixDescriptor("float32", (4,), (4,), LayoutDescriptor("c", (0,), 0))


class CandidateAdoptionTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime.open(
            device="cpu", budget=ResourceBudget(device_bytes=64)
        )
        self.runtime.retain_backed_outputs = True
        self.initial = np.arange(4, dtype=np.float32)
        self.handle = self.runtime.create_matrix(descriptor(), self.initial)
        self.addCleanup(self.runtime.close, wait=True)

    def test_commit_adopts_same_allocation_without_h2d(self):
        manager = self.runtime.device_residency
        before_uploads = manager.stats().upload_count
        old_snapshot = self.handle.snapshot()
        self.addCleanup(old_snapshot.close)
        with self.handle.begin_transaction() as tx:
            candidate = tx.device_candidate((0,))
            with candidate as out:
                allocation_id = candidate._buffer.allocation_id
                generation = candidate._buffer.generation
                out[:] = np.array([11, 12, 13, 14], dtype=np.float32)
            self.assertEqual(manager.stats().retained_candidate_count, 1)
            self.assertEqual(manager.stats().resident_bytes, 0)
            result = tx.commit()
            self.assertTrue(result.committed)
            self.assertEqual(result.cleanup_errors, ())
        stats = manager.stats()
        self.assertEqual(stats.retained_candidate_count, 0)
        self.assertEqual(stats.adopted_candidate_count, 1)
        self.assertEqual(stats.adopted_candidate_bytes, 16)
        self.assertEqual(stats.upload_count, before_uploads)
        with self.handle.lease_device_page((0,)) as lease:
            self.assertEqual(lease.allocation_id, allocation_id)
            self.assertEqual(lease.allocation_generation, generation)
            np.testing.assert_array_equal(
                lease.view(), np.array([11, 12, 13, 14], dtype=np.float32)
            )
        self.assertEqual(manager.stats().upload_count, before_uploads)
        np.testing.assert_array_equal(self.handle.read(snapshot=old_snapshot), self.initial)

    def test_mismatched_receipt_cold_publishes_and_releases_candidate(self):
        manager = self.runtime.device_residency
        with self.handle.begin_transaction() as tx:
            candidate = tx.device_candidate((0,))
            with candidate as out:
                out[:] = 7
            key = tx._retained_candidate_keys[(0,)]
            record = manager._backed_candidates[key]
            record.receipt = replace(record.receipt, checksum="0" * 64)
            result = tx.commit()
            self.assertTrue(result.committed)
            self.assertTrue(any(("checksum" in e or "revision" in e) for e in result.cleanup_errors))
        self.assertEqual(manager.stats().retained_candidate_count, 0)
        self.assertEqual(manager.stats().resident_bytes, 0)
        np.testing.assert_array_equal(self.handle.read(), np.full(4, 7, dtype=np.float32))


    def test_same_coordinate_rewrite_invalidates_even_identical_bytes(self):
        from memt_stack.matrix_memory import Region

        manager = self.runtime.device_residency
        value = np.full(4, 6, dtype=np.float32)
        with self.handle.begin_transaction() as tx:
            with tx.device_candidate((0,)) as out:
                out[:] = value
            # The second stage write has identical bytes but a newer revision.
            tx.write(Region((0,), (4,)), value.copy())
            self.assertEqual(manager.stats().retained_candidate_count, 0)
            result = tx.commit()
            self.assertTrue(result.committed)
        self.assertEqual(manager.stats().adopted_candidate_count, 0)
        self.assertEqual(manager.stats().retained_candidate_count, 0)
        np.testing.assert_array_equal(self.handle.read(), value)

    def test_residency_cap_pressure_cold_publishes_without_eviction(self):
        manager = self.runtime.device_residency
        with self.handle.begin_transaction() as tx:
            with tx.device_candidate((0,)) as out:
                out[:] = 21
            manager.capacity_bytes = 0
            result = tx.commit()
            self.assertTrue(result.committed)
            self.assertTrue(any("capacity" in e for e in result.cleanup_errors))
        self.assertEqual(manager.stats().retained_candidate_count, 0)
        self.assertEqual(manager.stats().resident_bytes, 0)
        self.assertEqual(self.runtime.device_pool.stats().allocated_bytes, 0)
        np.testing.assert_array_equal(self.handle.read(), np.full(4, 21, dtype=np.float32))

    def test_rollback_releases_retained_candidate(self):
        manager = self.runtime.device_residency
        with self.handle.begin_transaction() as tx:
            with tx.device_candidate((0,)) as out:
                out[:] = 9
            self.assertEqual(manager.stats().retained_candidate_count, 1)
            tx.rollback()
        self.assertEqual(manager.stats().retained_candidate_count, 0)
        self.assertEqual(self.runtime.device_pool.stats().allocated_bytes, 0)
        np.testing.assert_array_equal(self.handle.read(), self.initial)

    def test_durable_recovery_is_independent_of_post_commit_candidate_adoption(self):
        # R5 journal publication and R7 in-memory Candidate adoption must not
        # become coupled: a restart must recover from durable Page payloads,
        # never depend on the process-local adopted replica.
        with tempfile.TemporaryDirectory() as directory:
            storage = StorageConfig(
                directory=Path(directory) / "store",
                durable=True,
                fsync=False,
            )
            runtime = Runtime.open(
                device="cpu",
                budget=ResourceBudget(device_bytes=64),
                storage=storage,
            )
            runtime.retain_backed_outputs = True
            initial = np.arange(4, dtype=np.float32)
            handle = runtime.create_matrix(descriptor(), initial)
            object_id = handle.object_id
            expected = np.array([31, 32, 33, 34], dtype=np.float32)

            with handle.begin_transaction() as tx:
                with tx.device_candidate((0,)) as output:
                    output[:] = expected
                result = tx.commit()

            self.assertTrue(result.committed)
            self.assertEqual(runtime.device_residency.stats().adopted_candidate_count, 1)
            # Preserve the journal as the recovery authority; do not write a
            # close-time checkpoint, simulating process loss after publication.
            runtime._durability.crashed = True
            runtime.close(wait=True)

            recovered = Runtime.open(
                device="cpu",
                budget=ResourceBudget(device_bytes=64),
                storage=storage,
            )
            try:
                self.assertGreater(recovered.recovery_report.replayed_records, 0)
                restored = recovered.open_matrix(object_id)
                np.testing.assert_array_equal(restored.read(), expected)
                self.assertEqual(
                    recovered.device_residency.stats().retained_candidate_count, 0
                )
            finally:
                recovered.close(wait=True)

    def test_journal_commit_crash_releases_candidate_and_recovers_published_data(self):
        # A crash after the journal fsync is a committed decision even though
        # the in-memory root switch and Candidate adoption have not run.
        with tempfile.TemporaryDirectory() as directory:
            fault = {"point": None}

            def fault_hook(point):
                if fault["point"] == point:
                    fault["point"] = None
                    raise RuntimeError("injected durable crash")

            storage = StorageConfig(
                directory=Path(directory) / "store",
                durable=True,
                fsync=False,
                fault_hook=fault_hook,
            )
            runtime = Runtime.open(
                device="cpu",
                budget=ResourceBudget(device_bytes=64),
                storage=storage,
            )
            runtime.retain_backed_outputs = True
            initial = np.arange(4, dtype=np.float32)
            handle = runtime.create_matrix(descriptor(), initial)
            object_id = handle.object_id
            expected = np.array([41, 42, 43, 44], dtype=np.float32)

            tx = handle.begin_transaction()
            with tx.device_candidate((0,)) as output:
                output[:] = expected
            self.assertEqual(runtime.device_residency.stats().retained_candidate_count, 1)
            fault["point"] = "after_journal_fsync"
            with self.assertRaisesRegex(RuntimeError, "injected durable crash"):
                tx.commit()

            # The transaction must release its process-local Candidate even
            # though recovery will replay the already-journaled new root.
            self.assertEqual(runtime.device_residency.stats().retained_candidate_count, 0)
            runtime.close(wait=True)

            recovered = Runtime.open(
                device="cpu",
                budget=ResourceBudget(device_bytes=64),
                storage=storage,
            )
            try:
                self.assertGreater(recovered.recovery_report.replayed_records, 0)
                np.testing.assert_array_equal(
                    recovered.open_matrix(object_id).read(), expected
                )
                self.assertEqual(
                    recovered.device_residency.stats().retained_candidate_count, 0
                )
            finally:
                recovered.close(wait=True)

    def test_retention_is_disabled_by_default(self):
        self.runtime.retain_backed_outputs = False
        manager = self.runtime.device_residency
        with self.handle.begin_transaction() as tx:
            with tx.device_candidate((0,)) as out:
                out[:] = 5
            self.assertEqual(manager.stats().retained_candidate_count, 0)
            result = tx.commit()
            self.assertTrue(result.committed)
        self.assertEqual(manager.stats().adopted_candidate_count, 0)


if __name__ == "__main__":
    unittest.main()
