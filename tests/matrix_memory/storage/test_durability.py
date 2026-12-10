import json
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest import mock

import numpy as np

from memt_stack.matrix_memory import (
    LayoutDescriptor,
    MatrixDescriptor,
    Region,
    Runtime,
    StorageConfig,
    StorageInUse,
)
from memt_stack.matrix_memory.errors import DataCorruption, StorageFailure, TransactionConflict
from memt_stack.matrix_memory.storage.durability import (
    SCHEMA_VERSION,
    DurabilityManager,
    Journal,
    _canonical,
    _read_journal,
)


def descriptor(shape=(4, 4), page_shape=(2, 2), dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


class InjectedCrash(RuntimeError):
    pass


class CrashOnce:
    """Raise once at a named durability fault point."""

    def __init__(self):
        self.point = None

    def __call__(self, point):
        if self.point == point:
            self.point = None
            raise InjectedCrash(point)


def crash_close(runtime):
    """Stop using durable storage without writing the close-time checkpoint."""
    runtime._durability.crashed = True
    runtime.close()


class DurabilityTestCase(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._temporary.name)
        self.store = self.root / "store"

    def tearDown(self):
        self._temporary.cleanup()

    def open_runtime(self, **kwargs):
        kwargs.setdefault("device", "cpu")
        kwargs.setdefault("storage", StorageConfig(directory=self.store, durable=True, fsync=False))
        return Runtime.open(**kwargs)

    def matrix(self, runtime, fill=0.0, shape=(4, 4), page_shape=(2, 2)):
        data = np.full(shape, fill, dtype=np.float32)
        return runtime.create_matrix(descriptor(shape, page_shape), data)


class DefaultModeTests(DurabilityTestCase):
    def test_default_mode_still_temporary(self):
        runtime = Runtime.open(device="cpu")
        directory = runtime.disk_store.directory
        handle = self.matrix(runtime)
        self.assertEqual(runtime.stats().storage_mode, "temporary")
        self.assertIsNone(runtime.recovery_report)
        self.assertEqual(runtime.stats().journal_bytes, 0)
        self.assertEqual(handle.read().sum(), 0.0)
        runtime.close()
        self.assertFalse(directory.exists())

    def test_path_argument_enables_durable_mode(self):
        runtime = Runtime.open(device="cpu", storage=self.store)
        self.assertEqual(runtime.stats().storage_mode, "durable")
        self.assertTrue((self.store / "journal" / "log").is_file())
        runtime.close()

    def test_directory_without_durable_keeps_data_but_no_journal(self):
        runtime = Runtime.open(
            device="cpu",
            storage=StorageConfig(directory=self.store, durable=False),
        )
        handle = self.matrix(runtime, fill=1.0)
        self.assertEqual(runtime.stats().storage_mode, "directory")
        self.assertEqual(handle.read().sum(), 16.0)
        runtime.close()
        self.assertTrue(self.store.exists())
        self.assertFalse((self.store / "journal").exists())


class CommitAndCheckpointTests(DurabilityTestCase):
    def test_post_commit_checkpoint_failure_is_reported_without_false_rollback(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=1.0)
        with mock.patch.object(
            runtime._durability,
            "maybe_checkpoint",
            side_effect=OSError("injected checkpoint failure"),
        ):
            transaction = handle.begin_transaction()
            transaction.overwrite(np.full((4, 4), 9.0, dtype=np.float32))
            receipt = transaction.commit()
        self.assertTrue(receipt.committed)
        self.assertTrue(
            any("OSError: injected checkpoint failure" in item for item in receipt.cleanup_errors)
        )
        self.assertFalse(runtime.durability_status["healthy"])
        self.assertIn("injected checkpoint failure", runtime.durability_status["error"])
        np.testing.assert_array_equal(handle.read(), np.full((4, 4), 9.0, dtype=np.float32))
        runtime.close()

    def test_checkpoint_then_replay_matches(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=2.0)
        object_id = handle.object_id
        self.assertGreater(runtime.stats().journal_bytes, 0)
        runtime.close()
        self.assertEqual((self.store / "state.json").stat().st_size > 0, True)

        runtime = self.open_runtime()
        self.assertTrue(runtime.recovery_report.checkpoint_loaded)
        self.assertEqual(runtime.recovery_report.replayed_records, 0)
        handle = runtime.open_matrix(object_id)
        np.testing.assert_array_equal(handle.read(), np.full((4, 4), 2.0, np.float32))

        with handle.begin_transaction() as transaction:
            transaction.overwrite(np.full((4, 4), 5.0, dtype=np.float32))
            transaction.commit()
        runtime.close()

        runtime = self.open_runtime()
        handle = runtime.open_matrix(object_id)
        np.testing.assert_array_equal(handle.read(), np.full((4, 4), 5.0, np.float32))
        runtime.close()

    def test_delete_is_durable(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime)
        object_id = handle.object_id
        runtime.delete_matrix(handle)
        runtime.close()

        runtime = self.open_runtime()
        with self.assertRaises(Exception):
            runtime.open_matrix(object_id)
        runtime.close()


class CrashRecoveryTests(DurabilityTestCase):
    def test_crash_before_journal_keeps_old_root(self):
        crash = CrashOnce()
        runtime = self.open_runtime(
            storage=StorageConfig(directory=self.store, durable=True, fault_hook=crash)
        )
        handle = self.matrix(runtime, fill=0.0)
        object_id = handle.object_id
        crash.point = "before_journal_write"
        with self.assertRaises(InjectedCrash):
            transaction = handle.begin_transaction()
            transaction.overwrite(np.ones((4, 4), dtype=np.float32))
            transaction.commit()
        runtime.close()

        runtime = self.open_runtime()
        handle = runtime.open_matrix(object_id)
        np.testing.assert_array_equal(handle.read(), np.zeros((4, 4), np.float32))
        self.assertGreaterEqual(runtime.recovery_report.orphans_removed, 1)
        runtime.close()

    def test_crash_after_journal_fsync_keeps_new_root(self):
        crash = CrashOnce()
        runtime = self.open_runtime(
            storage=StorageConfig(directory=self.store, durable=True, fault_hook=crash)
        )
        handle = self.matrix(runtime, fill=0.0)
        object_id = handle.object_id
        crash.point = "after_journal_fsync"
        with self.assertRaises(InjectedCrash):
            transaction = handle.begin_transaction()
            transaction.overwrite(np.ones((4, 4), dtype=np.float32))
            transaction.commit()
        runtime.close()

        runtime = self.open_runtime()
        handle = runtime.open_matrix(object_id)
        np.testing.assert_array_equal(handle.read(), np.ones((4, 4), np.float32))
        runtime.close()

    def test_partial_trailing_record_is_discarded(self):
        crash = CrashOnce()
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=0.0)
        object_id = handle.object_id
        runtime.close()

        runtime = self.open_runtime(
            storage=StorageConfig(directory=self.store, durable=True, fault_hook=crash)
        )
        handle = runtime.open_matrix(object_id)
        crash.point = "after_journal_fsync"
        with self.assertRaises(InjectedCrash):
            transaction = handle.begin_transaction()
            transaction.overwrite(np.ones((4, 4), dtype=np.float32))
            transaction.commit()
        runtime.close()

        journal = self.store / "journal" / "log"
        payload = journal.read_bytes()
        self.assertGreater(len(payload), 8)
        journal.write_bytes(payload[:-8])

        runtime = self.open_runtime()
        self.assertEqual(runtime.recovery_report.discarded_records, 1)
        handle = runtime.open_matrix(object_id)
        np.testing.assert_array_equal(handle.read(), np.zeros((4, 4), np.float32))
        runtime.close()

    def test_missing_referenced_data_fails_closed(self):
        runtime = self.open_runtime()
        self.matrix(runtime)
        runtime.close()

        packs = sorted((self.store / "packs").glob("*.pack"))
        self.assertTrue(packs)
        packs[0].unlink()

        with self.assertRaises(DataCorruption) as caught:
            self.open_runtime()
        self.assertIn("missing data", str(caught.exception))
        self.assertIn("page-version-", str(caught.exception))

    def test_second_runtime_on_same_directory_rejected(self):
        runtime = self.open_runtime()
        try:
            with self.assertRaises(StorageInUse):
                self.open_runtime()
        finally:
            runtime.close()

    def test_durable_commit_survives_process_restart(self):
        script = (
            "import numpy as np\n"
            "from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Runtime\n"
            "import os, sys\n"
            "d = MatrixDescriptor('float32', (4, 4), (2, 2),"
            " LayoutDescriptor('logical-c-order', (0, 1), 0))\n"
            "runtime = Runtime.open(device='cpu', storage=" + repr(str(self.store)) + ")\n"
            "runtime.create_matrix(d, np.full((4, 4), 7.0, dtype=np.float32))\n"
            "sys.stdout.flush()\n"
            "os._exit(0)\n"
        )
        subprocess.run([sys.executable, "-c", script], check=True)

        runtime = self.open_runtime()
        self.assertGreater(runtime.stats().page_version_count, 0)
        handles = [runtime.open_matrix(record.object_id) for record in runtime.object_store.all()]
        self.assertEqual(len(handles), 1)
        np.testing.assert_array_equal(handles[0].read(), np.full((4, 4), 7.0, np.float32))
        runtime.close()


class JournalRepairTests(DurabilityTestCase):
    def journal_scan(self):
        """Scan the journal from the checkpoint's sequence, as recovery does."""
        journal = self.store / "journal" / "log"
        checkpoint = self.store / "state.json"
        start_seq = 0
        if checkpoint.is_file():
            start_seq = int(json.loads(checkpoint.read_text(encoding="utf-8"))["last_seq"])
        return journal, _read_journal(journal, start_seq=start_seq)

    def corrupt_tail(self):
        """Leave a journal whose last record is truncated; return its object id."""
        crash = CrashOnce()
        runtime = self.open_runtime()
        object_id = self.matrix(runtime, fill=0.0).object_id
        runtime.close()

        runtime = self.open_runtime(
            storage=StorageConfig(directory=self.store, durable=True, fault_hook=crash)
        )
        crash.point = "after_journal_fsync"
        with self.assertRaises(InjectedCrash):
            with runtime.open_matrix(object_id).begin_transaction() as transaction:
                transaction.overwrite(np.ones((4, 4), dtype=np.float32))
                transaction.commit()
        runtime.close()

        journal = self.store / "journal" / "log"
        payload = journal.read_bytes()
        journal.write_bytes(payload[:-8])
        self.assertEqual(self.journal_scan()[1].discarded, 1)
        return object_id

    def test_corrupt_tail_is_truncated_and_later_commits_replay(self):
        object_id = self.corrupt_tail()
        journal = self.store / "journal" / "log"
        damaged_bytes = journal.stat().st_size

        runtime = self.open_runtime()
        self.assertEqual(runtime.recovery_report.discarded_records, 1)
        # The damaged tail must be gone, otherwise every later append lands
        # behind it and stays unreadable forever.
        repaired = self.journal_scan()[1]
        self.assertEqual(repaired.discarded, 0)
        self.assertEqual(repaired.valid_bytes, repaired.total_bytes)
        # The whole damaged line, not just the chopped bytes, must be gone.
        self.assertEqual(
            runtime._durability.truncated_journal_bytes,
            damaged_bytes - repaired.total_bytes,
        )
        np.testing.assert_array_equal(
            runtime.open_matrix(object_id).read(), np.zeros((4, 4), np.float32)
        )

        with runtime.open_matrix(object_id).begin_transaction() as transaction:
            transaction.overwrite(np.full((4, 4), 4.0, dtype=np.float32))
            transaction.commit()
        crash_close(runtime)

        runtime = self.open_runtime()
        self.assertEqual(runtime.recovery_report.discarded_records, 0)
        np.testing.assert_array_equal(
            runtime.open_matrix(object_id).read(), np.full((4, 4), 4.0, np.float32)
        )
        runtime.close()

    def test_failed_truncation_refuses_to_open_for_writes(self):
        self.corrupt_tail()
        journal = self.store / "journal" / "log"
        damaged_bytes = journal.stat().st_size

        with mock.patch.object(Journal, "truncate", side_effect=StorageFailure("truncate failed")):
            with self.assertRaises(StorageFailure):
                self.open_runtime()
        # Refusing to open must not append anything or leak the directory lock.
        self.assertEqual(journal.stat().st_size, damaged_bytes)
        runtime = self.open_runtime()
        self.assertEqual(runtime.recovery_report.discarded_records, 1)
        runtime.close()

    def test_conflict_fails_before_the_root_record_is_journaled(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=1.0)
        object_id = handle.object_id

        winner = handle.begin_transaction()
        loser = handle.begin_transaction()
        winner.overwrite(np.full((4, 4), 2.0, dtype=np.float32))
        published = winner.commit()
        loser.overwrite(np.full((4, 4), 3.0, dtype=np.float32))
        with self.assertRaises(TransactionConflict):
            loser.commit()

        scan = _read_journal(self.store / "journal" / "log", start_seq=0)
        roots = [
            entry["body"]
            for _, kind, body in scan.records
            if kind == "transaction"
            for entry in body["records"]
            if entry["type"] == "root"
        ]
        self.assertEqual(len(roots), 2)  # creation plus the winning commit
        self.assertEqual(roots[-1]["manifest_id"], published.manifest_id)

        crash_close(runtime)
        runtime = self.open_runtime()
        np.testing.assert_array_equal(
            runtime.open_matrix(object_id).read(), np.full((4, 4), 2.0, np.float32)
        )
        runtime.close()


class CheckpointIntegrityTests(DurabilityTestCase):
    def test_garbled_checkpoint_fails_closed(self):
        runtime = self.open_runtime()
        self.matrix(runtime, fill=2.0)
        runtime.close()

        path = self.store / "state.json"
        self.assertTrue(path.is_file())
        path.write_bytes(path.read_bytes()[:64])

        with self.assertRaises(DataCorruption) as caught:
            self.open_runtime()
        self.assertIn("checkpoint", str(caught.exception))

    def test_checkpoint_crc_mismatch_fails_closed(self):
        runtime = self.open_runtime()
        self.matrix(runtime)
        runtime.close()

        path = self.store / "state.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["last_seq"] = int(payload["last_seq"]) + 1  # edit without re-signing
        path.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaises(DataCorruption) as caught:
            self.open_runtime()
        self.assertIn("checkpoint", str(caught.exception))

    def test_unsupported_checkpoint_schema_fails_closed(self):
        runtime = self.open_runtime()
        self.matrix(runtime)
        runtime.close()

        path = self.store / "state.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.pop("crc")
        payload["schema"] = SCHEMA_VERSION + 1
        payload["crc"] = sha256(_canonical(payload)).hexdigest()
        path.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaises(DataCorruption) as caught:
            self.open_runtime()
        self.assertIn("schema", str(caught.exception))


class PackFsyncTests(unittest.TestCase):
    def test_sealing_a_durable_pack_fsyncs_its_payload(self):
        from memt_stack.matrix_memory.storage.storage import DiskStore

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            store = DiskStore(
                pages_directory=Path(directory) / "pages",
                packs_directory=Path(directory) / "packs",
                durable=True,
            )
            try:
                pack = store.new_pack()
                store.append_to_pack(pack, np.ones((2, 2), dtype=np.float32))
                with (
                    mock.patch("memt_stack.matrix_memory.storage.storage.disk.os.fsync") as fsync,
                    mock.patch(
                        "memt_stack.matrix_memory.storage.storage.disk._fsync_directory"
                    ) as fsync_directory,
                ):
                    store.seal_pack(pack)
                fsync.assert_called_once()
                fsync_directory.assert_called_once_with(store.packs_directory)
            finally:
                store.close()


class GarbageCollectionDurabilityTests(DurabilityTestCase):
    def test_gc_then_crash_recovers_without_dangling_pages(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=0.0)
        object_id = handle.object_id
        with handle.begin_transaction() as transaction:
            transaction.overwrite(np.full((4, 4), 6.0, dtype=np.float32))
            transaction.commit()

        report = runtime.collect_garbage()
        self.assertGreaterEqual(report.page_versions_reclaimed, 4)
        crash_close(runtime)

        runtime = self.open_runtime()
        self.assertEqual(runtime.recovery_report.discarded_records, 0)
        np.testing.assert_array_equal(
            runtime.open_matrix(object_id).read(), np.full((4, 4), 6.0, np.float32)
        )
        runtime.close()

    def test_compaction_then_crash_recovers_relocated_pages(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=0.0)
        object_id = handle.object_id
        # Rewriting the same Pages in one Transaction leaves dead extents in its
        # pack, which is exactly what compaction rewrites and deletes.
        with handle.begin_transaction() as transaction:
            for value in (1.0, 2.0, 3.0):
                transaction.overwrite(np.full((4, 4), value, dtype=np.float32))
            transaction.commit()

        compacted, reclaimed, _ = runtime.disk_store.compact(min_dead_ratio=0.0, min_dead_bytes=1)
        self.assertGreaterEqual(compacted, 1)
        self.assertGreater(reclaimed, 0)
        crash_close(runtime)

        runtime = self.open_runtime()
        np.testing.assert_array_equal(
            runtime.open_matrix(object_id).read(), np.full((4, 4), 3.0, np.float32)
        )
        runtime.close()

    def test_gc_crash_after_drop_record_recovers_current_root(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=0.0)
        object_id = handle.object_id
        with handle.begin_transaction() as transaction:
            transaction.overwrite(np.full((4, 4), 6.0, dtype=np.float32))
            transaction.commit()

        # Install a one-shot crash only after setup commits have completed.
        fault = CrashOnce()
        runtime._durability.config = StorageConfig(
            directory=self.store, durable=True, fault_hook=fault
        )
        runtime._durability.config.fault_hook.point = "after_journal_fsync"
        with self.assertRaisesRegex(InjectedCrash, "after_journal_fsync"):
            runtime.collect_garbage()
        crash_close(runtime)

        recovered = self.open_runtime()
        try:
            np.testing.assert_array_equal(
                recovered.open_matrix(object_id).read(),
                np.full((4, 4), 6.0, dtype=np.float32),
            )
        finally:
            recovered.close()

    def test_compaction_crash_after_relocation_record_recovers_new_pack(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=0.0)
        object_id = handle.object_id
        with handle.begin_transaction() as transaction:
            for value in (1.0, 2.0, 3.0):
                transaction.overwrite(np.full((4, 4), value, dtype=np.float32))
            transaction.commit()

        fault = CrashOnce()
        runtime._durability.config = StorageConfig(
            directory=self.store, durable=True, fault_hook=fault
        )
        fault.point = "after_journal_fsync"
        with self.assertRaisesRegex(InjectedCrash, "after_journal_fsync"):
            runtime.disk_store.compact(min_dead_ratio=0.0, min_dead_bytes=1)
        crash_close(runtime)

        recovered = self.open_runtime()
        try:
            np.testing.assert_array_equal(
                recovered.open_matrix(object_id).read(),
                np.full((4, 4), 3.0, dtype=np.float32),
            )
        finally:
            recovered.close()


class RootOperationOrderingTests(DurabilityTestCase):
    def test_failed_delete_append_keeps_the_object(self):
        crash = CrashOnce()
        runtime = self.open_runtime(
            storage=StorageConfig(directory=self.store, durable=True, fault_hook=crash)
        )
        handle = self.matrix(runtime, fill=1.0)
        object_id = handle.object_id

        crash.point = "before_journal_write"
        with self.assertRaises(InjectedCrash):
            runtime.delete_matrix(handle)

        # The failed append must leave the live Runtime unchanged.
        np.testing.assert_array_equal(
            runtime.open_matrix(object_id).read(), np.full((4, 4), 1.0, np.float32)
        )
        crash_close(runtime)

        runtime = self.open_runtime()
        np.testing.assert_array_equal(
            runtime.open_matrix(object_id).read(), np.full((4, 4), 1.0, np.float32)
        )
        runtime.close()

    def test_failed_group_delete_append_keeps_the_group(self):
        crash = CrashOnce()
        runtime = self.open_runtime(
            storage=StorageConfig(directory=self.store, durable=True, fault_hook=crash)
        )
        a = self.matrix(runtime, fill=0.0)
        b = self.matrix(runtime, fill=1.0)
        group = runtime.begin_group([a, b])
        group_id = group.group_id

        crash.point = "before_journal_write"
        with self.assertRaises(InjectedCrash):
            group.delete()

        record = runtime.group_store.get(group_id)
        self.assertEqual(tuple(record.members), (a.object_id, b.object_id))
        self.assertTrue(all(record.members.values()))
        np.testing.assert_array_equal(a.read(), np.zeros((4, 4), np.float32))
        crash_close(runtime)

        runtime = self.open_runtime()
        self.assertIn(group_id, [item.group_id for item in runtime.group_store.all()])
        np.testing.assert_array_equal(
            runtime.open_matrix(a.object_id).read(), np.zeros((4, 4), np.float32)
        )
        runtime.close()


class CheckpointFailureTests(DurabilityTestCase):
    def test_commit_survives_checkpoint_failure(self):
        runtime = self.open_runtime(
            storage=StorageConfig(
                directory=self.store, durable=True, fsync=False, checkpoint_bytes=0
            )
        )
        handle = self.matrix(runtime, fill=1.0)
        object_id = handle.object_id

        with mock.patch.object(DurabilityManager, "checkpoint", side_effect=OSError("disk full")):
            with handle.begin_transaction() as transaction:
                transaction.overwrite(np.full((4, 4), 2.0, dtype=np.float32))
                result = transaction.commit()

        self.assertTrue(result.committed)
        self.assertTrue(runtime._durability.crashed)
        np.testing.assert_array_equal(handle.read(), np.full((4, 4), 2.0, np.float32))
        runtime.close()

        # The commit is durable in the journal even though the checkpoint failed.
        runtime = self.open_runtime()
        np.testing.assert_array_equal(
            runtime.open_matrix(object_id).read(), np.full((4, 4), 2.0, np.float32)
        )
        runtime.close()

    def test_candidate_data_fsync_failure_keeps_old_root(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=1.0)
        object_id = handle.object_id

        with mock.patch.object(
            runtime.disk_store,
            "flush_durable",
            side_effect=OSError("injected candidate data fsync failure"),
        ):
            with self.assertRaisesRegex(OSError, "candidate data fsync failure"):
                with handle.begin_transaction() as transaction:
                    transaction.overwrite(np.full((4, 4), 2.0, dtype=np.float32))
                    transaction.commit()

        self.assertFalse(runtime._durability.crashed)
        np.testing.assert_array_equal(handle.read(), np.full((4, 4), 1.0, dtype=np.float32))
        crash_close(runtime)

        recovered = self.open_runtime()
        try:
            np.testing.assert_array_equal(
                recovered.open_matrix(object_id).read(),
                np.full((4, 4), 1.0, dtype=np.float32),
            )
        finally:
            recovered.close()

    def test_group_commit_cannot_be_rolled_back_after_publish(self):
        runtime = self.open_runtime(
            storage=StorageConfig(
                directory=self.store, durable=True, fsync=False, checkpoint_bytes=0
            )
        )
        a = self.matrix(runtime, fill=0.0)
        b = self.matrix(runtime, fill=1.0)
        group = runtime.begin_group([a, b])
        staged = group.transaction(a)
        staged.overwrite(np.full((4, 4), 5.0, dtype=np.float32))
        staged.commit()

        with mock.patch.object(DurabilityManager, "checkpoint", side_effect=OSError("disk full")):
            result = group.commit()

        self.assertEqual(result.generation, 1)
        self.assertTrue(any("OSError: disk full" in item for item in result.cleanup_errors))
        self.assertFalse(runtime.durability_status["healthy"])
        self.assertIn("disk full", runtime.durability_status["error"])
        group.rollback()
        np.testing.assert_array_equal(a.read(), np.full((4, 4), 5.0, np.float32))
        np.testing.assert_array_equal(b.read(), np.full((4, 4), 1.0, np.float32))
        runtime.close()


class DeltaRecoveryTests(DurabilityTestCase):
    def test_delta_chain_gc_checkpoint_and_continuation(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime)
        object_id = handle.object_id
        expected = np.zeros((4, 4), dtype=np.float32)
        for value in (1, 2, 3):
            with handle.begin_transaction() as tx:
                tx.write(Region((0, 0), (2, 2)), np.full((2, 2), value, dtype=np.float32))
                tx.commit()
            expected[:2, :2] = value
            runtime.collect_garbage()
        scan = _read_journal(runtime._durability.journal.path, start_seq=0)
        deltas = [
            entry["body"]
            for _, kind, body in scan.records
            if kind == "transaction"
            for entry in body["records"]
            if entry["type"] == "segment_delta"
        ]
        self.assertEqual(len(deltas), 3)
        self.assertTrue(all(len(delta["updates"]) == 1 for delta in deltas))
        crash_close(runtime)

        with self.open_runtime() as recovered:
            np.testing.assert_array_equal(recovered.open_matrix(object_id).read(), expected)
            recovered.collect_garbage()
        with self.open_runtime() as recovered:
            self.assertTrue(recovered.recovery_report.checkpoint_loaded)
            handle = recovered.open_matrix(object_id)
            with handle.begin_transaction() as tx:
                tx.write(Region((2, 2), (4, 4)), np.full((2, 2), 9, dtype=np.float32))
                tx.commit()
            expected[2:, 2:] = 9
            recovered.collect_garbage()
            recovered._durability.crashed = True
        with self.open_runtime() as recovered:
            np.testing.assert_array_equal(recovered.open_matrix(object_id).read(), expected)

    def test_missing_delta_base_fails_closed(self):
        runtime = self.open_runtime()
        self.matrix(runtime)
        crash_close(runtime)
        journal = Journal(self.store / "journal" / "log", fsync=False)
        try:
            scan = _read_journal(journal.path, start_seq=0)
            journal.last_seq = scan.records[-1][0]
            journal.append(
                [
                    (
                        "segment_delta",
                        {
                            "segment_version_id": "invalid-new",
                            "base_segment_version_id": "missing-base",
                            "updates": [],
                        },
                    )
                ]
            )
        finally:
            journal.close()
        with self.assertRaisesRegex(DataCorruption, "invalid segment delta"):
            self.open_runtime()


class JournalSequenceTests(DurabilityTestCase):
    def test_missing_checkpoint_with_partial_journal_fails_closed(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=1.0)
        object_id = handle.object_id
        runtime.close()  # checkpoint covers the creation

        runtime = self.open_runtime()
        with runtime.open_matrix(object_id).begin_transaction() as transaction:
            transaction.overwrite(np.full((4, 4), 2.0, dtype=np.float32))
            transaction.commit()
        crash_close(runtime)

        (self.store / "state.json").unlink()
        with self.assertRaises(DataCorruption) as caught:
            self.open_runtime()
        self.assertIn("sequence", str(caught.exception))


if __name__ == "__main__":
    unittest.main()


class SchemaCompatibilityTests(DurabilityTestCase):
    def test_schema_one_checkpoint_is_readable(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=3.0)
        object_id = handle.object_id
        runtime.close()
        path = self.store / "state.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], SCHEMA_VERSION)
        payload.pop("crc")
        payload["schema"] = 1
        payload["crc"] = sha256(_canonical(payload)).hexdigest()
        path.write_bytes(_canonical(payload))
        with self.open_runtime() as restored:
            np.testing.assert_array_equal(
                restored.open_matrix(object_id).read(), np.full((4, 4), 3, np.float32)
            )
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["schema"], SCHEMA_VERSION)

    def test_future_journal_schema_is_rejected_without_mutation(self):
        from memt_stack.matrix_memory.storage.durability import _record_crc

        runtime = self.open_runtime()
        self.matrix(runtime, fill=3.0)
        crash_close(runtime)
        path = self.store / "journal" / "log"
        frames = path.read_bytes().splitlines()
        frame = json.loads(frames[-1])
        frame["body"]["schema"] = SCHEMA_VERSION + 1
        frame["crc"] = _record_crc(frame["seq"], frame["type"], frame["body"])
        frames[-1] = _canonical(frame)
        original = b"\n".join(frames) + b"\n"
        path.write_bytes(original)
        stale = self.store / "state.json.tmp"
        stale.write_bytes(b"preserve on incompatible open")
        with self.assertRaisesRegex(DataCorruption, "unsupported journal schema"):
            self.open_runtime()
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(stale.read_bytes(), b"preserve on incompatible open")

    def test_unversioned_transaction_frames_remain_readable(self):
        from memt_stack.matrix_memory.storage.durability import _record_crc

        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=7.0)
        object_id = handle.object_id
        crash_close(runtime)
        path = self.store / "journal" / "log"
        frames = []
        for raw in path.read_bytes().splitlines():
            frame = json.loads(raw)
            frame["body"].pop("schema", None)
            frame["crc"] = _record_crc(frame["seq"], frame["type"], frame["body"])
            frames.append(_canonical(frame))
        path.write_bytes(b"\n".join(frames) + b"\n")
        with self.open_runtime() as restored:
            np.testing.assert_array_equal(
                restored.open_matrix(object_id).read(), np.full((4, 4), 7, np.float32)
            )
