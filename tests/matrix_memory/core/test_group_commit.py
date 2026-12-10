import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from memt_stack.matrix_memory import (
    GroupBoundObjectError,
    GroupConflict,
    LayoutDescriptor,
    MatrixDescriptor,
    ResourceBudget,
    Runtime,
    StorageConfig,
)
from memt_stack.matrix_memory.errors import ManifestNotFound, StorageFailure
from memt_stack.matrix_memory.storage.metadata_store import GroupRecord


def descriptor(shape=(4, 4), page_shape=(2, 2), dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


def filled(value, shape=(4, 4)):
    return np.full(shape, value, dtype=np.float32)


class InjectedCrash(RuntimeError):
    pass


class CrashOnce:
    def __init__(self):
        self.point = None

    def __call__(self, point):
        if self.point == point:
            self.point = None
            raise InjectedCrash(point)


class GroupTestCase(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._temporary.name)
        self.runtime = Runtime.open(device="cpu")
        self.a = self.runtime.create_matrix(descriptor(), filled(0.0))
        self.b = self.runtime.create_matrix(descriptor(), filled(1.0))
        self.group = self.runtime.begin_group([self.a, self.b])

    def tearDown(self):
        try:
            self.runtime.close()
        except Exception:
            pass
        self._temporary.cleanup()


class AtomicPublishTests(GroupTestCase):
    def test_group_commit_is_atomic_for_all_members(self):
        before = self.group.snapshot()
        old_manifest_a = before.manifest_for(self.a.object_id)

        first = self.group.transaction(self.a)
        first.overwrite(filled(3.0))
        first.commit()
        second = self.group.transaction(self.b)
        second.overwrite(filled(4.0))
        second.commit()
        result = self.group.commit()

        self.assertEqual(result.generation, 1)
        self.assertEqual(before.manifest_for(self.a.object_id), old_manifest_a)
        np.testing.assert_array_equal(self.a.read(), filled(3.0))
        np.testing.assert_array_equal(self.b.read(), filled(4.0))
        self.assertNotEqual(result.members[self.a.object_id], old_manifest_a)
        before.close()

    def test_ungrouped_objects_are_unaffected(self):
        standalone = self.runtime.create_matrix(descriptor(), filled(9.0))
        first = self.group.transaction(self.a)
        first.overwrite(filled(3.0))
        first.commit()
        self.group.commit()
        np.testing.assert_array_equal(standalone.read(), filled(9.0))
        np.testing.assert_array_equal(self.b.read(), filled(1.0))

    def test_group_conflict_leaves_old_group_root(self):
        first = self.group.transaction(self.a)
        first.overwrite(filled(3.0))
        first.commit()
        second = self.group.transaction(self.a)
        second.overwrite(filled(7.0))
        second.commit()

        with self.assertRaises(GroupConflict):
            self.group.commit()
        np.testing.assert_array_equal(self.a.read(), filled(0.0))
        np.testing.assert_array_equal(self.b.read(), filled(1.0))

    def test_group_commit_failure_cleans_prepared_pages(self):
        pages_before = self.runtime.stats().page_version_count
        manifests_before = self.runtime.stats().manifest_count
        first = self.group.transaction(self.a)
        first.overwrite(filled(3.0))
        first.commit()

        original = self.runtime.group_store.compare_and_swap
        self.runtime.group_store.compare_and_swap = lambda *args, **kwargs: False
        try:
            with self.assertRaises(GroupConflict):
                self.group.commit()
        finally:
            self.runtime.group_store.compare_and_swap = original

        self.assertEqual(self.runtime.stats().page_version_count, pages_before)
        self.assertEqual(self.runtime.stats().manifest_count, manifests_before)
        np.testing.assert_array_equal(self.a.read(), filled(0.0))

    def test_group_transaction_bypass_is_rejected(self):
        with self.assertRaises(GroupBoundObjectError):
            self.a.begin_transaction()
        with self.assertRaises(GroupBoundObjectError):
            self.runtime.delete_matrix(self.a)

    def test_staged_transaction_rollback_unstages_and_discards_candidate(self):
        before = self.runtime.stats()
        transaction = self.group.transaction(self.a)
        transaction.overwrite(filled(8.0))
        transaction.commit()
        self.assertGreater(self.runtime.stats().page_version_count, before.page_version_count)

        transaction.rollback()

        self.assertEqual(self.group._transactions, [])
        self.assertEqual(self.runtime.stats().page_version_count, before.page_version_count)
        self.assertEqual(self.runtime.stats().manifest_count, before.manifest_count)
        self.assertEqual(self.runtime.lifecycle.pending_page_count, 0)
        result = self.group.commit()
        self.assertEqual(result.generation, 0)
        np.testing.assert_array_equal(self.a.read(), filled(0.0))

    def test_rolling_back_one_staged_member_preserves_other_staged_member(self):
        rollback = self.group.transaction(self.a)
        rollback.overwrite(filled(8.0))
        rollback.commit()
        keep = self.group.transaction(self.b)
        keep.overwrite(filled(9.0))
        keep.commit()

        rollback.rollback()
        result = self.group.commit()

        self.assertEqual(result.generation, 1)
        np.testing.assert_array_equal(self.a.read(), filled(0.0))
        np.testing.assert_array_equal(self.b.read(), filled(9.0))
        self.assertEqual(self.group._transactions, [])


class GroupSnapshotTests(GroupTestCase):
    def test_group_snapshot_survives_next_group_commit(self):
        first = self.group.transaction(self.a)
        first.overwrite(filled(3.0))
        first.commit()
        self.group.commit()

        snapshot = self.group.snapshot()
        pinned = snapshot.manifest_for(self.a.object_id)

        second = self.group.transaction(self.a)
        second.overwrite(filled(5.0))
        second.commit()
        self.group.commit()

        self.assertEqual(snapshot.manifest_for(self.a.object_id), pinned)
        self.runtime.collect_garbage()
        self.assertIsNotNone(self.runtime.manifest_store.get_manifest(pinned))
        snapshot.close()
        self.runtime.collect_garbage()
        with self.assertRaises(ManifestNotFound):
            self.runtime.manifest_store.get_manifest(pinned)

    def test_group_delete_restores_object_roots(self):
        first = self.group.transaction(self.a)
        first.overwrite(filled(5.0))
        first.commit()
        self.group.commit()
        np.testing.assert_array_equal(self.a.read(), filled(5.0))

        self.group.delete()
        np.testing.assert_array_equal(self.a.read(), filled(0.0))
        self.assertEqual(self.runtime.group_store.count(), 0)
        record = self.runtime.object_store.get(self.a.object_id)
        self.assertIsNone(record.group_id)

    def test_group_gc_reclaims_unreachable_members(self):
        baseline = self.runtime.stats().page_version_count
        first = self.group.transaction(self.a)
        first.overwrite(filled(5.0))
        first.commit()
        second = self.group.transaction(self.b)
        second.overwrite(filled(6.0))
        second.commit()
        self.group.commit()
        self.assertEqual(self.runtime.stats().page_version_count, baseline + 8)

        report = self.group.delete()
        self.assertGreater(report.manifests_removed, 0)
        self.assertEqual(self.runtime.stats().page_version_count, baseline)


class GroupSnapshotReadTests(GroupTestCase):
    def test_group_snapshot_reads_every_member(self):
        first = self.group.transaction(self.a)
        first.overwrite(filled(3.0))
        first.commit()
        self.group.commit()

        with self.group.snapshot() as snapshot:
            np.testing.assert_array_equal(
                self.a.read(snapshot=snapshot.snapshot_for(self.a.object_id)),
                filled(3.0),
            )
            np.testing.assert_array_equal(
                self.b.read(snapshot=snapshot.snapshot_for(self.b.object_id)),
                filled(1.0),
            )
            self.assertIsNone(snapshot.snapshot_for("object-not-in-group"))

    def test_group_snapshot_view_is_frozen_across_commits(self):
        before = self.group.snapshot()
        first = self.group.transaction(self.a)
        first.overwrite(filled(5.0))
        first.commit()
        self.group.commit()
        np.testing.assert_array_equal(
            self.a.read(snapshot=before.snapshot_for(self.a.object_id)), filled(0.0)
        )
        np.testing.assert_array_equal(self.a.read(), filled(5.0))
        before.close()


class GroupRecordImmutabilityTests(unittest.TestCase):
    def test_members_mapping_is_read_only(self):
        record = GroupRecord(
            group_id="group-1",
            generation=0,
            parent_group_id=None,
            members={"object-a": "manifest-a"},
        )
        with self.assertRaises(TypeError):
            record.members["object-b"] = "manifest-b"
        self.assertEqual(record.members, {"object-a": "manifest-a"})


class GroupedMatrixRollbackTests(unittest.TestCase):
    def _assert_runtime_clean(self, runtime, before):
        after = runtime.stats()
        self.assertEqual(after.object_count, before.object_count)
        self.assertEqual(after.manifest_count, before.manifest_count)
        self.assertEqual(after.page_version_count, before.page_version_count)
        self.assertEqual(after.disk_bytes, before.disk_bytes)
        self.assertEqual(runtime._metadata_entry_count(), 0)
        self.assertEqual(runtime.group_store.count(), 0)
        self.assertEqual(runtime.lifecycle.pending_page_count, 0)
        self.assertEqual(runtime._unpublished_roots, {})
        self.assertEqual(runtime.disk_store._packs, {})
        self.assertEqual(list(runtime.disk_store.packs_directory.glob("*.pack")), [])

    def _new_runtime(self):
        budget = ResourceBudget(
            device_bytes=4096,
            host_payload_bytes=16_384,
            pinned_bytes=0,
            storage_bytes=1 << 20,
            cached_metadata_entries=1024,
        )
        return Runtime.open(device="cpu", budget=budget)

    def test_seal_failure_can_abort_unsealed_pack(self):
        runtime = self._new_runtime()
        try:
            before = runtime.stats()
            with mock.patch.object(
                runtime.disk_store,
                "seal_pack",
                side_effect=OSError("injected pack fsync failure"),
            ):
                with self.assertRaisesRegex(OSError, "injected pack fsync failure"):
                    runtime.create_grouped_matrices(
                        [
                            (descriptor(), filled(2.0)),
                            (descriptor(), filled(3.0)),
                        ]
                    )
            self._assert_runtime_clean(runtime, before)
        finally:
            runtime.close()

    def test_partial_extent_adoption_rolls_back_every_adopted_extent(self):
        runtime = self._new_runtime()
        try:
            before = runtime.stats()
            original = runtime.disk_store.adopt_extent
            calls = 0

            def fail_second_adoption(page_version, extent):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise InjectedCrash("injected extent adoption failure")
                return original(page_version, extent)

            with mock.patch.object(
                runtime.disk_store,
                "adopt_extent",
                side_effect=fail_second_adoption,
            ):
                with self.assertRaisesRegex(InjectedCrash, "extent adoption failure"):
                    runtime.create_grouped_matrices(
                        [
                            (descriptor(), filled(2.0)),
                            (descriptor(), filled(3.0)),
                        ]
                    )
            self._assert_runtime_clean(runtime, before)
        finally:
            runtime.close()

    def test_manifest_build_failure_rolls_back_prior_manifest_and_segments(self):
        runtime = self._new_runtime()
        try:
            before = runtime.stats()
            original = runtime.manifest_store.put_manifest
            calls = 0

            def fail_second_output_manifest(manifest):
                nonlocal calls
                calls += 1
                # The first two calls create the empty unpublished shells.
                if calls == 4:
                    raise InjectedCrash("injected second output Manifest failure")
                return original(manifest)

            with mock.patch.object(
                runtime.manifest_store,
                "put_manifest",
                side_effect=fail_second_output_manifest,
            ):
                with self.assertRaisesRegex(InjectedCrash, "second output Manifest"):
                    runtime.create_grouped_matrices(
                        [
                            (descriptor(), filled(2.0)),
                            (descriptor(), filled(3.0)),
                        ]
                    )
            self._assert_runtime_clean(runtime, before)
        finally:
            runtime.close()

    def test_group_record_failure_rolls_back_complete_candidate_set(self):
        runtime = self._new_runtime()
        try:
            before = runtime.stats()
            with mock.patch.object(
                runtime.group_store,
                "put",
                side_effect=InjectedCrash("injected GroupRecord write failure"),
            ):
                with self.assertRaisesRegex(InjectedCrash, "GroupRecord write failure"):
                    runtime.create_grouped_matrices(
                        [
                            (descriptor(), filled(2.0)),
                            (descriptor(), filled(3.0)),
                        ]
                    )
            self._assert_runtime_clean(runtime, before)
        finally:
            runtime.close()

    def test_failed_pack_write_reclaims_all_unpublished_group_resources(self):
        budget = ResourceBudget(
            device_bytes=4096,
            host_payload_bytes=16_384,
            pinned_bytes=0,
            storage_bytes=1 << 20,
            cached_metadata_entries=1024,
        )
        runtime = Runtime.open(device="cpu", budget=budget)
        try:
            before = runtime.stats()
            original_append = runtime.disk_store.append_to_pack
            calls = 0

            def fail_second_append(pack, payload):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise InjectedCrash("injected grouped pack append failure")
                return original_append(pack, payload)

            with mock.patch.object(
                runtime.disk_store, "append_to_pack", side_effect=fail_second_append
            ):
                with self.assertRaisesRegex(InjectedCrash, "injected grouped pack append failure"):
                    runtime.create_grouped_matrices(
                        [
                            (descriptor(), filled(2.0)),
                            (descriptor(), filled(3.0)),
                        ]
                    )

            after = runtime.stats()
            self.assertEqual(after.object_count, before.object_count)
            self.assertEqual(after.manifest_count, before.manifest_count)
            self.assertEqual(after.page_version_count, before.page_version_count)
            self.assertEqual(after.disk_bytes, before.disk_bytes)
            self.assertEqual(runtime._metadata_entry_count(), 0)
            self.assertEqual(runtime.group_store.count(), 0)
            self.assertEqual(runtime.lifecycle.pending_page_count, 0)
            self.assertEqual(runtime._unpublished_roots, {})
            self.assertEqual(runtime.disk_store._packs, {})
            self.assertEqual(list(runtime.disk_store.packs_directory.glob("*.pack")), [])

            # A failed create must not poison the Runtime: the same instance can
            # immediately publish a complete group after rollback.
            handles, group_id = runtime.create_grouped_matrices(
                [
                    (descriptor(), filled(4.0)),
                    (descriptor(), filled(5.0)),
                ]
            )
            self.assertEqual(runtime.group_store.count(), 1)
            self.assertEqual(len(handles), 2)
            np.testing.assert_array_equal(handles[0].read(), filled(4.0))
            np.testing.assert_array_equal(handles[1].read(), filled(5.0))
            runtime.delete_group_and_objects(group_id, [handle.object_id for handle in handles])
        finally:
            runtime.close()


class GroupedMatrixDurabilityTests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.store = Path(self._temporary.name) / "store"
        self.budget = ResourceBudget(
            device_bytes=4096,
            host_payload_bytes=16_384,
            pinned_bytes=0,
            storage_bytes=1 << 20,
            cached_metadata_entries=1024,
        )

    def tearDown(self):
        self._temporary.cleanup()

    def _open(self, fault_hook=None):
        return Runtime.open(
            device="cpu",
            budget=self.budget,
            storage=StorageConfig(directory=self.store, durable=True, fault_hook=fault_hook),
        )

    @staticmethod
    def _simulate_process_crash(runtime):
        # A crash is not a graceful Runtime.close(): close only OS handles,
        # without checkpointing, reclaiming unpublished candidates, or
        # requiring the unfinished matrix-creation blockers to disappear.
        try:
            runtime._durability.close()
        finally:
            runtime.page_store.close()
            runtime._closed = True

    def test_nondurable_partial_group_binding_failure_rolls_back_all_roots(self):
        runtime = Runtime.open(device="cpu", budget=self.budget)
        try:
            original = runtime.object_store.bind_group
            calls = 0

            def fail_second_binding(object_id, group_id):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise InjectedCrash("non-durable group binding failure")
                return original(object_id, group_id)

            with mock.patch.object(
                runtime.object_store,
                "bind_group",
                side_effect=fail_second_binding,
            ):
                with self.assertRaisesRegex(InjectedCrash, "non-durable group binding failure"):
                    runtime.create_grouped_matrices(
                        [
                            (descriptor(), filled(2.0)),
                            (descriptor(), filled(3.0)),
                        ]
                    )

            self.assertEqual(runtime.object_store.count(), 0)
            self.assertEqual(runtime.group_store.count(), 0)
            self.assertEqual(runtime.manifest_store.manifest_count(), 0)
            self.assertEqual(runtime.page_version_store.count(), 0)
            self.assertEqual(runtime._unpublished_roots, {})
            self.assertEqual(runtime.disk_store._packs, {})
            self.assertEqual(list(runtime.disk_store.packs_directory.glob("*.pack")), [])
        finally:
            runtime.close()

    def test_post_fsync_group_binding_failure_preserves_durable_commit(self):
        runtime = self._open()
        recovered = None
        try:
            original = runtime.object_store.bind_group
            calls = 0

            def fail_second_binding(object_id, group_id):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise InjectedCrash("in-memory group binding failure")
                return original(object_id, group_id)

            with mock.patch.object(
                runtime.object_store,
                "bind_group",
                side_effect=fail_second_binding,
            ):
                with self.assertRaisesRegex(StorageFailure, "durable commit was journaled"):
                    runtime.create_grouped_matrices(
                        [
                            (descriptor(), filled(2.0)),
                            (descriptor(), filled(3.0)),
                        ]
                    )

            self.assertTrue(runtime._durability.crashed)
            self.assertEqual(runtime.group_store.count(), 1)
            self._simulate_process_crash(runtime)
            runtime = None

            recovered = self._open()
            group_id = recovered.group_store.all()[0].group_id
            group = recovered.open_group(group_id)
            self.assertEqual(group.describe()["generation"], 0)
            members = tuple(group.describe()["members"])
            self.assertEqual(len(members), 2)
            recovered_arrays = [recovered.open_matrix(object_id).read() for object_id in members]
            self.assertCountEqual(
                [float(array[0, 0]) for array in recovered_arrays],
                [2.0, 3.0],
            )
            for array in recovered_arrays:
                np.testing.assert_array_equal(array, filled(float(array[0, 0])))
        finally:
            if runtime is not None:
                self._simulate_process_crash(runtime)
            if recovered is not None:
                recovered.close()

    def test_crash_before_grouped_journal_write_recovers_no_partial_objects(self):
        crash = CrashOnce()
        crash.point = "before_journal_write"
        runtime = self._open(crash)
        with self.assertRaisesRegex(InjectedCrash, "before_journal_write"):
            runtime.create_grouped_matrices(
                [
                    (descriptor(), filled(2.0)),
                    (descriptor(), filled(3.0)),
                ]
            )
        self._simulate_process_crash(runtime)

        recovered = self._open()
        try:
            self.assertEqual(recovered.stats().object_count, 0)
            self.assertEqual(recovered.stats().manifest_count, 0)
            self.assertEqual(recovered.stats().page_version_count, 0)
            self.assertEqual(recovered.group_store.count(), 0)
            self.assertEqual(recovered.stats().disk_bytes, 0)
        finally:
            recovered.close()

    def test_crash_after_grouped_journal_fsync_recovers_all_members(self):
        crash = CrashOnce()
        crash.point = "after_journal_fsync"
        runtime = self._open(crash)
        with self.assertRaisesRegex(InjectedCrash, "after_journal_fsync"):
            runtime.create_grouped_matrices(
                [
                    (descriptor(), filled(2.0)),
                    (descriptor(), filled(3.0)),
                ]
            )
        object_ids = tuple(runtime._unpublished_roots)
        group_id = runtime.group_store.all()[0].group_id
        self._simulate_process_crash(runtime)

        recovered = self._open()
        try:
            group = recovered.open_group(group_id)
            self.assertEqual(group.describe()["generation"], 0)
            self.assertEqual(recovered.group_store.count(), 1)
            self.assertEqual(recovered.stats().object_count, 2)
            np.testing.assert_array_equal(recovered.open_matrix(object_ids[0]).read(), filled(2.0))
            np.testing.assert_array_equal(recovered.open_matrix(object_ids[1]).read(), filled(3.0))
        finally:
            recovered.close()


class GroupDurabilityTests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.store = Path(self._temporary.name) / "store"

    def tearDown(self):
        self._temporary.cleanup()

    def test_group_journal_recovery(self):
        crash = CrashOnce()
        config = StorageConfig(directory=self.store, durable=True, fault_hook=crash)
        runtime = Runtime.open(device="cpu", storage=config)
        a = runtime.create_matrix(descriptor(), filled(0.0))
        b = runtime.create_matrix(descriptor(), filled(1.0))
        group = runtime.begin_group([a, b])
        first = group.transaction(a)
        first.overwrite(filled(3.0))
        first.commit()
        second = group.transaction(b)
        second.overwrite(filled(4.0))
        second.commit()

        crash.point = "after_journal_fsync"
        with self.assertRaises(InjectedCrash):
            group.commit()
        runtime.close()

        runtime = Runtime.open(
            device="cpu", storage=StorageConfig(directory=self.store, durable=True)
        )
        self.assertEqual(runtime.group_store.count(), 1)
        recovered = runtime.open_group(group.group_id)
        self.assertEqual(recovered.describe()["generation"], 1)
        np.testing.assert_array_equal(runtime.open_matrix(a.object_id).read(), filled(3.0))
        np.testing.assert_array_equal(runtime.open_matrix(b.object_id).read(), filled(4.0))
        runtime.close()


if __name__ == "__main__":
    unittest.main()
