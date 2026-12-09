import json
import os
import tempfile
import traceback
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np

from memt_stack.matrix_memory.errors import DataUnavailable

from memt_stack.snapshot_store import (
    INDEX_FORMAT,
    SnapshotConflict,
    SnapshotCorrupt,
    SnapshotNotFound,
    TensorSnapshotStore,
)

SPEC = {"layer.0": (np.float32, (4, 3)), "layer.1": (np.float32, (2, 2))}


def payload(seed=0):
    return {
        "layer.0": np.arange(12, dtype=np.float32).reshape(4, 3) + np.float32(seed),
        "layer.1": np.full((2, 2), seed, dtype=np.float32),
    }


class StoreTestCase(unittest.TestCase):
    tags = {"owner": "unit-test"}

    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        self._stores = []

    def tearDown(self):
        for store in self._stores:
            store.close()
        self._temporary.cleanup()

    def open_store(self, *, spec=SPEC, metadata=None, **kwargs):
        store = TensorSnapshotStore(
            self.directory, spec=spec, metadata=self.tags if metadata is None else metadata, **kwargs
        )
        self._stores.append(store)
        return store

    def index(self):
        path = self.directory / "index.json"
        if not path.exists():
            return {"entries": {}}
        return json.loads(path.read_text(encoding="utf-8"))

    def write_index(self, payload):
        (self.directory / "index.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def object_count(self, store):
        return store._runtime.stats().object_count


class GenericStoreTest(StoreTestCase):
    def test_round_trip_with_spec(self):
        store = self.open_store()
        description = store.put("run-1", payload(3), metadata={"epoch": "3"})

        self.assertEqual(description["key"], "run-1")
        self.assertEqual(description["tensors"], ["layer.0", "layer.1"])
        self.assertEqual(description["metadata"], {"epoch": "3"})
        self.assertEqual(store.keys(), ["run-1"])
        self.assertTrue(store.contains("run-1"))

        snapshot = store.get("run-1")
        self.assertEqual(snapshot.key, "run-1")
        self.assertEqual(snapshot.metadata, {"epoch": "3"})
        for name, expected in payload(3).items():
            np.testing.assert_array_equal(snapshot.tensors[name], expected)
            self.assertEqual(snapshot.tensors[name].dtype, np.float32)

    def test_round_trip_without_spec_keeps_dtypes(self):
        store = self.open_store(spec=None)
        tensors = {
            "weights": np.linspace(0, 1, 6, dtype=np.float64).reshape(3, 2),
            "indices": np.arange(4, dtype=np.int32),
            "mask": np.array([True, False, True]),
        }
        store.put("no-spec", tensors)

        snapshot = store.get("no-spec")
        self.assertEqual(snapshot.metadata, {})
        for name, expected in tensors.items():
            self.assertEqual(snapshot.tensors[name].dtype, expected.dtype)
            np.testing.assert_array_equal(snapshot.tensors[name], expected)

    def test_empty_snapshot_stores_no_group(self):
        store = self.open_store()
        store.put("empty", {}, metadata={"note": "no memory"})

        snapshot = store.get("empty")
        self.assertEqual(snapshot.tensors, {})
        self.assertEqual(snapshot.metadata, {"note": "no memory"})
        self.assertIsNone(self.index()["entries"]["empty"]["group_id"])
        self.assertEqual(self.object_count(store), 0)

    def test_survives_runtime_restart(self):
        store = self.open_store()
        store.put("durable", payload(7), metadata={"epoch": "7"})
        store.close()

        reopened = self.open_store()
        snapshot = reopened.get("durable")
        self.assertEqual(snapshot.metadata, {"epoch": "7"})
        for name, expected in payload(7).items():
            np.testing.assert_array_equal(snapshot.tensors[name], expected)

    def test_delete_drops_entry_and_reclaims_group(self):
        store = self.open_store()
        store.put("gone", payload())
        store.delete("gone")

        self.assertEqual(store.keys(), [])
        self.assertEqual(self.index()["entries"], {})
        self.assertEqual(self.object_count(store), 0)
        with self.assertRaises(SnapshotNotFound):
            store.get("gone")

    def test_unknown_key_is_reported(self):
        store = self.open_store()
        for call in (store.get, store.describe, store.delete):
            with self.assertRaises(SnapshotNotFound):
                call("missing")

    def test_page_shape_accepts_uniform_and_per_tensor_forms(self):
        uniform = self.open_store(page_shape=(2, 2))
        uniform.put("paged", payload(1))
        np.testing.assert_array_equal(uniform.get("paged").tensors["layer.0"], payload(1)["layer.0"])
        uniform.close()
        self._stores.remove(uniform)

        per_tensor = self.open_store(page_shape={"layer.0": (4, 3)})
        per_tensor.put("paged-2", payload(2))
        np.testing.assert_array_equal(
            per_tensor.get("paged-2").tensors["layer.1"], payload(2)["layer.1"]
        )


class OverwriteTest(StoreTestCase):
    def test_existing_key_requires_overwrite(self):
        store = self.open_store()
        store.put("same", payload(1), metadata={"epoch": "1"})
        with self.assertRaises(SnapshotConflict):
            store.put("same", payload(2))

        np.testing.assert_array_equal(store.get("same").tensors["layer.1"], payload(1)["layer.1"])
        self.assertEqual(store.get("same").metadata, {"epoch": "1"})

    def test_overwrite_replaces_group_and_reclaims_the_old_one(self):
        store = self.open_store()
        store.put("swap", payload(1))
        old_group = store.describe("swap")["group_id"]

        store.put("swap", payload(9), metadata={"epoch": "9"}, overwrite=True)
        new_group = store.describe("swap")["group_id"]

        self.assertNotEqual(old_group, new_group)
        np.testing.assert_array_equal(store.get("swap").tensors["layer.0"], payload(9)["layer.0"])
        self.assertEqual(store.get("swap").metadata, {"epoch": "9"})
        # Only the two live matrices of the new group remain.
        self.assertEqual(self.object_count(store), 2)


class ValidationTest(StoreTestCase):
    def check_rejected(self, store, tensors, **kwargs):
        with self.assertRaises(ValueError):
            store.put("bad", tensors, **kwargs)
        self.assertEqual(store.keys(), [])
        self.assertEqual(self.index()["entries"], {})
        self.assertEqual(self.object_count(store), 0)

    def test_rejects_incomplete_and_extra_tensors(self):
        store = self.open_store()
        self.check_rejected(store, {"layer.0": np.zeros((4, 3), np.float32)})
        extra = payload()
        extra["layer.9"] = np.zeros((1,), np.float32)
        self.check_rejected(store, extra)

    def test_rejects_wrong_dtype_and_shape(self):
        store = self.open_store()
        wrong_dtype = payload()
        wrong_dtype["layer.0"] = wrong_dtype["layer.0"].astype(np.float64)
        self.check_rejected(store, wrong_dtype)

        wrong_shape = payload()
        wrong_shape["layer.1"] = np.zeros((2, 3), np.float32)
        self.check_rejected(store, wrong_shape)

    def test_rejects_non_finite_values(self):
        store = self.open_store()
        nan = payload()
        nan["layer.0"][0, 0] = np.nan
        self.check_rejected(store, nan)

        infinite = payload()
        infinite["layer.1"][0, 0] = np.inf
        self.check_rejected(store, infinite)

    def test_rejects_non_numeric_tensors_without_spec(self):
        store = self.open_store(spec=None)
        self.check_rejected(store, {"labels": np.array(["a", "b"])})

    def test_rejects_scalar_and_unnamed_tensors(self):
        store = self.open_store(spec=None)
        self.check_rejected(store, {"scalar": np.float32(1.0)})
        self.check_rejected(store, {"": np.zeros((2,), np.float32)})

    def test_rejects_bad_keys(self):
        store = self.open_store()
        for key in ["", ".hidden", "with space", "a" * 121, 7, None]:
            with self.assertRaises(ValueError, msg=key):
                store.put(key, payload())

    def test_rejects_invalid_metadata(self):
        store = self.open_store()
        with self.assertRaises(TypeError):
            store.put("meta", payload(), metadata=["not", "a", "mapping"])
        with self.assertRaises(ValueError):
            store.put("meta", payload(), metadata={"epoch": 3})

    def test_rejects_page_shape_rank_mismatch(self):
        store = self.open_store(spec=None, page_shape=(2, 2))
        with self.assertRaises(ValueError):
            store.put("rank", {"tensor": np.zeros((2, 2, 2), np.float32)})

    def test_spec_and_page_shape_are_validated_at_construction(self):
        with self.assertRaises(ValueError):
            TensorSnapshotStore(self.directory / "spec-empty", spec={})
        with self.assertRaises(ValueError):
            TensorSnapshotStore(
                self.directory / "spec-dtype", spec={"x": ("not-a-dtype", (2,))}
            )
        with self.assertRaises(TypeError):
            TensorSnapshotStore(self.directory / "spec-type", spec=["x"])


class OwnershipAndCorruptionTest(StoreTestCase):
    def test_ownership_metadata_mismatch_fails_closed_on_open(self):
        store = self.open_store()
        store.put("one", payload())
        store.close()

        with self.assertRaises(SnapshotCorrupt):
            TensorSnapshotStore(self.directory, spec=SPEC, metadata={"owner": "other"})

    def test_spec_mismatch_fails_closed_on_open(self):
        store = self.open_store()
        store.put("one", payload())
        store.close()

        with self.assertRaises(SnapshotCorrupt):
            TensorSnapshotStore(
                self.directory,
                spec={"layer.0": (np.float32, (4, 3))},
                metadata=self.tags,
            )

    def test_dangling_group_reference_fails_closed(self):
        store = self.open_store()
        store.put("dangling", payload())
        store.close()

        payload_index = self.index()
        payload_index["entries"]["dangling"]["group_id"] = "group-missing"
        self.write_index(payload_index)

        reopened = self.open_store()
        with self.assertRaises(SnapshotCorrupt):
            reopened.get("dangling")

    def test_missing_tensor_behind_index_fails_closed(self):
        store = self.open_store()
        store.put("shrunk", payload())
        store.close()

        payload_index = self.index()
        payload_index["entries"]["shrunk"]["tensors"].pop("layer.1")
        self.write_index(payload_index)

        reopened = self.open_store()
        with self.assertRaises(SnapshotCorrupt):
            reopened.get("shrunk")

    def test_malformed_index_fails_closed(self):
        (self.directory / "index.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(SnapshotCorrupt):
            TensorSnapshotStore(self.directory, spec=SPEC, metadata=self.tags)

        (self.directory / "index.json").write_text(
            json.dumps({"format": INDEX_FORMAT, "metadata": self.tags, "entries": []}),
            encoding="utf-8",
        )
        with self.assertRaises(SnapshotCorrupt):
            TensorSnapshotStore(self.directory, spec=SPEC, metadata=self.tags)

    def test_missing_backing_page_file_is_reported_as_corrupt(self):
        # A snapshot can be listed in the index while its pages are gone (partial
        # disk loss, manual cleanup). The read must surface as SnapshotCorrupt so
        # callers can treat the store as a cache miss; leaking the runtime's
        # DataUnavailable used to crash the MemT scheduler.
        store = self.open_store()
        store.put("lost-pages", payload())

        class BrokenHandle:
            def read(self, *, snapshot=None):
                raise DataUnavailable("backing file missing")

        with mock.patch.object(
            store._runtime, "open_matrix", return_value=BrokenHandle()
        ):
            with self.assertRaises(SnapshotCorrupt) as caught:
                store.get("lost-pages")
        self.assertIsInstance(caught.exception.__cause__, DataUnavailable)

    def test_closed_store_rejects_operations(self):
        store = self.open_store()
        store.close()
        for call in (store.keys, lambda: store.get("x"), lambda: store.put("x", payload())):
            with self.assertRaises(Exception):
                call()


@contextmanager
def _fsync_calls_by_caller():
    """Count os.fsync calls grouped by the nearest named gmmr caller.

    Delegates to the real os.fsync so durability is preserved (a reopened store
    still reads the data back). Used to assert that one snapshot pays one data
    fsync and one metadata fsync regardless of how many tensors it holds.
    """
    real_fsync = os.fsync
    counts: dict[str, int] = {}

    def counting(fd):
        try:
            for frame in reversed(traceback.extract_stack()[:-1]):
                if frame.name in ("seal_pack", "append"):
                    counts[frame.name] = counts.get(frame.name, 0) + 1
                    break
        finally:
            return real_fsync(fd)

    os.fsync = counting
    try:
        yield counts
    finally:
        os.fsync = real_fsync


class BatchCommitTest(StoreTestCase):
    def test_one_pack_and_one_journal_per_snapshot_regardless_of_tensor_count(self):
        store = self.open_store(spec=None)
        one = {"a": np.arange(16, dtype=np.float32).reshape(4, 4)}
        two = {
            "a": np.arange(16, dtype=np.float32).reshape(4, 4),
            "b": np.arange(9, dtype=np.float32).reshape(3, 3),
        }
        # Warm the store: the first snapshot pays one-off journal/pack creation.
        store.put("warmup", one)

        with _fsync_calls_by_caller() as counts_one:
            store.put("one", one)
        with _fsync_calls_by_caller() as counts_two:
            store.put("two", two)

        # Batching: the data pack is sealed once and the journal is appended
        # once per snapshot, even when the snapshot holds several tensors.
        # Sealing pays two fsyncs (payload and pack directory) in both cases.
        self.assertEqual(counts_one.get("seal_pack"), 2)
        self.assertEqual(counts_one.get("append"), 1)
        self.assertEqual(counts_two.get("seal_pack"), 2)
        self.assertEqual(counts_two.get("append"), 1)

        # Round-trip both snapshots from the same store.
        np.testing.assert_array_equal(store.get("one").tensors["a"], one["a"])
        np.testing.assert_array_equal(store.get("two").tensors["a"], two["a"])
        np.testing.assert_array_equal(store.get("two").tensors["b"], two["b"])

    def test_batched_snapshot_survives_runtime_restart(self):
        store = self.open_store(spec=None)
        tensors = {
            "a": np.random.RandomState(0).randn(4, 4).astype(np.float32),
            "b": np.random.RandomState(1).randn(3, 2).astype(np.float32),
        }
        store.put("batched", tensors, metadata={"kind": "memory"})
        store.close()

        reopened = self.open_store(spec=None)
        snapshot = reopened.get("batched")
        self.assertEqual(snapshot.metadata, {"kind": "memory"})
        for name, expected in tensors.items():
            np.testing.assert_array_equal(snapshot.tensors[name], expected)


class BatchDeleteTest(StoreTestCase):
    def test_overwrite_fsync_count_is_constant_in_tensor_count(self):
        store = self.open_store(spec=None)
        one = {"a": np.arange(16, dtype=np.float32).reshape(4, 4)}
        two = {
            "a": np.arange(16, dtype=np.float32).reshape(4, 4),
            "b": np.arange(9, dtype=np.float32).reshape(3, 3),
        }
        # Publish both keys first; this warms the journal and pack files so the
        # measured overwrites pay only the steady-state cost.
        store.put("k1", one)
        store.put("k2", two)

        with _fsync_calls_by_caller() as counts_one:
            store.put("k1", one, overwrite=True)
        with _fsync_calls_by_caller() as counts_two:
            store.put("k2", two, overwrite=True)

        # Create path: one seal_pack (payload + directory fsync) and one journal
        # append. Delete path: one journal append for the delete decision
        # (group + all member roots) and one for the GC drop -- both independent
        # of how many tensors the superseded snapshot held.
        self.assertEqual(counts_one.get("seal_pack"), 2)
        self.assertEqual(counts_two.get("seal_pack"), 2)
        self.assertEqual(counts_one.get("append"), 3)
        self.assertEqual(counts_two.get("append"), 3)

        # The superseded groups were reclaimed; only the live objects remain.
        self.assertEqual(self.object_count(store), 3)
        np.testing.assert_array_equal(store.get("k1").tensors["a"], one["a"])
        np.testing.assert_array_equal(store.get("k2").tensors["a"], two["a"])
        np.testing.assert_array_equal(store.get("k2").tensors["b"], two["b"])

    def test_overwrite_survives_restart_and_reclaims_old_group_on_disk(self):
        store = self.open_store(spec=None)
        tensors = {
            "a": np.random.RandomState(0).randn(4, 4).astype(np.float32),
            "b": np.random.RandomState(1).randn(3, 2).astype(np.float32),
        }
        store.put("k", tensors)
        store.put(
            "k",
            {name: arr + 1 for name, arr in tensors.items()},
            overwrite=True,
            metadata={"epoch": "2"},
        )
        store.close()

        reopened = self.open_store(spec=None)
        snapshot = reopened.get("k")
        self.assertEqual(snapshot.metadata, {"epoch": "2"})
        for name, expected in tensors.items():
            np.testing.assert_array_equal(snapshot.tensors[name], expected + 1)
        # Recovery replayed the batched delete: the old group's objects are
        # gone from disk, leaving only the two live matrices.
        self.assertEqual(self.object_count(reopened), 2)

    def test_delete_reclaims_group_in_one_pass(self):
        store = self.open_store()
        store.put("doomed", payload(2))
        with _fsync_calls_by_caller() as counts:
            store.delete("doomed")
        # No new data is written; the delete decision and the GC drop are one
        # journal append each, regardless of tensor count.
        self.assertEqual(counts.get("seal_pack", 0), 0)
        self.assertEqual(counts.get("append", 0), 2)
        self.assertEqual(store.keys(), [])
        self.assertEqual(self.object_count(store), 0)


if __name__ == "__main__":
    unittest.main()
