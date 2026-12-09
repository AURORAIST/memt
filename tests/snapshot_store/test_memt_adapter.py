import tempfile
import unittest
from pathlib import Path

import numpy as np

from memt_stack.snapshot_store import SnapshotConflict, SnapshotCorrupt, SnapshotNotFound
from memt_stack.snapshot_store.adapters.memt import MEMT_SNAPSHOT_FORMAT, MemtSnapshotStore

SHAPES = {0: (4, 3), 1: (2, 2)}


def layers(seed=0):
    return {
        0: np.arange(12, dtype=np.float32).reshape(4, 3) + np.float32(seed),
        1: np.full((2, 2), seed, dtype=np.float32),
    }


class MemtAdapterTest(unittest.TestCase):
    identity = "memt-identity-test"

    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        self._stores = []

    def tearDown(self):
        for store in self._stores:
            store.close()
        self._temporary.cleanup()

    def open_store(self, *, identity=None, shapes=None, **kwargs):
        store = MemtSnapshotStore(
            self.directory, identity or self.identity, shapes or SHAPES, **kwargs
        )
        self._stores.append(store)
        return store

    def test_round_trip_returns_memt_metadata(self):
        store = self.open_store()
        result = store.save("session-1.safetensors", layers(3))

        self.assertEqual(result["snapshot_id"], "session-1.safetensors")
        self.assertEqual(result["file"], "session-1.safetensors")
        self.assertEqual(result["format"], MEMT_SNAPSHOT_FORMAT)
        self.assertTrue(result["has_memory"])
        self.assertEqual(store.names(), ["session-1.safetensors"])
        self.assertTrue(store.contains("session-1.safetensors"))

        loaded = store.load("session-1.safetensors")
        self.assertEqual(sorted(loaded), [0, 1])
        for layer, expected in layers(3).items():
            np.testing.assert_array_equal(loaded[layer], expected)
            self.assertEqual(loaded[layer].dtype, np.float32)

    def test_describe_reports_identity_and_layers(self):
        store = self.open_store()
        store.save("s.safetensors", layers())

        described = store.describe("s.safetensors")
        self.assertEqual(described["identity"], self.identity)
        self.assertEqual(described["layers"], [0, 1])
        self.assertTrue(described["group_id"].startswith("group-"))

    def test_survives_runtime_restart(self):
        store = self.open_store()
        store.save("durable.safetensors", layers(7))
        store.close()

        reopened = self.open_store()
        for layer, expected in layers(7).items():
            np.testing.assert_array_equal(
                reopened.load("durable.safetensors")[layer], expected
            )

    def test_empty_snapshot_stores_no_group(self):
        store = self.open_store()
        result = store.save("empty.safetensors", {}, has_memory=False)

        self.assertFalse(result["has_memory"])
        self.assertEqual(store.load("empty.safetensors"), {})
        self.assertEqual(store._store._runtime.stats().object_count, 0)

    def test_delete_drops_snapshot_and_reclaims_group(self):
        store = self.open_store()
        store.save("gone.safetensors", layers())
        store.delete("gone.safetensors")

        self.assertEqual(store.names(), [])
        self.assertEqual(store._store._runtime.stats().object_count, 0)
        with self.assertRaises(SnapshotNotFound):
            store.load("gone.safetensors")

    def test_existing_name_requires_overwrite(self):
        store = self.open_store()
        store.save("same.safetensors", layers(1))
        with self.assertRaises(SnapshotConflict):
            store.save("same.safetensors", layers(2))

        np.testing.assert_array_equal(
            store.load("same.safetensors")[1], layers(1)[1]
        )

    def test_overwrite_replaces_content(self):
        store = self.open_store()
        store.save("swap.safetensors", layers(1))
        store.save("swap.safetensors", layers(9), overwrite=True)
        np.testing.assert_array_equal(store.load("swap.safetensors")[0], layers(9)[0])

    def test_identity_mismatch_fails_closed_on_open(self):
        store = self.open_store()
        store.save("one.safetensors", layers())
        store.close()

        with self.assertRaises(SnapshotCorrupt):
            MemtSnapshotStore(self.directory, "other-identity", SHAPES)

    def test_layer_geometry_mismatch_fails_closed_on_open(self):
        store = self.open_store()
        store.save("one.safetensors", layers())
        store.close()

        with self.assertRaises(SnapshotCorrupt):
            MemtSnapshotStore(self.directory, self.identity, {0: (4, 3)})

    def check_rejected(self, store, payload_layers):
        with self.assertRaises(ValueError):
            store.save("bad.safetensors", payload_layers)
        self.assertEqual(store.names(), [])

    def test_rejects_wrong_layer_set(self):
        store = self.open_store()
        self.check_rejected(store, {0: np.zeros((4, 3), np.float32)})
        extra = layers()
        extra[9] = np.zeros((1,), np.float32)
        self.check_rejected(store, extra)

    def test_rejects_wrong_shape_dtype_and_non_finite(self):
        store = self.open_store()
        wrong_shape = layers()
        wrong_shape[1] = np.zeros((2, 3), np.float32)
        self.check_rejected(store, wrong_shape)

        wrong_dtype = layers()
        wrong_dtype[0] = wrong_dtype[0].astype(np.float64)
        self.check_rejected(store, wrong_dtype)

        nan = layers()
        nan[0][0, 0] = np.nan
        self.check_rejected(store, nan)

    def test_rejects_invalid_names(self):
        store = self.open_store()
        for name in ["", ".hidden.safetensors", "with space.safetensors", "a" * 121]:
            with self.assertRaises(ValueError, msg=name):
                store.save(name, layers())

    def test_rejects_unknown_snapshot(self):
        store = self.open_store()
        with self.assertRaises(SnapshotNotFound):
            store.load("missing.safetensors")


if __name__ == "__main__":
    unittest.main()
