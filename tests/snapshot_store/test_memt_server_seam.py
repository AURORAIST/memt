"""End-to-end test of the MemT server seam (``MEMT_STATE_BACKEND=gmmr``).

The routing, validation, and GMMR persistence run against a fake pool. MemT's own
file layer calls ``os.fsync`` on a read-only descriptor and ``os.open`` on a
directory, which are POSIX-only, so on Windows that half is replaced by an
equivalent ``np.savez`` stand-in; the real safetensors path is unchanged and
still runs on Linux.
"""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_MEMT = importlib.util.find_spec("memt_stack.inference") is not None

if HAVE_TORCH and HAVE_MEMT:
    import torch

    try:
        from memt_stack.inference.runtime import snapshots
    except ImportError:
        # The consolidated integration line stores snapshots through
        # ``memt_stack.inference.runtime.state.safetensors``; the GMMR backend seam only
        # exists on the infra line these tests were written against.
        snapshots = None
else:
    snapshots = None

LAYERS = {0: (2, 3), 1: (4,)}
IDENTITY_ERROR = "Snapshot model/encoding/format identity mismatch"


def _portable_save_memory(pool, slot, path, *, identity, overwrite, has_memory):
    if path.exists() and not overwrite:
        raise FileExistsError(str(path))
    tensors = (
        {
            f"memory.{layer}": data[slot].detach().cpu().numpy()
            for layer, data in pool.storage.items()
        }
        if has_memory
        else {}
    )
    with open(path, "wb") as stream:
        np.savez(
            stream,
            identity=np.array(identity),
            has_memory=np.array(has_memory),
            **tensors,
        )
    return {
        "file": path.name,
        "format": snapshots.SNAPSHOT_FORMAT,
        "has_memory": has_memory,
    }


def _portable_load_memory(pool, slot, path, *, identity):
    with np.load(path) as archive:
        if str(archive["identity"]) != identity:
            raise ValueError(IDENTITY_ERROR)
        has_memory = bool(archive["has_memory"])
        tensors = {layer: archive[f"memory.{layer}"] for layer in pool.storage if has_memory}
    for layer, storage in pool.storage.items():
        if tensors:
            storage[slot].copy_(torch.from_numpy(tensors[layer]))
        else:
            storage[slot].zero_()
    return bool(tensors)


class FakePool:
    """Minimal stand-in for ``memt_stack.inference.runtime.state.StatePool``."""

    def __init__(self, slots=2):
        self.storage = {
            layer: torch.zeros((slots, *shape), dtype=torch.float32)
            for layer, shape in LAYERS.items()
        }

    def fill(self, slot, value):
        for data in self.storage.values():
            data[slot].fill_(value)


@unittest.skipUnless(
    HAVE_TORCH and snapshots is not None,
    "requires the legacy memt_stack.inference.runtime.snapshots GMMR backend",
)
class GmmrSnapshotBackendTest(unittest.TestCase):
    identity = "memt-identity-gmmr"

    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        self.pool = FakePool()
        self._patches = []
        if os.name != "posix":
            for name, replacement in (
                ("save_memory", _portable_save_memory),
                ("load_memory", _portable_load_memory),
            ):
                patcher = mock.patch.object(snapshots, name, replacement)
                patcher.start()
                self._patches.append(patcher)

    def tearDown(self):
        for patcher in self._patches:
            patcher.stop()
        self.close_stores()
        self._temporary.cleanup()

    @staticmethod
    def close_stores():
        for store in snapshots._STORES.values():
            store.close()
        snapshots._STORES.clear()

    def save(self, name, slot=0, rank=0, **kwargs):
        return snapshots.save_snapshot(
            self.pool,
            slot,
            name,
            directory=self.directory,
            identity=self.identity,
            backend="memt_stack.matrix_memory",
            rank=rank,
            **kwargs,
        )

    def load(self, name, slot=1, identity=None, backend="memt_stack.matrix_memory", rank=0):
        return snapshots.load_snapshot(
            self.pool,
            slot,
            name,
            directory=self.directory,
            identity=identity or self.identity,
            backend=backend,
            rank=rank,
        )

    def assert_slot_copied(self, slot=1):
        for layer, data in self.pool.storage.items():
            self.assertTrue(torch.equal(data[slot], data[0]), layer)

    def test_round_trip_keeps_file_and_gmmr_copy(self):
        self.pool.fill(0, 2.5)
        result = self.save("round-trip.safetensors")

        self.assertTrue(result["has_memory"])
        self.assertEqual(result["file"], "round-trip.safetensors")
        self.assertTrue((self.directory / "round-trip.safetensors").is_file())
        self.assertTrue(
            (self.directory / "memt_stack.matrix_memory" / "rank-0" / "index.json").is_file()
        )

        loaded = self.load("round-trip.safetensors")
        self.assertTrue(loaded["has_memory"])
        self.assert_slot_copied()

    def test_gmmr_read_survives_file_removal(self):
        self.pool.fill(0, 1.5)
        self.save("no-file.safetensors")
        (self.directory / "no-file.safetensors").unlink()

        loaded = self.load("no-file.safetensors")
        self.assertTrue(loaded["has_memory"])
        self.assert_slot_copied()

    def test_missing_index_entry_falls_back_to_the_file(self):
        self.pool.fill(0, 3.0)
        snapshots.save_snapshot(
            self.pool,
            0,
            "file-only.safetensors",
            directory=self.directory,
            identity=self.identity,
        )
        self.assertFalse((self.directory / "memt_stack.matrix_memory").exists())

        loaded = self.load("file-only.safetensors")
        self.assertTrue(loaded["has_memory"])
        self.assert_slot_copied()

    def test_rank_directories_are_isolated_and_backfilled(self):
        self.pool.fill(0, 6.0)
        self.save("ranked.safetensors", rank=0)

        self.assertTrue(
            (self.directory / "memt_stack.matrix_memory" / "rank-0" / "index.json").is_file()
        )
        self.assertFalse((self.directory / "memt_stack.matrix_memory" / "rank-1").exists())

        # Another worker falls back to the shared file, then caches its own copy.
        loaded = self.load("ranked.safetensors", rank=1)
        self.assertTrue(loaded["has_memory"])
        self.assert_slot_copied()
        self.assertTrue(
            (self.directory / "memt_stack.matrix_memory" / "rank-1" / "index.json").is_file()
        )

        # The local copy now serves this rank even without the shared file.
        (self.directory / "ranked.safetensors").unlink()
        loaded = self.load("ranked.safetensors", rank=1)
        self.assertTrue(loaded["has_memory"])
        self.assert_slot_copied()

    def test_empty_snapshot_zeroes_the_slot(self):
        self.pool.fill(1, 9.0)
        result = self.save("empty.safetensors", has_memory=False)
        self.assertFalse(result["has_memory"])

        self.pool.fill(1, 9.0)
        loaded = self.load("empty.safetensors")
        self.assertFalse(loaded["has_memory"])
        for data in self.pool.storage.values():
            self.assertEqual(float(data[1].abs().sum()), 0.0)

    def test_existing_name_requires_overwrite(self):
        self.pool.fill(0, 1.0)
        self.save("once.safetensors")
        with self.assertRaises(FileExistsError):
            self.save("once.safetensors")

        self.pool.fill(0, 4.0)
        self.save("once.safetensors", overwrite=True)
        self.load("once.safetensors")
        self.assert_slot_copied()

    def test_identity_mismatch_fails_closed(self):
        self.pool.fill(0, 1.0)
        self.save("tagged.safetensors")
        # A different identity means a different deployment, i.e. a fresh worker.
        self.close_stores()
        with self.assertRaises(ValueError):
            self.load("tagged.safetensors", identity="another-identity")

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(ValueError):
            snapshots.save_snapshot(
                self.pool,
                0,
                "x.safetensors",
                directory=self.directory,
                identity=self.identity,
                backend="elsewhere",
            )

    def test_default_backend_does_not_create_a_memt_stack_store(self):
        self.pool.fill(0, 1.0)
        snapshots.save_snapshot(
            self.pool,
            0,
            "plain.safetensors",
            directory=self.directory,
            identity=self.identity,
        )
        self.assertFalse((self.directory / "memt_stack.matrix_memory").exists())


if __name__ == "__main__":
    unittest.main()
