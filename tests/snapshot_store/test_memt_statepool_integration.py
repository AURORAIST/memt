"""R4.2.5 — MemT CPU integration: real StatePool with the GMMR snapshot backend.

Unlike ``test_memt_server_seam.py`` (FakePool), these tests construct a real
``memt_stack.inference.runtime.state.StatePool`` and drive the server's own
``save_snapshot``/``load_snapshot`` API with ``backend="memt_stack.matrix_memory"``.

MemT's safetensors file layer calls ``os.fsync`` on a read-only descriptor and
``os.open`` on a directory, which are POSIX-only; on Windows that half is
replaced by an ``np.savez`` stand-in. The GMMR persistence path is real on
every platform.

Requires torch and memt_stack.inference on sys.path, e.g.:

    PYTHONPATH=<memt checkout>/inference python -m pytest \
        tests/snapshot_store/test_memt_statepool_integration.py
"""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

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

LAYERS = {0: (4, 6), 1: (5,)}
IDENTITY = "r425-cpu-integration"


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
            raise ValueError("identity mismatch")
        has_memory = bool(archive["has_memory"])
        tensors = {
            layer: archive[f"memory.{layer}"] for layer in pool.storage if has_memory
        }
    for layer, storage in pool.storage.items():
        if tensors:
            storage[slot].copy_(torch.from_numpy(tensors[layer]))
        else:
            storage[slot].zero_()
    return bool(tensors)


def _expected_layers(seed_base=1000):
    return {
        layer: np.random.default_rng(seed_base + layer).random(
            shape, dtype=np.float32)
        for layer, shape in LAYERS.items()
    }


@unittest.skipUnless(
    HAVE_TORCH and snapshots is not None,
    "requires the legacy memt_stack.inference.runtime.snapshots GMMR backend",
)
class MemTStatePoolIntegrationTests(unittest.TestCase):
    """Real-StatePool CPU integration for the GMMR snapshot backend."""

    identity = IDENTITY
    backend = "memt_stack.matrix_memory"

    def setUp(self):
        from memt_stack.inference.runtime.state import StatePool

        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)
        self.pool = StatePool(
            LAYERS,
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cpu",
        )
        self._patches = []
        if os.name != "posix":
            from unittest import mock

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
        # The snapshot layer caches one store per (root, identity, shapes);
        # close every store so the DurabilityManager directory lock releases
        # before the temporary directory is removed.
        for store in list(snapshots._STORES.values()):
            store.close()
        snapshots._STORES.clear()
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _fill(self, slot, layers):
        for layer, values in layers.items():
            self.pool.storage[layer][slot].copy_(torch.from_numpy(values))

    def _poison(self):
        for data in self.pool.storage.values():
            data.fill_(7.0)

    def _save(self, name, **kwargs):
        return snapshots.save_snapshot(
            self.pool,
            0,
            name,
            directory=str(self.directory),
            identity=self.identity,
            backend=self.backend,
            **kwargs,
        )

    def _load(self, slot, name, **kwargs):
        return snapshots.load_snapshot(
            self.pool,
            slot,
            name,
            directory=str(self.directory),
            identity=self.identity,
            backend=self.backend,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # 1. Fixed matrix update: save -> load element-wise round trip
    # ------------------------------------------------------------------

    def test_fixed_matrix_round_trip(self):
        layers = _expected_layers()
        self._fill(0, layers)
        self._save("primary.safetensors")
        # Destroy both slots to prove the load restores exact values.
        self._poison()
        result = self._load(1, "primary.safetensors")
        self.assertTrue(result["has_memory"])
        for layer, values in layers.items():
            np.testing.assert_array_equal(
                self.pool.storage[layer][1].numpy(), values
            )

    # ------------------------------------------------------------------
    # 2. Empty snapshot: has_memory=False zeroes the destination slot
    # ------------------------------------------------------------------

    def test_empty_snapshot_zeroes_slot(self):
        layers = _expected_layers()
        self._fill(0, layers)
        self._save("empty.safetensors", has_memory=False)
        self._poison()
        result = self._load(1, "empty.safetensors")
        self.assertFalse(result["has_memory"])
        for data in self.pool.storage.values():
            self.assertEqual(float(data[1].abs().sum()), 0.0)

    # ------------------------------------------------------------------
    # 3. Rank directory isolation
    # ------------------------------------------------------------------

    def test_rank_directories_are_isolated(self):
        layers = _expected_layers()
        self._fill(0, layers)
        self._save("rank0.safetensors", rank=0)
        self._save("rank1.safetensors", rank=1)
        for rank in (0, 1):
            index = self.directory / "memt_stack.matrix_memory" / f"rank-{rank}" / "index.json"
            self.assertTrue(index.is_file(), f"missing {index}")
        self.assertFalse(
            (self.directory / "memt_stack.matrix_memory" / "index.json").exists(),
            "a shared gmmr root must not exist next to the per-rank stores",
        )

    # ------------------------------------------------------------------
    # 4. The GMMR copy survives file removal
    # ------------------------------------------------------------------

    def test_gmmr_copy_survives_file_removal(self):
        layers = _expected_layers()
        self._fill(0, layers)
        self._save("survivor.safetensors")
        # Remove the file: the GMMR copy must serve the load.
        (self.directory / "survivor.safetensors").unlink()
        self._poison()
        result = self._load(1, "survivor.safetensors")
        self.assertTrue(result["has_memory"])
        for layer, values in layers.items():
            np.testing.assert_array_equal(
                self.pool.storage[layer][1].numpy(), values
            )

    # ------------------------------------------------------------------
    # 5. Duplicate export without overwrite is refused
    # ------------------------------------------------------------------

    def test_duplicate_export_requires_overwrite(self):
        layers = _expected_layers()
        self._fill(0, layers)
        self._save("dup.safetensors")
        with self.assertRaises(FileExistsError):
            self._save("dup.safetensors")

    # ------------------------------------------------------------------
    # 6. Identity mismatch is rejected
    # ------------------------------------------------------------------

    def test_identity_mismatch_is_rejected(self):
        layers = _expected_layers()
        self._fill(0, layers)
        self._save("ident.safetensors")
        # The GMMR store holds a per-directory writer lock; close the cached
        # store before reopening the same root with a different identity.
        for store in list(snapshots._STORES.values()):
            store.close()
        snapshots._STORES.clear()
        with self.assertRaises(ValueError):
            snapshots.load_snapshot(
                self.pool,
                1,
                "ident.safetensors",
                directory=str(self.directory),
                identity="another-identity",
                backend=self.backend,
            )

    # ------------------------------------------------------------------
    # 7. The other slot stays untouched
    # ------------------------------------------------------------------

    def test_other_slot_untouched(self):
        layers = _expected_layers()
        self._fill(0, layers)
        self._save("slot.safetensors")
        self._poison()
        result = self._load(1, "slot.safetensors")
        self.assertTrue(result["has_memory"])
        for layer, values in layers.items():
            np.testing.assert_array_equal(
                self.pool.storage[layer][1].numpy(), values
            )
        # Slot 0 holds the poison value, proving the load wrote slot 1 only.
        for data in self.pool.storage.values():
            self.assertTrue(bool(torch.all(data[0] == 7.0)))


if __name__ == "__main__":
    unittest.main()
