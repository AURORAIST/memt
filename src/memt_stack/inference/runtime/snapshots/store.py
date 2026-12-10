# 快照门面：按后端保存/加载，并优先读取每 rank 的矩阵记忆副本。

"""Snapshot facade over shared files and per-rank stores."""

from pathlib import Path

import numpy as np
import torch

from memt_stack.inference.protocol import SNAPSHOT_FORMAT
from memt_stack.inference.runtime.snapshots.backend import (
    BACKEND_MATRIX_MEMORY,
    _check_backend,
    _store_for,
)
from memt_stack.inference.runtime.snapshots.memory import load_memory, save_memory
from memt_stack.inference.runtime.snapshots.tensors import (
    _slot_tensors,
    _validate_tensors,
    _write_tensors,
)
from memt_stack.inference.runtime.state.safetensors import (
    snapshot_path,
    tensor_fingerprint,
)
from memt_stack.snapshot_store import SnapshotConflict, SnapshotCorrupt, SnapshotNotFound


def _publish_to_store(pool, slot, name, *, directory, identity, rank, overwrite):
    snapshot = _slot_tensors(pool, slot)
    if not snapshot:
        return None
    store = _store_for(directory, identity, rank, create=True)
    try:
        store.put(name, snapshot, overwrite=overwrite)
    except SnapshotConflict as error:
        raise FileExistsError(str(Path(directory) / name)) from error
    return store


def save_snapshot(
    pool,
    slot,
    snapshot_id,
    *,
    directory,
    identity,
    backend=None,
    rank=0,
    overwrite=False,
    has_memory=True,
):
    """Persist one snapshot through the requested backend."""
    _check_backend(backend)
    path = snapshot_path(directory, snapshot_id)
    result = save_memory(
        pool,
        slot,
        path,
        identity=identity,
        overwrite=overwrite,
        has_memory=has_memory,
    )
    result = {"snapshot_id": snapshot_id, **result}
    if backend == BACKEND_MATRIX_MEMORY and has_memory:
        _publish_to_store(
            pool,
            slot,
            snapshot_id,
            directory=path.parent,
            identity=identity,
            rank=rank,
            overwrite=overwrite,
        )
    return result


def load_snapshot(
    pool,
    slot,
    snapshot_id,
    *,
    directory,
    identity,
    backend=None,
    rank=0,
    before_write=None,
    verify_contents=None,
    owner=None,
    expected_hash=None,
):
    """Load one snapshot, preferring the per-rank matrix-memory copy."""
    _check_backend(backend)
    path = snapshot_path(directory, snapshot_id)
    if backend == BACKEND_MATRIX_MEMORY:
        store = _store_for(path.parent, identity, rank, create=False)
        if store is not None:
            try:
                snapshot = store.get(snapshot_id)
            except SnapshotNotFound:
                snapshot = None
            except SnapshotCorrupt as error:
                raise ValueError(
                    "Snapshot model/encoding/format identity mismatch"
                ) from error
            if snapshot is not None and snapshot.tensors:
                tensors = {
                    int(key.split(".", 1)[1]): torch.from_numpy(np.ascontiguousarray(value))
                    for key, value in snapshot.tensors.items()
                }
                _validate_tensors(pool, tensors)
                size, digest = tensor_fingerprint(
                    {f"memory.{layer}": tensor for layer, tensor in tensors.items()}
                )
                if expected_hash is not None and digest != expected_hash:
                    raise ValueError("Snapshot content hash mismatch")
                if verify_contents is not None:
                    verify_contents(tensors)
                if before_write is not None:
                    before_write()
                _write_tensors(pool, slot, tensors, owner=owner)
                return {
                    "snapshot_id": snapshot_id,
                    "file": snapshot_id,
                    "format": SNAPSHOT_FORMAT,
                    "has_memory": True,
                    "bytes": size,
                    "content_hash": digest,
                }
    loaded = load_memory(
        pool,
        slot,
        path,
        identity=identity,
        before_write=before_write,
        verify_contents=verify_contents,
        owner=owner,
        expected_hash=expected_hash,
    )
    result = {
        "snapshot_id": snapshot_id,
        "file": snapshot_id,
        "format": SNAPSHOT_FORMAT,
        **loaded,
    }
    if backend == BACKEND_MATRIX_MEMORY and loaded["has_memory"]:
        _publish_to_store(
            pool,
            slot,
            snapshot_id,
            directory=path.parent,
            identity=identity,
            rank=rank,
            overwrite=True,
        )
    return result
