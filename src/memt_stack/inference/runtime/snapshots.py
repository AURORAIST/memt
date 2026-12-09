"""Snapshot backends for the inference state pool.

The default backend writes one shared ``.safetensors`` file per snapshot.  The
optional ``memt_stack.matrix_memory`` backend additionally publishes the same
tensors into :mod:`memt_stack.snapshot_store`, which keeps a per-rank,
crash-safe copy.  Reads prefer the matrix-memory copy and fall back to the
shared file; a successful file read backfills the per-rank copy.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from memt_stack.inference.protocol import SNAPSHOT_FORMAT
from memt_stack.inference.runtime.state.safetensors import (
    load_memory as _file_load_memory,
)
from memt_stack.inference.runtime.state.safetensors import (
    save_memory as _file_save_memory,
)
from memt_stack.inference.runtime.state.safetensors import (
    snapshot_path,
    tensor_fingerprint,
)
from memt_stack.snapshot_store import (
    SnapshotConflict,
    SnapshotCorrupt,
    SnapshotNotFound,
    TensorSnapshotStore,
)

__all__ = ["SNAPSHOT_FORMAT", "load_snapshot", "load_memory", "save_snapshot", "save_memory"]

BACKEND_FILE = "file"
BACKEND_MATRIX_MEMORY = "memt_stack.matrix_memory"
_BACKENDS = {None, BACKEND_FILE, "safetensors", BACKEND_MATRIX_MEMORY}

# One open store per (root, identity); tests clear and close this explicitly.
_STORES: dict[tuple[str, str], TensorSnapshotStore] = {}


def _check_backend(backend):
    if backend not in _BACKENDS:
        raise ValueError(f"unknown snapshot backend: {backend!r}")
    return backend


def _store_root(directory: Path | str, backend: str, rank: int) -> Path:
    return Path(directory) / backend / f"rank-{int(rank)}"


def _store_for(directory, identity, rank, *, create: bool):
    root = _store_root(directory, BACKEND_MATRIX_MEMORY, rank)
    cache_key = (str(root), identity)
    cached = _STORES.get(cache_key)
    if cached is not None:
        return cached
    if not create and not (root / "index.json").is_file():
        return None
    try:
        store = TensorSnapshotStore(root, metadata={"identity": identity}, device="cpu")
    except SnapshotCorrupt as error:
        raise ValueError("Snapshot model/encoding/format identity mismatch") from error
    _STORES[cache_key] = store
    return store


def _slot_tensors(pool, slot):
    tensors = {}
    for layer in pool.storage:
        if hasattr(pool, "read_layer"):
            tensor = pool.read_layer(slot, layer)
        else:
            tensor = pool.storage[layer][slot]
        tensors[f"memory.{layer}"] = tensor.detach().cpu().contiguous()
    return tensors


def _write_tensors(pool, slot, tensors, *, owner=None):
    if pool is None:
        return
    if hasattr(pool, "write_layer"):
        for layer in pool.storage:
            tensor = tensors.get(layer)
            if getattr(pool, "state_layout", None) == "paged":
                pool.write_layer(slot, layer, tensor, owner=owner)
            else:
                pool.write_layer(slot, layer, tensor)
        return
    for layer, data in pool.storage.items():
        tensor = tensors.get(layer)
        if tensor is None:
            data[slot].zero_()
        else:
            data[slot].copy_(tensor)


def _validate_tensors(pool, tensors):
    for layer, storage in pool.storage.items():
        tensor = tensors.get(layer)
        if tensor is None:
            continue
        if (
            tensor.dtype != torch.float32
            or tuple(tensor.shape) != tuple(storage.shape[1:])
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError("Snapshot requires finite FP32 tensors with exact layer shapes")


def save_memory(pool, slot, path, *, identity, overwrite=False, has_memory=True):
    """Write one shared safetensors file, tolerating minimal fake pools."""
    if hasattr(pool, "read_layer"):
        return _file_save_memory(
            pool, slot, path, identity=identity, overwrite=overwrite, has_memory=has_memory
        )
    from safetensors.torch import save_file

    if path.exists() and not overwrite:
        raise FileExistsError(str(path))
    tensors = _slot_tensors(pool, slot) if has_memory else {}
    size, digest = tensor_fingerprint(tensors)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".memt-state-")
    os.close(descriptor)
    try:
        save_file(
            tensors,
            temporary,
            metadata={"format": SNAPSHOT_FORMAT, "identity": identity},
        )
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {
        "file": path.name,
        "format": SNAPSHOT_FORMAT,
        "has_memory": has_memory,
        "bytes": size,
        "content_hash": digest,
    }


def load_memory(
    pool,
    slot,
    path,
    *,
    identity,
    before_write=None,
    verify_contents=None,
    owner=None,
    expected_hash=None,
):
    """Read a shared safetensors file, tolerating minimal fake pools."""
    if hasattr(pool, "write_layer"):
        return _file_load_memory(
            pool,
            slot,
            path,
            identity=identity,
            before_write=before_write,
            verify_contents=verify_contents,
            owner=owner,
            expected_hash=expected_hash,
        )
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            expected = {"format": SNAPSHOT_FORMAT, "identity": identity}
            if handle.metadata() != expected:
                raise ValueError("Snapshot model/encoding/format identity mismatch")
            names = {f"memory.{layer}": layer for layer in pool.storage}
            keys = set(handle.keys())
            if keys and keys != names.keys():
                raise ValueError("Snapshot memory layer set mismatch")
            tensors = (
                {layer: handle.get_tensor(name) for name, layer in names.items()}
                if keys
                else {}
            )
    except SafetensorError as error:
        raise ValueError("Invalid memory snapshot") from error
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
    return {"has_memory": bool(tensors), "bytes": size, "content_hash": digest}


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
