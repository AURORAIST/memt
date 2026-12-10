# 共享 safetensors 文件的保存与加载，容忍最小 fake pool。

"""Shared safetensors memory persistence."""

import os
import tempfile
from pathlib import Path

from memt_stack.inference.protocol import SNAPSHOT_FORMAT
from memt_stack.inference.runtime.snapshots.tensors import (
    _slot_tensors,
    _validate_tensors,
    _write_tensors,
)
from memt_stack.inference.runtime.state.safetensors import (
    load_memory as _file_load_memory,
)
from memt_stack.inference.runtime.state.safetensors import (
    save_memory as _file_save_memory,
)
from memt_stack.inference.runtime.state.safetensors import tensor_fingerprint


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
