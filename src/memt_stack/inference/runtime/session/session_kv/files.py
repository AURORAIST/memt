# KV 副本的 safetensors 读写；文件名不以 .safetensors 结尾以免被快照列表扫描。

"""Safetensors persistence for session KV copies."""

import os
import tempfile
from pathlib import Path

from memt_stack.inference.runtime.session.session_kv.state import KV_FORMAT


def _write(path, length, layers, *, identity):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"format": KV_FORMAT, "identity": identity, "tokens": str(length)}
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".memt-kv-")
    os.close(descriptor)
    try:
        save_file(
            {name: tensor.contiguous() for name, tensor in layers.items()},
            temporary,
            metadata=metadata,
        )
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        # An eviction always owns the id it writes, so this copy replaces the
        # previous generation of the same session instead of colliding with it.
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _read(path, *, identity):
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            names = set(handle.keys())
            if (
                metadata.get("format") != KV_FORMAT
                or metadata.get("identity") != identity
            ):
                raise ValueError("Session KV identity mismatch")
            layers = {name: handle.get_tensor(name) for name in names}
        length = int(metadata.get("tokens", "0"))
    except SafetensorError as error:
        raise ValueError("Invalid session KV") from error
    return length, layers
