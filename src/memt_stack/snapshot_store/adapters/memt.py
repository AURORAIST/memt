"""MemT case adapter: per-layer FP32 memory slots over the generic store.

MemT names a snapshot with a ``.safetensors``-style key, pins the state directory
to a model/encoding ``identity``, and addresses tensors by memory layer. This
module (the reference adapter for :mod:`memt_stack.snapshot_store`) maps that vocabulary onto
the kernel:

* ``spec`` = ``memory.<layer>`` -> FP32 with that layer's per-slot shape
* store metadata = ``{"identity": <identity>}``, so a directory written for one
  model/encoding can never be read by another
* per-snapshot metadata = ``{"has_memory": "true"|"false"}``, which is how MemT
  represents a session that has published no memory yet

It deliberately does not import torch; the server converts its GPU slots to and
from NumPy on either side of these calls.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..store import (
    SnapshotConflict,
    SnapshotCorrupt,
    SnapshotNotFound,
    StoreError,
    TensorSnapshotStore,
)

__all__ = [
    "MEMT_SNAPSHOT_FORMAT",
    "MemtSnapshotStore",
    "SnapshotConflict",
    "SnapshotCorrupt",
    "SnapshotNotFound",
    "StoreError",
]

# Mirrors memt_stack.inference.protocol.SNAPSHOT_FORMAT. The adapter cannot import the
# server package without inverting the dependency, so the value is pinned here.
MEMT_SNAPSHOT_FORMAT = "memt-memory-v1"
TENSOR_PREFIX = "memory."
LAYER_DTYPE = np.dtype("float32")


def _layer_shapes(layer_shapes) -> dict[int, tuple[int, ...]]:
    if not isinstance(layer_shapes, Mapping):
        raise TypeError("layer_shapes must be a mapping of layer -> shape")
    shapes = {}
    for layer, shape in layer_shapes.items():
        if not isinstance(layer, int) or isinstance(layer, bool) or layer < 0:
            raise ValueError("layer keys must be non-negative integers")
        dims = tuple(shape)
        if not dims:
            raise ValueError(f"layer {layer} needs a rank >= 1 memory shape")
        if any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 for dim in dims
        ):
            raise ValueError(f"layer {layer} shape dimensions must be positive integers")
        shapes[layer] = dims
    if not shapes:
        raise ValueError("layer_shapes must describe at least one memory layer")
    return shapes


class MemtSnapshotStore:
    """MemT-shaped front end: layer-keyed FP32 tensors plus ``has_memory``."""

    def __init__(
        self, directory, identity, layer_shapes, *, page_shape=None, device="cpu"
    ):
        if not isinstance(identity, str) or not identity:
            raise ValueError("identity must be a non-empty string")
        self._shapes = _layer_shapes(layer_shapes)
        self._layers = {f"{TENSOR_PREFIX}{layer}": layer for layer in self._shapes}
        self._store = TensorSnapshotStore(
            directory,
            spec={
                tensor: (LAYER_DTYPE, self._shapes[layer])
                for tensor, layer in self._layers.items()
            },
            metadata={"identity": identity},
            page_shape=page_shape,
            device=device,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self) -> None:
        self._store.close()

    def save(self, name, layers, *, has_memory=True, overwrite=False):
        """Publish one MemT snapshot and return MemT-shaped metadata."""
        if not isinstance(has_memory, bool):
            raise TypeError("has_memory must be a boolean")
        tensors = (
            {f"{TENSOR_PREFIX}{layer}": array for layer, array in layers.items()}
            if has_memory
            else {}
        )
        self._store.put(
            name,
            tensors,
            metadata={"has_memory": "true" if has_memory else "false"},
            overwrite=overwrite,
        )
        return {
            "snapshot_id": name,
            "file": name,
            "format": MEMT_SNAPSHOT_FORMAT,
            "has_memory": has_memory,
        }

    def load(self, name) -> dict[int, np.ndarray]:
        """Read one snapshot back; an empty result means ``has_memory`` is false."""
        snapshot = self._store.get(name)
        flag = snapshot.metadata.get("has_memory")
        if flag not in ("true", "false"):
            raise SnapshotCorrupt(f"snapshot {name!r} has no has_memory flag")
        if flag == "false":
            if snapshot.tensors:
                raise SnapshotCorrupt(f"snapshot {name!r} has no memory but holds tensors")
            return {}
        layers = {}
        for tensor, array in snapshot.tensors.items():
            layer = self._layers.get(tensor)
            if layer is None:
                raise SnapshotCorrupt(f"snapshot {name!r} has an unknown tensor {tensor!r}")
            layers[layer] = array
        return layers

    def contains(self, name) -> bool:
        return self._store.contains(name)

    def names(self) -> list[str]:
        return self._store.keys()

    def describe(self, name) -> dict:
        description = self._store.describe(name)
        return {
            "snapshot_id": name,
            "identity": self._store.metadata.get("identity"),
            "has_memory": description["metadata"].get("has_memory") == "true",
            "group_id": description["group_id"],
            "layers": sorted(
                self._layers[tensor]
                for tensor in description["tensors"]
                if tensor in self._layers
            ),
        }

    def delete(self, name) -> None:
        self._store.delete(name)
