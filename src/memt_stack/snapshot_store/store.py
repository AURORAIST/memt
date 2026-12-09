"""Atomic, crash-safe snapshots of named NumPy tensors, backed by GMMR groups.

A snapshot is one key -> one GMMR group holding one matrix per tensor name.
Republishing a key creates a fresh group and only then swaps the index entry, so
a crash can never leave the index pointing at a group that does not exist.

Layout::

    <directory>/index.json    key -> {group_id, tensors, metadata}
    <directory>/runtime/      private GMMR storage

Rules this module enforces:

* ``index.json`` is written last and atomically (temp file, fsync,
  ``os.replace``, directory fsync on POSIX). It is the only key -> ID map; GMMR
  group and object IDs stay opaque and internal.
* The ``metadata`` passed to the constructor is the ownership tag of the whole
  directory. Opening with a different tag fails closed, which is how callers pin
  a snapshot directory to one model, encoding, or dataset revision.
* The optional ``spec`` (tensor name -> dtype and shape) is enforced on write and
  again on read-back. Without a spec the kernel stores whatever numeric arrays it
  is given and validates values only.
* Single writer per directory: GMMR locks the directory, so a second store on the
  same path fails loudly instead of corrupting it. Threads of one process are
  serialised by an internal lock.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Runtime, StorageConfig

__all__ = [
    "INDEX_FORMAT",
    "MAX_KEY_LENGTH",
    "Snapshot",
    "SnapshotConflict",
    "SnapshotCorrupt",
    "SnapshotNotFound",
    "StoreError",
    "TensorSnapshotStore",
]

INDEX_FORMAT = "gmmr-store-index-v1"
MAX_KEY_LENGTH = 120
INDEX_FILE = "index.json"
RUNTIME_DIRECTORY = "runtime"

_KEY_PATTERN = re.compile(rf"[A-Za-z0-9_.-]{{1,{MAX_KEY_LENGTH}}}")


class StoreError(RuntimeError):
    """Base class for snapshot store failures."""


class SnapshotNotFound(StoreError):
    """The key is not present in the index."""


class SnapshotConflict(StoreError):
    """The key already exists and ``overwrite`` was not requested."""


class SnapshotCorrupt(StoreError):
    """The index, the spec, or the group behind a key does not match."""


@dataclass(frozen=True)
class Snapshot:
    """One published snapshot: named tensors plus caller metadata."""

    key: str
    tensors: dict[str, np.ndarray]
    metadata: dict[str, str]


def _check_key(key) -> str:
    if (
        not isinstance(key, str)
        or _KEY_PATTERN.fullmatch(key) is None
        or key.startswith(".")
    ):
        raise ValueError(
            f"snapshot key must match [A-Za-z0-9_.-]{{1,{MAX_KEY_LENGTH}}} "
            "and must not start with '.'"
        )
    return key


def _normalize_metadata(metadata, *, what: str) -> dict[str, str]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError(f"{what} must be a mapping of string -> string")
    normalized = {}
    for name, value in metadata.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{what} keys must be non-empty strings")
        if not isinstance(value, str):
            raise ValueError(f"{what} value for {name!r} must be a string")
        normalized[name] = value
    return normalized


def _is_numeric(dtype) -> bool:
    return np.issubdtype(dtype, np.number) or np.issubdtype(dtype, np.bool_)


def _check_positive_dims(dims, what: str) -> tuple[int, ...]:
    if not dims:
        raise ValueError(f"{what} needs a rank >= 1")
    if any(not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 for dim in dims):
        raise ValueError(f"{what} dimensions must be positive integers")
    return tuple(dims)


def _normalize_spec(spec) -> dict[str, tuple[np.dtype, tuple[int, ...]]] | None:
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise TypeError("spec must be a mapping of tensor name -> (dtype, shape)")
    normalized = {}
    for name, value in spec.items():
        if not isinstance(name, str) or not name:
            raise ValueError("spec tensor names must be non-empty strings")
        try:
            dtype, shape = value
        except (TypeError, ValueError) as exc:
            raise ValueError(f"spec entry {name!r} must be (dtype, shape)") from exc
        try:
            dtype = np.dtype(dtype)
        except TypeError as exc:
            raise ValueError(f"spec tensor {name!r} has an unsupported dtype") from exc
        if not _is_numeric(dtype):
            raise ValueError(f"spec tensor {name!r} must be numeric, got {dtype}")
        normalized[name] = (dtype, _check_positive_dims(tuple(shape), f"spec tensor {name!r}"))
    if not normalized:
        raise ValueError("spec must describe at least one tensor")
    return normalized


def _normalize_page_shape(page_shape):
    if page_shape is None:
        return None
    if isinstance(page_shape, Mapping):
        pages = {}
        for name, page in page_shape.items():
            if not isinstance(name, str) or not name:
                raise ValueError("page_shape keys must be non-empty strings")
            pages[name] = _check_positive_dims(tuple(page), f"page_shape for {name!r}")
        return pages
    return _check_positive_dims(tuple(page_shape), "page_shape")


def _fsync_directory(path: Path) -> None:
    # Windows cannot open a directory for fsync; the rename is still atomic there.
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class TensorSnapshotStore:
    """Publish and read named tensor snapshots with one atomic index swap.

    ``directory`` holds ``index.json`` plus a private ``runtime/`` GMMR
    directory. ``metadata`` is the ownership tag of that directory; ``spec``
    optionally pins the tensor names, dtypes, and shapes that may be stored.
    ``page_shape`` optionally coarsens the GMMR page grid per tensor name; the
    default keeps one page per tensor.
    """

    def __init__(
        self,
        directory,
        *,
        spec=None,
        metadata=None,
        page_shape=None,
        device="cpu",
    ):
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        self._index_path = self._directory / INDEX_FILE
        self._spec = _normalize_spec(spec)
        self._metadata = _normalize_metadata(metadata, what="store metadata")
        self._page_shape = _normalize_page_shape(page_shape)
        self._lock = threading.RLock()
        self._closed = False
        self._runtime = Runtime.open(
            device=device,
            storage=StorageConfig(
                directory=self._directory / RUNTIME_DIRECTORY, durable=True
            ),
        )
        try:
            self._index = self._read_index()
        except BaseException:
            self._runtime.close()
            self._closed = True
            raise

    # -- lifecycle -------------------------------------------------------- #

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._runtime.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise StoreError("snapshot store is closed")

    @property
    def metadata(self) -> dict[str, str]:
        return dict(self._metadata)

    # -- index ------------------------------------------------------------ #

    def _spec_payload(self) -> dict | None:
        if self._spec is None:
            return None
        return {
            name: {"dtype": dtype.name, "shape": list(shape)}
            for name, (dtype, shape) in self._spec.items()
        }

    def _read_index(self) -> dict:
        if not self._index_path.exists():
            return {}
        try:
            payload = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SnapshotCorrupt(f"unreadable snapshot index at {self._index_path}") from exc
        if not isinstance(payload, dict) or payload.get("format") != INDEX_FORMAT:
            raise SnapshotCorrupt("snapshot index has an unexpected format marker")
        if payload.get("metadata") != self._metadata:
            raise SnapshotCorrupt(
                "snapshot index belongs to a different ownership metadata tag"
            )
        recorded_spec = payload.get("spec")
        if recorded_spec is not None and self._spec is not None:
            if recorded_spec != self._spec_payload():
                raise SnapshotCorrupt(
                    "snapshot index was written with a different tensor spec"
                )
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            raise SnapshotCorrupt("snapshot index has no entries table")
        for key, entry in entries.items():
            self._check_entry(key, entry)
        return entries

    def _check_entry(self, key, entry) -> None:
        if not isinstance(entry, dict):
            raise SnapshotCorrupt(f"snapshot index entry {key!r} is not an object")
        tensors = entry.get("tensors")
        if not isinstance(tensors, dict):
            raise SnapshotCorrupt(f"snapshot {key!r} has no tensor table")
        for name, object_id in tensors.items():
            if not isinstance(name, str) or not name:
                raise SnapshotCorrupt(f"snapshot {key!r} has an empty tensor name")
            if not isinstance(object_id, str) or not object_id:
                raise SnapshotCorrupt(f"snapshot {key!r} tensor {name!r} has no object ID")
        metadata = entry.get("metadata")
        if not isinstance(metadata, dict) or any(
            not isinstance(name, str) or not isinstance(value, str)
            for name, value in metadata.items()
        ):
            raise SnapshotCorrupt(f"snapshot {key!r} has invalid metadata")
        group_id = entry.get("group_id")
        if tensors and (not isinstance(group_id, str) or not group_id):
            raise SnapshotCorrupt(f"snapshot {key!r} has no group")
        if not tensors and group_id is not None:
            raise SnapshotCorrupt(f"snapshot {key!r} has a group but no tensors")

    def _write_index(self, entries: dict) -> None:
        payload = {
            "format": INDEX_FORMAT,
            "metadata": self._metadata,
            "spec": self._spec_payload(),
            "entries": entries,
        }
        blob = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        temporary = self._directory / f".{INDEX_FILE}.tmp"
        with open(temporary, "wb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self._index_path)
        _fsync_directory(self._directory)

    # -- validation -------------------------------------------------------- #

    def _page_for(self, name: str, shape: tuple[int, ...]) -> tuple[int, ...]:
        if self._page_shape is None:
            return shape
        if isinstance(self._page_shape, dict):
            page = self._page_shape.get(name, shape)
        else:
            page = self._page_shape
        if len(page) != len(shape):
            raise ValueError(
                f"page_shape rank {len(page)} does not match tensor {name!r} rank {len(shape)}"
            )
        return tuple(min(dim, bound) for dim, bound in zip(shape, page))

    def _validate_tensors(self, key: str, tensors) -> dict[str, np.ndarray]:
        if not isinstance(tensors, Mapping):
            raise TypeError("tensors must be a mapping of name -> array")
        prepared: dict[str, np.ndarray] = {}
        for name, data in tensors.items():
            if not isinstance(name, str) or not name:
                raise ValueError("tensor names must be non-empty strings")
            array = np.asarray(data)
            if not _is_numeric(array.dtype):
                raise ValueError(
                    f"snapshot {key!r} tensor {name!r} must be numeric, got {array.dtype}"
                )
            if array.ndim < 1:
                raise ValueError(f"snapshot {key!r} tensor {name!r} must have rank >= 1")
            if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
                raise ValueError(f"snapshot {key!r} tensor {name!r} contains non-finite values")
            if self._spec is not None:
                if name not in self._spec:
                    raise ValueError(f"snapshot {key!r} has unexpected tensor {name!r}")
                dtype, shape = self._spec[name]
                if array.dtype != dtype:
                    raise ValueError(
                        f"snapshot {key!r} tensor {name!r} must be {dtype}, got {array.dtype}"
                    )
                if tuple(array.shape) != shape:
                    raise ValueError(
                        f"snapshot {key!r} tensor {name!r} shape {tuple(array.shape)} "
                        f"!= expected {shape}"
                    )
            prepared[name] = np.ascontiguousarray(array)
        # An empty mapping is a valid "no content" snapshot; a partial one is not.
        if self._spec is not None and prepared:
            missing = sorted(set(self._spec) - set(prepared))
            if missing:
                raise ValueError(f"snapshot {key!r} is missing tensors {missing}")
        return prepared

    # -- public API -------------------------------------------------------- #

    def put(self, key, tensors, *, metadata=None, overwrite=False):
        """Publish one snapshot atomically and return its description."""
        key = _check_key(key)
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean")
        prepared = self._validate_tensors(key, tensors)
        entry_metadata = _normalize_metadata(metadata, what="snapshot metadata")
        with self._lock:
            self._ensure_open()
            existing = self._index.get(key)
            if existing is not None and not overwrite:
                raise SnapshotConflict(f"snapshot {key!r} already exists")

            handles = []
            objects: dict[str, str] = {}
            group_id = None
            try:
                if prepared:
                    # Create every tensor and the group in one commit: all
                    # pages share one pack and one journal append, so a
                    # snapshot pays one data fsync and one metadata fsync
                    # instead of one per tensor plus one for the group.
                    names = sorted(prepared)
                    items = []
                    for name in names:
                        data = prepared[name]
                        descriptor = MatrixDescriptor(
                            dtype=data.dtype.name,
                            shape=data.shape,
                            page_shape=self._page_for(name, data.shape),
                            layout=LayoutDescriptor(
                                layout_id="snapshot-c-order",
                                axis_order=tuple(range(data.ndim)),
                            ),
                        )
                        items.append((descriptor, data))
                    handles, group_id = self._runtime.create_grouped_matrices(items)
                    for name, handle in zip(names, handles):
                        objects[name] = handle.object_id
            except BaseException:
                self._release(group_id, objects, strict=False)
                raise

            entries = dict(self._index)
            entries[key] = {
                "group_id": group_id,
                "tensors": objects,
                "metadata": entry_metadata,
            }
            try:
                self._write_index(entries)
            except BaseException:
                self._release(group_id, objects, strict=False)
                raise
            self._index = entries
            if existing is not None:
                # The new root is already durable; the superseded group is garbage.
                self._release(
                    existing.get("group_id"), existing.get("tensors") or {}, strict=False
                )
            return self.describe(key)

    def get(self, key) -> Snapshot:
        """Read every tensor of one key from a single consistent group view."""
        key = _check_key(key)
        with self._lock:
            self._ensure_open()
            entry = self._index.get(key)
            if entry is None:
                raise SnapshotNotFound(f"snapshot {key!r} is not in this store")
            objects = entry["tensors"]
            metadata = dict(entry["metadata"])
            if not objects:
                return Snapshot(key, {}, metadata)
            group_id = entry["group_id"]
            try:
                group = self._runtime.open_group(group_id)
            except Exception as exc:
                raise SnapshotCorrupt(
                    f"snapshot {key!r} references missing group {group_id}"
                ) from exc
            view = group.snapshot()
            try:
                tensors = {}
                for name, object_id in objects.items():
                    member = view.snapshot_for(object_id)
                    if member is None:
                        raise SnapshotCorrupt(
                            f"snapshot {key!r} group has no member {object_id}"
                        )
                    tensors[name] = self._read_tensor(key, name, object_id, member)
            finally:
                view.close()
            if self._spec is not None:
                missing = sorted(set(self._spec) - set(tensors))
                if missing:
                    raise SnapshotCorrupt(f"snapshot {key!r} is missing tensors {missing}")
            return Snapshot(key, tensors, metadata)

    def _read_tensor(self, key, name, object_id, member) -> np.ndarray:
        try:
            handle = self._runtime.open_matrix(object_id)
        except Exception as exc:
            raise SnapshotCorrupt(
                f"snapshot {key!r} tensor {name!r} references missing object {object_id}"
            ) from exc
        try:
            array = handle.read(snapshot=member)
        except Exception as exc:
            raise SnapshotCorrupt(
                f"snapshot {key!r} tensor {name!r} backing data is unavailable"
            ) from exc
        if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
            raise SnapshotCorrupt(f"snapshot {key!r} tensor {name!r} contains non-finite values")
        if self._spec is not None and name in self._spec:
            dtype, shape = self._spec[name]
            if array.dtype != dtype or tuple(array.shape) != shape:
                raise SnapshotCorrupt(
                    f"snapshot {key!r} tensor {name!r} read back as {array.dtype}"
                    f"{tuple(array.shape)}, expected {dtype}{shape}"
                )
        return np.ascontiguousarray(array)

    def contains(self, key) -> bool:
        key = _check_key(key)
        with self._lock:
            self._ensure_open()
            return key in self._index

    def keys(self) -> list[str]:
        with self._lock:
            self._ensure_open()
            return sorted(self._index)

    def describe(self, key) -> dict:
        key = _check_key(key)
        with self._lock:
            self._ensure_open()
            entry = self._index.get(key)
            if entry is None:
                raise SnapshotNotFound(f"snapshot {key!r} is not in this store")
            return {
                "key": key,
                "group_id": entry["group_id"],
                "tensors": sorted(entry["tensors"]),
                "metadata": dict(entry["metadata"]),
            }

    def delete(self, key) -> None:
        """Drop the index entry first, then reclaim the group and its matrices."""
        key = _check_key(key)
        with self._lock:
            self._ensure_open()
            entry = self._index.get(key)
            if entry is None:
                raise SnapshotNotFound(f"snapshot {key!r} is not in this store")
            entries = {name: value for name, value in self._index.items() if name != key}
            self._write_index(entries)
            self._index = entries
            try:
                self._release(entry.get("group_id"), entry["tensors"], strict=True)
            except Exception as exc:
                raise StoreError(
                    f"snapshot {key!r} left the index but its GMMR data could not be "
                    "reclaimed"
                ) from exc

    # -- internals --------------------------------------------------------- #

    def _release(self, group_id, objects, *, strict: bool) -> None:
        """Delete a group and its member matrices in one commit.

        All deletions share one journal append and one GC pass, so an overwrite
        pays a constant reclamation cost regardless of tensor count. Rollbacks
        (``strict=False``) swallow a missing group/object because a
        partially-failed create may have left nothing to release.
        """
        object_ids = list((objects or {}).values())
        if group_id is None and not object_ids:
            return
        try:
            self._runtime.delete_group_and_objects(group_id, object_ids)
        except Exception:
            if strict:
                raise
