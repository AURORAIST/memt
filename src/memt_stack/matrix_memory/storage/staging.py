from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Iterator, Tuple

import numpy as np


@dataclass(frozen=True)
class StageReceipt:
    """Immutable identity for one successful staged payload revision."""

    coordinate: Tuple[int, ...]
    revision: int
    layout_epoch: int
    shape: Tuple[int, ...]
    dtype: str
    nbytes: int
    checksum: str


def _stage_checksum(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return sha256(
        memoryview(contiguous).cast("B") if contiguous.nbytes else b""
    ).hexdigest()


class StagingStore:
    """Disk-backed transaction workspace; only one page is materialized per operation."""

    def __init__(self):
        self._temporary_directory = TemporaryDirectory(prefix="gmmr-staging-")
        self.directory = Path(self._temporary_directory.name)
        self._items: Dict[Tuple[int, ...], Tuple[Path, Tuple[int, ...], str, int]] = {}
        self._closed = False
        self.max_materialized_page_bytes = 0
        self._revision = 0
        self._receipts: Dict[Tuple[int, ...], StageReceipt] = {}

    @staticmethod
    def _key(coordinate: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(int(x) for x in coordinate)

    def contains(self, coordinate) -> bool:
        return self._key(coordinate) in self._items

    def put(self, coordinate, payload, *, layout_epoch: int = 0) -> StageReceipt:
        if self._closed:
            raise RuntimeError("StagingStore is closed")
        key = self._key(coordinate)
        array = np.ascontiguousarray(payload)
        self.max_materialized_page_bytes = max(
            self.max_materialized_page_bytes, int(array.nbytes)
        )
        name = "_".join(str(x) for x in key) + ".stage"
        path = self.directory / name
        temporary = path.with_suffix(".tmp")
        array.tofile(temporary)
        temporary.replace(path)
        self._items[key] = (path, tuple(array.shape), array.dtype.name, int(array.nbytes))
        self._revision += 1
        receipt = StageReceipt(
            coordinate=key,
            revision=self._revision,
            layout_epoch=int(layout_epoch),
            shape=tuple(array.shape),
            dtype=array.dtype.name,
            nbytes=int(array.nbytes),
            checksum=_stage_checksum(array),
        )
        self._receipts[key] = receipt
        return receipt

    def receipt(self, coordinate) -> StageReceipt:
        return self._receipts[self._key(coordinate)]

    def get(self, coordinate) -> np.ndarray:
        if self._closed:
            raise RuntimeError("StagingStore is closed")
        key = self._key(coordinate)
        try:
            path, shape, dtype_name, byte_length = self._items[key]
        except KeyError as exc:
            raise KeyError(key) from exc
        values = np.fromfile(path, dtype=np.dtype(dtype_name))
        expected = int(np.prod(shape))
        if values.size != expected or values.nbytes != byte_length:
            raise IOError(f"staged page file is incomplete: {path.name}")
        array = values.reshape(shape).copy()
        self.max_materialized_page_bytes = max(
            self.max_materialized_page_bytes, int(array.nbytes)
        )
        return array

    def keys(self):
        return tuple(self._items.keys())

    def discard(self, coordinate):
        key = self._key(coordinate)
        path, _, _, _ = self._items[key]
        path.unlink(missing_ok=True)
        del self._items[key]
        self._receipts.pop(key, None)

    def items(self) -> Iterator[Tuple[Tuple[int, ...], np.ndarray]]:
        for coordinate in tuple(self._items.keys()):
            yield coordinate, self.get(coordinate)

    def clear(self) -> None:
        if self._closed:
            return
        for path, _, _, _ in self._items.values():
            path.unlink(missing_ok=True)
        self._items.clear()
        self._receipts.clear()

    @property
    def used_bytes(self) -> int:
        return sum(item[3] for item in self._items.values())

    @property
    def disk_bytes(self) -> int:
        return self.used_bytes

    @property
    def page_count(self) -> int:
        return len(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._items.clear()
        self._receipts.clear()
        self._closed = True
        self._temporary_directory.cleanup()


class PackedStagingStore:
    """Candidates written to the same sealed extents that a commit publishes."""

    def __init__(self, disk_store, *, tenant_id=None):
        self._disk = disk_store
        self._tenant_id = tenant_id
        self._pack = None
        self._reservation = None
        self._items = {}
        self.max_materialized_page_bytes = 0
        self.payload_bytes_written = 0
        self.closed = False
        self._revision = 0
        self._receipts = {}

    def reserve_payload(self, transaction_id, upper_bytes):
        if self.closed or self._pack is not None:
            raise ValueError("payload reservation requires pristine staging")
        self._pack = self._disk.new_pack(tenant_id=self._tenant_id)
        try:
            self._reservation = self._disk.reserve_payload(self._pack, transaction_id, upper_bytes)
        except BaseException:
            self._disk.abort_pack(self._pack)
            self._pack = None
            raise

    def put(self, coordinate, payload, *, layout_epoch: int = 0) -> StageReceipt:
        if self.closed:
            raise RuntimeError("StagingStore is closed")
        key = tuple(coordinate)
        array = np.ascontiguousarray(payload)
        if self._pack is None:
            self._pack = self._disk.new_pack(tenant_id=self._tenant_id)
        extent = self._disk.append_to_pack(self._pack, array, reservation=self._reservation)
        self._items[key] = extent
        self.payload_bytes_written += extent.length
        self.max_materialized_page_bytes = max(self.max_materialized_page_bytes, extent.length)
        self._revision += 1
        receipt = StageReceipt(
            coordinate=key,
            revision=self._revision,
            layout_epoch=int(layout_epoch),
            shape=tuple(extent.shape),
            dtype=extent.dtype,
            nbytes=int(extent.length),
            checksum=extent.checksum,
        )
        self._receipts[key] = receipt
        return receipt

    def receipt(self, coordinate) -> StageReceipt:
        return self._receipts[tuple(coordinate)]

    def contains(self, coordinate):
        return tuple(coordinate) in self._items

    def get(self, coordinate):
        return self._disk.read_extent(self.extent(coordinate))

    def extent(self, coordinate):
        return self._items[tuple(coordinate)]

    def keys(self):
        return tuple(self._items)

    def discard(self, coordinate):
        key = tuple(coordinate)
        del self._items[key]
        self._receipts.pop(key, None)

    def seal(self):
        if self._pack is not None:
            self._disk.seal_pack(self._pack)

    @property
    def used_bytes(self):
        return sum(extent.length for extent in self._items.values())

    @property
    def disk_bytes(self):
        # Live item bytes hide intermediate extents left by repeated rewrites
        # of the same Page. The pack size is the real on-disk footprint.
        return 0 if self._pack is None else int(self._pack.size)

    def __bool__(self):
        return bool(self._items)

    def clear(self):
        self._items.clear()
        self._receipts.clear()

    def close(self):
        if not self.closed:
            if self._pack is not None:
                self._disk.release_pack(self._pack)
                self._pack = None
            self.clear()
            self.closed = True
