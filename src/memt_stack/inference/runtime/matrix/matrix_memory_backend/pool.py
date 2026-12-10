# GMMR 外部槽池：每个槽持有一个 GMMR MemoryObject，扁平行主序保留 head 几何。

"""Opt-in GMMR live state backend, R1c (synchronous reference path).

One slot owns one GMMR MemoryObject. A flat, row-major address space
preserves the logical head geometry while making a slot's publication atomic.
The caller serializes control operations; this is not a GPU executor.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import torch


@dataclass(frozen=True)
class _Head:
    start: int
    rows: int
    columns: int


@dataclass
class _Slot:
    handle: object
    generation: int
    manifest_id: str
    version: int | None = None
    tenant_id: str | None = None


class GMMRMemoryStatePool:
    """Own slot roots using a caller-owned GMMR Runtime.

    The runtime must not be mutated behind this backend. Control calls are
    synchronous; reference tensors are CPU tensors outside GMMR's DevicePool.
    """

    reference_only = True

    def __init__(self, runtime, contract, groups, *, page_bytes=1 << 20):
        # Import only on opt-in; the native MemT backend needs no GMMR.
        from memt_stack.matrix_memory import LayoutDescriptor, MatrixDescriptor, Region, Runtime
        from memt_stack.matrix_memory.errors import ObjectNotFound

        if not isinstance(runtime, Runtime):
            raise TypeError("Expected a GMMR Runtime")
        if type(page_bytes) is not int or page_bytes < 4 or page_bytes % 4:
            raise ValueError("page_bytes must be a positive multiple of four")
        self.runtime = runtime
        self.pages = runtime  # External backend capability, not a native PageManager.
        self.contract = contract
        self.groups = {layer: tuple(ids) for layer, ids in groups.items()}
        ordered = [mid for ids in self.groups.values() for mid in ids]
        descriptors = contract.descriptors
        if (
            not ordered
            or any(not ids for ids in self.groups.values())
            or len(ordered) != len(set(ordered))
            or set(ordered) != set(descriptors)
        ):
            raise ValueError("Groups must partition the declared matrices")
        self._heads = {}
        offset = 0
        for ids in self.groups.values():
            shapes = {descriptors[mid].shape for mid in ids}
            if len(shapes) != 1:
                raise ValueError("Heads in one layer must have identical geometry")
            for mid in ids:
                d = descriptors[mid]
                rows, columns = d.shape
                if d.dtype != "float32" or min(rows, columns) <= 0:
                    raise ValueError("R1c requires nonempty FP32 matrices")
                self._heads[mid] = _Head(offset, rows, columns)
                offset += rows * columns
        self.descriptor = MatrixDescriptor(
            "float32", (offset,), (min(offset, page_bytes // 4),),
            LayoutDescriptor("memt-flat-v1", (0,)),
        )
        self._Region = Region
        self._ObjectNotFound = ObjectNotFound
        self._slots = {}
        self._reader_counts = {}
        self._writers = {}
        self.cleanup_errors = []

    @property
    def object_ids(self):
        return tuple(self._slots)

    def _slot(self, object_id):
        return self._slots[object_id]

    def _check_mutable(self, object_id):
        if object_id in self._writers:
            raise RuntimeError("External slot already has an active writer")
        return self._slot(object_id)

    def _snapshot(self, object_id, *, confirmed=True):
        slot = self._slot(object_id)
        snap = slot.handle.snapshot()
        if (
            snap.generation != slot.generation
            or snap.manifest_id != slot.manifest_id
            or (confirmed and slot.version is None)
        ):
            snap.close()
            raise RuntimeError("Unconfirmed or externally modified GMMR slot")
        return snap

    def create(self, object_id, *, tenant_id=None):
        if object_id in self._slots:
            raise ValueError("External slot already exists")
        handle = self.runtime.create_matrix(self.descriptor, tenant_id=tenant_id)
        try:
            with handle.snapshot() as snap:
                self._slots[object_id] = _Slot(
                    handle, snap.generation, snap.manifest_id, tenant_id=tenant_id
                )
        except BaseException as error:
            try:
                self.runtime.delete_matrix(handle)
            except BaseException as cleanup:
                error.add_note(f"GMMR create cleanup failed: {cleanup}")
            raise

    def drop(self, object_id):
        slot = self._check_mutable(object_id)
        if self._reader_counts.get(object_id, 0):
            raise RuntimeError("Cannot drop an external slot with active readers")
        # Delete by ID: a GC failure after root deletion must not prevent a
        # retry. Do not release MemT's slot until cleanup succeeds.
        try:
            self.runtime.delete_matrix(slot.handle.object_id)
        except self._ObjectNotFound:
            self.runtime.collect_garbage()
        slot.handle.close()
        del self._slots[object_id]

    def collect(self):
        return self.runtime.collect_garbage()

    def set_version(self, object_id, version):
        if version is not None and (type(version) is not int or version < 0):
            raise ValueError("Expected a nonnegative version or None")
        writer = self._writers.get(object_id)
        if writer is not None and not writer._committed:
            raise RuntimeError("Cannot acknowledge an uncommitted GMMR writer")
        with self._snapshot(object_id, confirmed=False):
            self._slot(object_id).version = version

    def validate_version(self, object_id, version):
        with self._snapshot(object_id):
            if self._slot(object_id).version != version:
                raise RuntimeError("External content version mismatch")

    def bundle(self, object_id):
        self._slot(object_id)
        return MappingProxyType({
            layer: tuple(self.contract.descriptors[mid].region for mid in ids)
            for layer, ids in self.groups.items()
        })

    def _parts(self, region):
        d = self.contract.descriptors[region.matrix_id]
        if not d.region.contains(region):
            raise ValueError("Region exceeds matrix geometry")
        head = self._heads[region.matrix_id]
        # A full-width row span is contiguous. Partial columns are separate
        # flat intervals: never accidentally include intervening columns.
        if region.column_start == 0 and region.column_stop == head.columns:
            yield (
                self._Region(
                    (head.start + region.row_start * head.columns,),
                    (head.start + region.row_stop * head.columns,),
                ),
                slice(0, region.shape[0]),
            )
        else:
            for index, row in enumerate(range(region.row_start, region.row_stop)):
                start = head.start + row * head.columns + region.column_start
                yield self._Region((start,), (start + region.shape[1],)), slice(index, index + 1)

    def _read(self, object_id, snap, region):
        result = np.empty(region.shape, dtype=np.float32)
        handle = self._slot(object_id).handle
        for flat, rows in self._parts(region):
            # Use page iteration so GMMR does not assemble a whole head in its
            # own Host window. The reference output itself is caller scratch.
            for sub, payload in handle.iter_pages(flat, snapshot=snap):
                start = sub.starts[0] - flat.starts[0]
                end = start + sub.size
                result[rows].reshape(-1)[start:end] = payload.reshape(-1)
        return torch.from_numpy(result)

    def _write(self, tx, region, value):
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or tuple(value.shape) != region.shape
            or value.device.type != "cpu"
        ):
            raise ValueError("R1c writes require a CPU FP32 tensor matching the region")
        array = value.detach().numpy()
        for flat, rows in self._parts(region):
            tx.write(flat, np.ascontiguousarray(array[rows]).reshape(-1))

    def _zero(self, tx, regions):
        for region in regions:
            for flat, _ in self._parts(region):
                start, end = flat.starts[0], flat.stops[0]
                width = self.descriptor.page_shape[0]
                while start < end:
                    stop = min(end, (start // width + 1) * width)
                    tx.write(
                        self._Region((start,), (stop,)),
                        np.zeros(stop - start, dtype=np.float32),
                    )
                    start = stop

    def _copy(self, source, snap, tx):
        for region, payload in self._slot(source).handle.iter_pages(snapshot=snap):
            tx.write(region, payload)

    def _publish(self, object_id, tx):
        result = tx.commit()
        slot = self._slot(object_id)
        slot.generation = result.generation
        slot.manifest_id = result.manifest_id
        slot.version = None  # MemT acknowledges only after payload commit.
        self.cleanup_errors.extend(result.cleanup_errors)
        return result

    def write(self, object_id, group, value, *, owner=None):
        slot = self._check_mutable(object_id)
        ids = self.groups[group]
        regions = [self.contract.descriptors[mid].region for mid in ids]
        if value is not None and (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or value.device.type != "cpu"
            or tuple(value.shape) != (1, len(ids), *regions[0].shape)
        ):
            raise ValueError("Expected one CPU FP32 layer tensor")
        with self._snapshot(object_id, confirmed=False):
            with slot.handle.begin_transaction() as tx:
                if value is None:
                    self._zero(tx, regions)
                else:
                    for i, region in enumerate(regions):
                        self._write(tx, region, value[0, i])
                self._publish(object_id, tx)

    def zero(self, object_id, *, owner=None):
        slot = self._check_mutable(object_id)
        with self._snapshot(object_id, confirmed=False):
            with slot.handle.begin_transaction() as tx:
                self._zero(tx, (d.region for d in self.contract.matrices))
                self._publish(object_id, tx)

    def copy(self, source, destination, *, owner=None):
        if source == destination:
            raise ValueError("Source and destination must differ")
        slot = self._check_mutable(destination)
        if self._slot(source).tenant_id != slot.tenant_id:
            raise ValueError("cross-tenant backing copy is forbidden")
        with self._snapshot(source) as snap:
            with self._snapshot(destination, confirmed=False):
                with slot.handle.begin_transaction() as tx:
                    self._copy(source, snap, tx)
                    self._publish(destination, tx)

    def step(self, access, *, request_id=None):
        from memt_stack.inference.runtime.matrix.matrix_memory_backend.step import (
            GMMRMemoryStep,
        )

        return GMMRMemoryStep(self, access, request_id=request_id)
