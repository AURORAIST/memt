"""Opt-in GMMR live state backend, R1c (synchronous reference path).

One slot owns one GMMR MemoryObject. A flat, row-major address space
preserves the logical head geometry while making a slot's publication atomic.
The caller serializes control operations; this is not a GPU executor.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import torch

from memt_stack.inference.runtime.matrix.coverage import covers
from memt_stack.inference.runtime.matrix.plans import ExecutionMode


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
        return GMMRMemoryStep(self, access, request_id=request_id)


class _Reader:
    reference_only = True

    def __init__(self, step, object_id, snapshot):
        self.step, self.object_id, self.snapshot = step, object_id, snapshot

    def read(self, region, *, device=None):
        self.step._ensure_active()
        if device is not None and torch.device(device).type != "cpu":
            raise ValueError("R1c reference bindings are CPU-only")
        if not covers(self.step.access.reads, region):
            raise ValueError("Adapter read exceeds declared access")
        return self.step.pool._read(self.object_id, self.snapshot, region)


class _Writer:
    reference_only = True

    def __init__(self, step, target, tx, plan):
        self.step, self.target, self.transaction, self.plan = step, target, tx, plan
        self.written = []

    def write(self, region, value):
        self.step._ensure_active()
        if not covers(self.plan.writes, region) or not covers(self.step.access.writes, region):
            raise ValueError("Adapter write exceeds declared access")
        try:
            if self.transaction._completion is not None:
                raise ValueError("reference writes cannot bypass protected native execution")
            self.step.pool._write(self.transaction, region, value)
        except BaseException:
            self.step._failed = True
            raise
        self.written.append(region)

    def reserve_native_update(self):
        """Opt into one fixed-head completion envelope for this whole writer.

        Cross-slot partial updates and mixed reference writes are excluded:
        their pre-copy/overwrite semantics are incompatible with once-written
        output pages. Call before any native layer launches.
        """
        from .matrix_memory_head_plan import HeadPagePolicy

        self.step._ensure_active()
        if self.step._writer is not self or self.written:
            raise ValueError("native reservation requires a pristine active writer")
        backend = self.step.pool
        HeadPagePolicy(backend, lambda mid, shape: 0)
        if (backend.runtime.retain_backed_outputs
                and backend.runtime.device_residency._residency_authority is None):
            raise ValueError("protected native reservation does not support unaccounted COT")
        ids = tuple(mid for mid, d in backend.contract.descriptors.items()
                    if covers(self.plan.writes, d.region))
        if not ids or any(not covers(self.step.access.reads,
                                     backend.contract.descriptors[mid].region) for mid in ids):
            raise ValueError("native reservation requires full readable heads")
        regions = tuple(backend.contract.descriptors[mid].region for mid in ids)
        if any(not covers(regions, region) for region in self.plan.writes):
            raise ValueError("native reservation requires full-head writes")
        if self.step._source != self.target and len(ids) != len(backend._heads):
            raise ValueError("protected native cross-slot update requires full overwrite")
        coordinates = tuple((backend._heads[mid].start // backend.descriptor.page_shape[0],)
                            for mid in ids)
        self.transaction.reserve_update_pages(coordinates)
        return self

    def write_native_head(self, matrix_id, prepared, *, stream=None, read_callback=None,
                          launch_fn=None):
        """Experimental native state scan; does not run the rest of the layer."""
        from memt_stack.inference.runtime.matrix.matrix_memory_native_step import (
            stage_prepared_head,
        )

        return stage_prepared_head(self, matrix_id, prepared, stream=stream,
                                   read_callback=read_callback, launch_fn=launch_fn)


    def write_native_heads(
        self, matrix_ids, prepare_head, read_head, *, stream=None,
        live_schedule=False, ready_window=8, scratch=None, launch_fn=None,
        authority=None,
    ):
        """Stage one Layer's Heads; the caller still owns the slot commit."""
        from memt_stack.inference.runtime.matrix.matrix_memory_native_step import (
            stage_prepared_heads,
        )

        try:
            report = stage_prepared_heads(
                self, matrix_ids, prepare_head, read_head, stream=stream,
                live_schedule=live_schedule, ready_window=ready_window,
                scratch=scratch, launch_fn=launch_fn, authority=authority,
            )
        except BaseException:
            if authority is not None:
                authority.abort()
            raise
        self.step.last_page_report = report
        return report


@dataclass(frozen=True)
class _BatchBindings:
    step: object
    readers: tuple
    writers: tuple | None = None
    reference_only: bool = True

    def fail(self):
        # A failed layer invalidates the whole unpublished candidate, even
        # if earlier layers already supplied complete write coverage.
        self.step._failed = True


class GMMRMemoryStep:
    """One reference forward; at most one candidate writer.

    A cross-slot full overwrite skips old-state copying; a partial update
    copies the pinned source page-by-page to preserve untouched regions.
    """

    def __init__(self, pool, access, *, request_id=None):
        if access.mode != ExecutionMode.FULL_WORKING_SET or access.stages:
            raise ValueError("R1c does not support staged/TILED execution")
        access.validate(pool.contract.descriptors, pool.contract.descriptors)
        self.pool, self.access, self.request_id = pool, access, request_id
        self._readers = {}
        self._native_query_leases = []
        self._compute_scopes = []
        self.native_dispatch = None
        self.last_page_report = None
        self._writer = None
        self._source = None
        self._closed = False
        self._committed = False
        self._failed = False

    def _ensure_active(self):
        if self._closed or self._committed or self._failed:
            raise RuntimeError("GMMR memory step is no longer active")

    def _check_consumer(self, consumer):
        if consumer is not None and consumer != self.pool.contract.compatibility:
            raise ValueError("External slot compatibility descriptor mismatch")

    def add_reader(self, object_id, *, consumer=None, tenant_id=None):
        self._ensure_active()
        self._check_consumer(consumer)
        if self.pool._slot(object_id).tenant_id != tenant_id:
            raise ValueError("reader backing tenant mismatch")
        if object_id not in self._readers:
            snap = self.pool._snapshot(object_id)
            self._readers[object_id] = _Reader(self, object_id, snap)
            counts = self.pool._reader_counts
            counts[object_id] = counts.get(object_id, 0) + 1

    def add_writer(self, source, target, plan, *, consumer=None, owner=None, tenant_id=None):
        self._ensure_active()
        self._check_consumer(consumer)
        if (self.pool._slot(source).tenant_id != tenant_id
                or self.pool._slot(target).tenant_id != tenant_id):
            raise ValueError("writer backing tenant mismatch")
        if self._writer is not None:
            if (source, target, plan) == (self._source, self._writer.target, self._writer.plan):
                return
            raise ValueError("R1c supports only one candidate writer per step")
        if plan.descriptors or not plan.writes:
            raise ValueError("R1c supports fixed geometry writes only")
        for region in plan.writes:
            d = self.pool.contract.descriptors[region.matrix_id]
            if not d.region.contains(region) or not covers(self.access.writes, region):
                raise ValueError("Update plan exceeds declared access")
        self.add_reader(source, consumer=consumer, tenant_id=tenant_id)
        snap = self._readers[source].snapshot
        slot = self.pool._check_mutable(target)
        with self.pool._snapshot(target, confirmed=False) as target_snap:
            tx = slot.handle.begin_transaction()
            self._writer = _Writer(self, target, tx, plan)
            self._source = source
            self.pool._writers[target] = self
            try:
                if tx.base_snapshot.manifest_id != target_snap.manifest_id:
                    raise RuntimeError("Candidate baseline changed")
                if source == target and tx.base_snapshot.manifest_id != snap.manifest_id:
                    raise RuntimeError("Same-slot update must use the pinned source")
                full = all(covers(plan.writes, d.region) for d in self.pool.contract.matrices)
                if source != target and not full:
                    self.pool._copy(source, snap, tx)
            except BaseException:
                self._failed = True
                raise

    @staticmethod
    def _padding(value):
        return value is None or (type(value) is int and value < 0)

    def bindings(self, reads, writes=None):
        self._ensure_active()
        readers = tuple(None if self._padding(mid) else self._readers[mid] for mid in reads)
        if writes is None:
            return _BatchBindings(self, readers)
        writes = tuple(writes)
        if len(writes) != len(readers):
            raise ValueError("Read/write batch lengths differ")
        out = []
        for reader, mid in zip(readers, writes, strict=True):
            if self._padding(mid):
                out.append(None)
            elif self._writer is None or mid != self._writer.target:
                raise ValueError("Unknown candidate writer")
            elif reader is None or reader.object_id != self._source:
                raise ValueError("Candidate writer must use its pinned source")
            else:
                out.append(self._writer)
        return _BatchBindings(self, readers, tuple(out))

    def run_tiled(self, adapter, read_id, write_id, request):
        raise NotImplementedError("R1c has no native tiled execution")

    def commit(self, completion=None, *, fenced=False):
        self._ensure_active()
        try:
            if completion is not None and not fenced:
                completion.synchronize()
            if self._writer is not None:
                writer = self._writer
                if not all(covers(writer.written, region) for region in writer.plan.writes):
                    raise RuntimeError("Incomplete candidate write coverage")
                result = self.pool._publish(writer.target, writer.transaction)
            else:
                result = None
            self._committed = True
            return result
        except BaseException:
            self._failed = True
            raise

    def close(self, completion=None):
        if self._closed:
            return
        if completion is not None:
            completion.synchronize()
        errors = []
        if self.native_dispatch is not None:
            self.native_dispatch.close()
        for lease in tuple(self._native_query_leases):
            try:
                lease.close(wait=True)
                self.pool.runtime.device_residency.reap(wait=True)
            except BaseException as error:
                errors.append(error)
            else:
                self._native_query_leases.remove(lease)
        if self._native_query_leases:
            self._failed = True
            raise BaseExceptionGroup("Native query cleanup remains owned", errors)
        for scope in tuple(self._compute_scopes):
            try:
                scope.close()
            except BaseException as error:
                errors.append(error)
            else:
                self._compute_scopes.remove(scope)
        if self._compute_scopes:
            self._failed = True
            raise BaseExceptionGroup("Managed compute cleanup remains owned", errors)
        if self._writer is not None:
            try:
                self._writer.transaction.__exit__(None, None, None)
            except BaseException as error:
                errors.append(error)
            else:
                del self.pool._writers[self._writer.target]
                self._writer = None
        for object_id, reader in tuple(self._readers.items()):
            try:
                reader.snapshot.close()
            except BaseException as error:
                errors.append(error)
            else:
                counts = self.pool._reader_counts
                counts[object_id] -= 1
                if counts[object_id] == 0:
                    del counts[object_id]
                del self._readers[object_id]
        self._closed = not errors
        if errors:
            self._failed = True
            raise BaseExceptionGroup("GMMR step cleanup failed; remaining owners retained", errors)

    def __enter__(self):
        self._ensure_active()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.close()
        except BaseException as cleanup:
            if exc is None:
                raise
            exc.add_note(f"GMMR step cleanup failed: {cleanup}")
        return False
