# GMMR 步骤绑定：持有快照/候选写入器，累计写覆盖并在提交时发布。

"""GMMR reference step bindings."""

from dataclasses import dataclass

import torch

from memt_stack.inference.runtime.matrix.coverage import covers
from memt_stack.inference.runtime.matrix.plans import ExecutionMode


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
        from ..matrix_memory_head_plan import HeadPagePolicy

        self.step._ensure_active()
        if self.step._writer is not self or self.written:
            raise ValueError("native reservation requires a pristine active writer")
        backend = self.step.pool
        HeadPagePolicy(backend, lambda mid, shape: 0)
        if (
            backend.runtime.retain_backed_outputs
            and backend.runtime.device_residency._residency_authority is None
        ):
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
        authority=None, arena=None,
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
                arena=arena,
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
