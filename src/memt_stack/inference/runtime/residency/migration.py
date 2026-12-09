"""Residency cache loads and writeback; logical states are never evicted."""

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.metrics import RuntimeMetrics
from memt_stack.inference.runtime.state.transfer import StateTransferEngine
from memt_stack.inference.runtime.state.transfer_ticket import TransferStatus
from memt_stack.inference.runtime.state.transitions import drop_gpu_copy
from memt_stack.inference.runtime.state.types import OperationKind
from memt_stack.inference.runtime.state.versions import require_idle
from memt_stack.inference.runtime.tracing import RuntimeTracer


class ResidencyMigration:
    def __init__(
        self, registry, host_pool, *, pinned, engine=None, metrics=None, tracer=None
    ):
        self.registry, self.gpu, self.host = registry, registry.pool, host_pool
        if self.gpu.geometry != self.host.geometry:
            raise ValueError("Host and GPU residency geometry must match")
        self.pinned = pinned
        self.metrics = metrics or RuntimeMetrics()
        self.tracer = tracer or RuntimeTracer()
        self.engine = engine or StateTransferEngine(
            next(iter(self.gpu.storage.values())).device,
            staging=host_pool.staging,
            metrics=self.metrics,
        )
        self._owns_engine = engine is None
        self.pending = {}
        self._evictions = set()

    @property
    def evicting_count(self):
        return len(self._evictions)

    def load(self, record, target):
        with self.tracer.span("memt.migrate.load", status="submitted"):
            self._submit(record, OperationKind.H2D, target)

    def writeback(self, record):
        target = record.host_slot
        allocated = target is None
        if allocated:
            target = self.host.take_slot()
        try:
            with self.tracer.span("memt.migrate.writeback", status="submitted"):
                self._submit(record, OperationKind.D2H, target)
            self._evictions.add(record.handle)
        except BaseException:
            if allocated and record.handle not in self.pending:
                self.host.return_slot(target)
            raise

    def _submit(self, record, kind, target):
        try:
            if kind == OperationKind.H2D:
                ticket = self.engine.submit_h2d(record, self.host, self.gpu, target)
            else:
                ticket = self.engine.submit_d2h(record, self.gpu, self.host, target)
        except BaseException:
            ticket = self.engine.pending_for(record)
            if ticket is not None:
                self.pending[record.handle] = ticket
            raise
        self.pending[record.handle] = ticket

    def evict(self, record):
        require_idle(record)
        if self.pinned(record.handle) or record.host_version != record.content_version:
            raise SessionError(
                "GPU eviction requires idle pins and latest host backing"
            )
        self.host.validate_slot(record.host_slot)
        lease = record.gpu_slot
        if lease is None:
            return
        self.gpu.validate_access(lease)
        # Zeroing can fail after partial progress. Invalidate the GPU payload,
        # retain its lease on failure, and preserve the latest host copy.
        record.gpu_version = None
        self.gpu.return_slot(lease)
        drop_gpu_copy(record)

    def poll(self, *, protected=()):
        for handle, ticket in tuple(self.pending.items()):
            try:
                ready = self.engine.poll(ticket)
            except BaseException:
                if ticket.status == TransferStatus.FAILED:
                    self.pending.pop(handle, None)
                    self._evictions.discard(handle)
                raise
            if not ready:
                continue
            self.pending.pop(handle)
            evict = handle in self._evictions
            self._evictions.discard(handle)
            if evict and handle not in protected:
                self.evict(ticket.record)

    def wait_one(self, *, protected=()):
        if not self.pending:
            return False
        handle, ticket = next(iter(self.pending.items()))
        try:
            self.engine.wait(ticket)
        except BaseException:
            if ticket.status == TransferStatus.FAILED:
                self.pending.pop(handle, None)
                self._evictions.discard(handle)
            raise
        self.poll(protected=protected)
        return True

    def close(self):
        try:
            while self.wait_one():
                pass
        finally:
            if self._owns_engine:
                self.engine.close()
