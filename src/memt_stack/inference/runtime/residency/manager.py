"""Whole-forward state admission, event-bound pins and safe LRU GPU caching."""

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.metrics import RuntimeMetrics
from memt_stack.inference.runtime.residency.migration import ResidencyMigration
from memt_stack.inference.runtime.residency.pins import ResidencyPins
from memt_stack.inference.runtime.residency.policy import lru_candidates
from memt_stack.inference.runtime.residency.types import (
    ResidencyNotReady,
    ResidencyRequest,
    ResidentState,
)
from memt_stack.inference.runtime.state.registry import state_locked
from memt_stack.inference.runtime.state.transitions import assign_destination_slot
from memt_stack.inference.runtime.state.types import StateHandle
from memt_stack.inference.runtime.state.versions import require_gpu
from memt_stack.inference.runtime.tracing import RuntimeTracer


class MemoryResidencyManager:
    def __init__(
        self,
        registry,
        *,
        host_pool=None,
        transfer_engine=None,
        metrics=None,
        tracer=None,
    ):
        self.registry, self.pool = registry, registry.pool
        if getattr(self.pool, "external_storage", False):
            raise ValueError("External state must use backend admission, not GPU residency migration")
        self.metrics = metrics or RuntimeMetrics()
        self.tracer = tracer or RuntimeTracer()
        self._state_lock = registry._state_lock
        self.pins = ResidencyPins(self.pool)
        self.migration = (
            None
            if host_pool is None
            else ResidencyMigration(
                registry,
                host_pool,
                pinned=self.pins.pinned,
                engine=transfer_engine,
                metrics=self.metrics,
                tracer=self.tracer,
            )
        )
        self._access = {}
        self._sequence = 0

    @property
    def dynamic(self):
        return self.migration is not None

    @staticmethod
    def _requests(requests):
        unique = {}
        for request in requests:
            if (
                type(request) is not ResidencyRequest
                or type(request.handle) is not StateHandle
                or type(request.write) is not bool
            ):
                raise ValueError("Expected typed residency requests")
            previous = unique.get(request.handle)
            if previous is not None and previous.write != request.write:
                raise ValueError(
                    "A state cannot be both read and written in one admission"
                )
            unique[request.handle] = request
        return tuple(unique.values())

    @state_locked
    def poll(self, *, protected=()):
        self.pins.poll()
        self.registry.reclaimer.poll()
        if self.migration is not None:
            self.migration.poll(protected=protected)
        if len(self._access) > len(self.registry.records):
            self._access = {
                handle: sequence
                for handle, sequence in self._access.items()
                if handle in self.registry.records
            }

    @state_locked
    def try_acquire(self, requests, *, graph=False):
        requests = self._requests(requests)
        if len(requests) > self.pool.capacity:
            raise CapacityError("Forward state working set exceeds GPU slot capacity")
        if graph and any(request.write for request in requests):
            raise ValueError("Graph residency leases are read-only")
        protected = {request.handle for request in requests}
        self.poll(protected=protected)
        if not self.pins.compatible(requests):
            self.metrics.increment("memt_admission_retry_total", reason="pin_conflict")
            return None
        for request in requests:
            if request.handle in self.registry.reclaimer.retired:
                raise SessionError("Cannot admit retired memory state")
            record = self.registry.inspect(request.handle)
            if record.destination:
                # Candidates own a write destination, never readable content.
                if not request.write:
                    raise SessionError("A destination candidate cannot be read")
                continue
            self.registry.storage.materialize(request.handle)
        while True:
            records = [self.registry.inspect(request.handle) for request in requests]
            for record in records:
                if record.poisoned:
                    raise SessionError("Cannot admit poisoned memory state")
                if record.pending is not None:
                    return None
                if record.host_slot is not None and self.migration is not None:
                    self.migration.host.validate_slot(record.host_slot)
            missing = [
                record
                for record in records
                if record.gpu_slot is None
                or record.gpu_version != record.content_version
            ]
            if not missing:
                break
            destinations = [record for record in missing if record.destination]
            sourced = [record for record in missing if not record.destination]
            if sourced and self.migration is None:
                raise ResidencyNotReady("Host residency is not configured")
            if any(record.host_version != record.content_version for record in sourced):
                raise SessionError("Admission requires a confirmed latest source")
            needed = sum(record.gpu_slot is None for record in missing)
            if self.migration is not None:
                for victim in lru_candidates(
                    self.registry.records.values(),
                    protected=protected,
                    pinned=self.pins.pinned,
                    last_access=self._access,
                ):
                    if self.pool.free_slots + self.migration.evicting_count >= needed:
                        break
                    if victim.host_version == victim.content_version:
                        self.migration.evict(victim)
                        self.metrics.increment("memt_eviction_total")
                    else:
                        self.migration.writeback(victim)
                        self.metrics.increment("memt_writeback_total")
            if self.pool.free_slots < needed:
                return None
            reserved = {}
            assigned = []
            try:
                for record in missing:
                    reserved[record.handle] = record.gpu_slot or self.pool.take_slot()
                for record in sourced:
                    self.migration.load(record, reserved[record.handle])
                for record in destinations:
                    if record.gpu_slot is None:
                        assign_destination_slot(record, reserved[record.handle])
                        assigned.append(record)
            except BaseException:
                for record in assigned:
                    lease = record.gpu_slot
                    record.gpu_slot, record.gpu_version = None, None
                    self.pool.return_slot(lease)
                assigned_handles = {record.handle for record in assigned}
                for record in missing:
                    target = reserved.get(record.handle)
                    if (
                        target is not None
                        and record.gpu_slot is None
                        and record.handle not in assigned_handles
                        and (
                            self.migration is None
                            or record.handle not in self.migration.pending
                        )
                    ):
                        self.pool.return_slot(target)
                raise
            if sourced:
                # Only migrations make admission wait; adopted destinations are
                # immediately usable, so re-check the whole working set instead.
                return None
        states = []
        for request, record in zip(requests, records, strict=True):
            require_gpu(record)
            self.pool.validate_read(record.gpu_slot)
            states.append(
                ResidentState(
                    request.handle,
                    record.gpu_slot,
                    record.content_version,
                    request.write,
                )
            )
        lease = self.pins.acquire(states, graph=graph)
        self._sequence += 1
        for state in states:
            self._access[state.handle] = self._sequence
        return lease

    @state_locked
    def acquire(self, requests, *, graph=False):
        """Wait only on owned transfers/completion events; never run partial layers."""
        requests = self._requests(requests)
        with self.tracer.span(
            "memt.admission",
            requests=len(requests),
            writes=sum(request.write for request in requests),
            status="reserving",
        ):
            return self._acquire(requests, graph=graph)

    def _acquire(self, requests, *, graph):
        protected = {request.handle for request in requests}
        while True:
            lease = self.try_acquire(requests, graph=graph)
            if lease is not None:
                self.metrics.increment(
                    "memt_admission_total",
                    writes=sum(request.write for request in requests),
                )
                return lease
            if self.migration is not None and self.migration.wait_one(
                protected=protected
            ):
                continue
            if self.pins.wait_one():
                continue
            self.metrics.increment("memt_admission_failed_total")
            raise ResidencyNotReady("All GPU states are in active use; retry admission")

    @state_locked
    def release(self, lease, event):
        self.pins.release(lease, event)
        self.registry.reclaimer.poll()

    @state_locked
    def cancel(self, lease):
        self.pins.cancel(lease)

    @state_locked
    def drain(self):
        """Fence known work without shutting down the reusable transfer engine."""
        self.pins.drain()
        if self.migration is not None:
            while self.migration.wait_one(protected=self.registry.records):
                pass

    @state_locked
    def close(self):
        self.drain()
        if self.migration is not None:
            self.migration.close()
