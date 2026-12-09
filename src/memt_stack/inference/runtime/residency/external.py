"""External slot admission: logical ownership only, never GPU residency."""

from dataclasses import dataclass

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.residency.manager import MemoryResidencyManager
from memt_stack.inference.runtime.residency.pins import ResidencyPins
from memt_stack.inference.runtime.state.registry import state_locked
from memt_stack.inference.runtime.state.types import PhysicalSlotLease, StateHandle


@dataclass(frozen=True, slots=True)
class ExternalAdmittedState:
    handle: StateHandle
    external_slot: PhysicalSlotLease
    content_version: int
    write: bool

    @property
    def physical(self):
        # Compatibility with shared slot pin and prepared-binding plumbing.
        # This is an allocator identity, NOT a GPU address or residency proof.
        return self.external_slot


class ExternalStateAdmission:
    """Reuse generation-checked logical pins; let GMMR manage payload placement."""

    migration = None
    dynamic = False

    def __init__(self, registry):
        if not registry.external_storage:
            raise ValueError("External admission requires an external registry")
        self.registry, self.pool = registry, registry.pool
        self._state_lock = registry._state_lock
        self.pins = ResidencyPins(self.pool)

    @state_locked
    def poll(self, *, protected=()):
        self.pins.poll()
        self.registry.reclaimer.poll()

    @state_locked
    def acquire(self, requests, *, graph=False):
        if graph:
            raise ValueError("External admission does not support graph capture")
        requests = MemoryResidencyManager._requests(requests)
        self.poll()
        if not self.pins.compatible(requests):
            raise SessionError("Conflicting external slot pin")
        records = []
        for request in requests:
            record = self.registry.resolve(request.handle)
            if record.destination and not request.write:
                raise SessionError("Cannot read an unconfirmed external candidate")
            records.append(record)
        needed = sum(record.external_slot is None for record in records)
        if needed > self.pool.free_slots:
            raise CapacityError("External state slot capacity exhausted")
        states = []
        for request, record in zip(requests, records, strict=True):
            if record.destination:
                self.registry.materialize_destination(request.handle)
            else:
                self.registry.materialize(request.handle)
            self.pool.validate_read(record.external_slot)
            states.append(ExternalAdmittedState(
                request.handle, record.external_slot, record.content_version, request.write
            ))
        # Any materialized objects remain registry-owned if admission fails.
        return self.pins.acquire(states, graph=False)

    @state_locked
    def cancel(self, lease):
        self.pins.cancel(lease)

    @state_locked
    def release(self, lease, event):
        self.pins.release(lease, event)
        self.registry.reclaimer.poll()

    @state_locked
    def drain(self):
        self.pins.drain()

    @state_locked
    def close(self):
        self.drain()
