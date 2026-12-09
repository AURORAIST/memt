"""Fixed-capacity slot allocation and generation validation; no tensors or IO."""

from typing import Generic, TypeVar

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.state.slot_guards import SlotGuards
from memt_stack.inference.runtime.state.types import PhysicalHostSlotLease, PhysicalSlotLease

Lease = TypeVar("Lease", PhysicalSlotLease, PhysicalHostSlotLease)


class SlotAllocator(Generic[Lease]):
    def __init__(self, capacity: int, *, lease_type: type[Lease]):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Slot capacity must be a positive integer")
        if lease_type not in (PhysicalSlotLease, PhysicalHostSlotLease):
            raise ValueError("Expected a host or device slot lease type")
        self.capacity = capacity
        self._lease_type = lease_type
        self._label = "GPU" if lease_type is PhysicalSlotLease else "Host"
        self._free = list(reversed(range(capacity)))
        self._generation = [0] * capacity
        self._allocated: dict[int, int] = {}
        self._guards = SlotGuards()

    @property
    def free_slots(self) -> int:
        return len(self._free)

    def take_slot(self) -> Lease:
        if not self._free:
            raise CapacityError(f"No free MemT {self._label} state slot")
        slot = self._free.pop()
        self._generation[slot] += 1
        self._allocated[slot] = self._generation[slot]
        return self._lease_type(slot, self._generation[slot])

    def take_many(self, count: int) -> list[Lease]:
        """Reserve a run of slots in one pass, newest-first like ``take_slot``."""
        if type(count) is not int or count < 1:
            raise ValueError("Batch sizes must be positive integers")
        if len(self._free) < count:
            raise CapacityError(f"No free MemT {self._label} state slot")
        free = self._free
        generation, allocated = self._generation, self._allocated
        lease_type = self._lease_type
        slots = free[-count:][::-1]
        del free[-count:]
        leases = []
        for slot in slots:
            value = generation[slot] + 1
            generation[slot] = value
            allocated[slot] = value
            leases.append(lease_type(slot, value))
        return leases

    def validate_slot(self, lease: Lease) -> None:
        if (
            type(lease) is not self._lease_type
            or type(lease.slot_id) is not int
            or type(lease.generation) is not int
            or self._allocated.get(lease.slot_id) != lease.generation
        ):
            raise SessionError(f"Stale or released {self._label} slot lease")

    def return_slot(self, lease: Lease) -> None:
        """Caller must clear the payload successfully before returning its slot."""
        self.validate_access(lease)
        del self._allocated[lease.slot_id]
        self._free.append(lease.slot_id)

    def return_many(self, leases) -> None:
        """Return leases whose owning record already proved them live."""
        allocated, free = self._allocated, self._free
        for lease in leases:
            del allocated[lease.slot_id]
            free.append(lease.slot_id)

    def in_use(self, lease):
        self.validate_slot(lease)
        return (
            bool(self._guards._pins.get(lease.slot_id))
            or lease.slot_id in self._guards._owners
        )

    def check_access(self, slot_id: int, *, owner=None) -> None:
        """Guard check for a slot whose owning record already proved it live."""
        self._guards.check(slot_id, owner)

    def validate_access(self, lease: Lease, *, owner=None) -> None:
        self.validate_slot(lease)
        self._guards.check(lease.slot_id, owner)

    def acquire_transfer(self, lease: Lease, owner: object) -> None:
        self.validate_slot(lease)
        self._guards.acquire(lease.slot_id, owner)

    def release_transfer(self, lease: Lease, owner: object) -> None:
        self.validate_slot(lease)
        self._guards.release(lease.slot_id, owner)

    def validate_read(self, lease: Lease, *, owner=None) -> None:
        self.validate_slot(lease)
        self._guards.check_read(lease.slot_id, owner)

    def pin_slot(self, lease: Lease, owner: object) -> None:
        self.validate_slot(lease)
        self._guards.pin(lease.slot_id, owner)

    def pin(self, slot_id: int, owner: object) -> None:
        """Pin a slot whose owning record already proved it live."""
        self._guards.pin(slot_id, owner)

    def unpin_slot(self, lease: Lease, owner: object) -> None:
        self.validate_slot(lease)
        self._guards.unpin(lease.slot_id, owner)

    def unpin(self, slot_id: int, owner: object) -> None:
        """Unpin a slot whose owning record already proved it live."""
        self._guards.unpin(slot_id, owner)
