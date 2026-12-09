"""FP32 head pages in bounded slabs, with independent generation-checked leases."""

from dataclasses import dataclass

import torch

from memt_stack.inference.runtime.state.slots import SlotAllocator
from memt_stack.inference.runtime.state.types import PhysicalSlotLease


@dataclass(frozen=True, slots=True)
class PageLease:
    geometry: tuple[int, int]
    physical: PhysicalSlotLease
    owner: object


class PagePool:
    def __init__(self, geometry, capacity, device, *, slab_bytes=2 << 20, tensors=None):
        self.identity = object()
        self.geometry = tuple(geometry)
        self.capacity = capacity
        self.device = torch.device(device)
        self.pitch = ((geometry[0] * geometry[1] * 4 + 255) // 256) * 64
        per_slab = max(1, slab_bytes // (self.pitch * 4))
        self.slabs = []
        self.views = []
        addresses = []
        for start in range(0, capacity if tensors is None else 0, per_slab):
            count = min(per_slab, capacity - start)
            slab = torch.zeros(count * self.pitch, device=device, dtype=torch.float32)
            self.slabs.append(slab)
            for index in range(count):
                view = slab[
                    index * self.pitch : index * self.pitch + geometry[0] * geometry[1]
                ].view(*geometry)
                self.views.append(view)
                addresses.append(view.data_ptr())
        if tensors is not None:
            self.slabs = list(tensors)
            self.views = [
                page for tensor in self.slabs for page in tensor.view(-1, *geometry)
            ]
            if len(self.views) != capacity:
                raise ValueError("Contiguous backend capacity does not match its pages")
            addresses = [view.data_ptr() for view in self.views]
        self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)
        self.versions = [None] * capacity
        self.slots = SlotAllocator(capacity, lease_type=PhysicalSlotLease)

    @property
    def nbytes(self):
        return (
            sum(s.numel() * s.element_size() for s in self.slabs)
            + self.addresses.numel() * 8
        )

    def take(self):
        return PageLease(self.geometry, self.slots.take_slot(), self.identity)

    def take_many(self, count):
        geometry, identity = self.geometry, self.identity
        return [
            PageLease(geometry, physical, identity)
            for physical in self.slots.take_many(count)
        ]

    def validate(self, lease):
        if lease.owner is not self.identity or lease.geometry != self.geometry:
            raise ValueError("Page belongs to a different geometry pool")
        self.slots.validate_slot(lease.physical)

    def view(self, lease):
        self.validate(lease)
        return self.views[lease.physical.slot_id]

    def release(self, lease):
        self.validate(lease)
        self.reclaim(lease)

    def reclaim(self, lease):
        """Return a lease whose slot access the caller already validated."""
        self.slots.return_slot(lease.physical)
        self.versions[lease.physical.slot_id] = None

    def reclaim_many(self, leases):
        """Reclaim leases whose owning records already proved them live."""
        versions = self.versions
        for lease in leases:
            versions[lease.physical.slot_id] = None
        self.slots.return_many([lease.physical for lease in leases])
