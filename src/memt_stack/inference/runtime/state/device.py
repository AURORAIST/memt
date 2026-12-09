"""Fixed FP32 device tensors; physical mutations require the control fence."""

from collections.abc import Mapping

import torch

from memt_stack.inference.runtime.state.geometry import StateGeometry
from memt_stack.inference.runtime.state.slots import SlotAllocator
from memt_stack.inference.runtime.state.types import PhysicalSlotLease


class StatePool:
    state_layout = "contiguous"

    def __init__(
        self,
        layer_shapes: Mapping[int, tuple[int, ...]],
        *,
        max_sessions_per_rank: int,
        max_inflight_commits_per_rank: int,
        device: torch.device | str,
        gpu_slots: int | None = None,
    ):
        if any(
            type(size) is not int or size < 1
            for size in (max_sessions_per_rank, max_inflight_commits_per_rank)
        ):
            raise ValueError("Session and commit capacities must be positive integers")
        self.geometry = StateGeometry(layer_shapes)
        self.max_sessions = max_sessions_per_rank
        self.max_commits = max_inflight_commits_per_rank
        self.capacity = (
            self.max_sessions + self.max_commits if gpu_slots is None else gpu_slots
        )
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("GPU slot capacity must be a positive integer")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.storage = self._allocate_storage()
        self._slots = SlotAllocator(self.capacity, lease_type=PhysicalSlotLease)

    def _allocate_storage(self):
        return {
            layer: torch.zeros(
                (self.capacity, *shape), dtype=torch.float32, device=self.device
            )
            for layer, shape in self.geometry.layer_shapes.items()
        }

    def read_layer(self, slot, layer):
        return self.storage[layer][slot]

    def write_layer(self, slot, layer, value):
        if value is None:
            self.storage[layer][slot].zero_()
        else:
            self.storage[layer][slot].copy_(value)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.storage.values())

    @property
    def free_slots(self) -> int:
        return self._slots.free_slots

    def set_content_version(self, lease, version):
        self.validate_slot(lease)

    def validate_content_version(self, lease, version):
        self.validate_slot(lease)

    def take_slot(self) -> PhysicalSlotLease:
        return self._slots.take_slot()

    def validate_slot(self, lease: PhysicalSlotLease) -> None:
        self._slots.validate_slot(lease)

    def copy_slot(
        self, source: PhysicalSlotLease, destination: PhysicalSlotLease
    ) -> None:
        self.validate_access(source)
        self.validate_access(destination)
        owner = object()
        self.acquire_transfer(source, owner)
        try:
            self.acquire_transfer(destination, owner)
        except BaseException:
            self.release_transfer(source, owner)
            raise
        try:
            for tensor in self.storage.values():
                tensor[destination.slot_id].copy_(tensor[source.slot_id])
        finally:
            self._complete_mutation((source, destination), owner)

    def zero_slot(self, lease: PhysicalSlotLease) -> None:
        self.validate_access(lease)
        owner = object()
        self.acquire_transfer(lease, owner)
        try:
            for tensor in self.storage.values():
                tensor[lease.slot_id].zero_()
        finally:
            self._complete_mutation((lease,), owner)

    def _complete_mutation(self, leases, owner):
        device = next(iter(self.storage.values())).device
        if device.type == "cuda":
            # A failed drain deliberately retains transfer ownership. The slot
            # cannot be reclaimed while its device accesses remain unconfirmed.
            torch.cuda.current_stream(device).synchronize()
        for lease in leases:
            self.release_transfer(lease, owner)

    def return_slot(self, lease: PhysicalSlotLease) -> None:
        # Zero on the fenced control stream before permitting slot reuse.
        self.zero_slot(lease)
        self._slots.return_slot(lease)

    def validate_access(self, lease: PhysicalSlotLease, *, owner=None) -> None:
        self._slots.validate_access(lease, owner=owner)

    def acquire_transfer(self, lease: PhysicalSlotLease, owner: object) -> None:
        self._slots.acquire_transfer(lease, owner)

    def release_transfer(self, lease: PhysicalSlotLease, owner: object) -> None:
        self._slots.release_transfer(lease, owner)

    def validate_read(self, lease: PhysicalSlotLease) -> None:
        self._slots.validate_read(lease)

    def pin_slot(self, lease: PhysicalSlotLease, owner: object) -> None:
        self._slots.pin_slot(lease, owner)

    def unpin_slot(self, lease: PhysicalSlotLease, owner: object) -> None:
        self._slots.unpin_slot(lease, owner)
