"""Pageable CPU tensors for complete local memory-state bundles.

Inactive states live in ordinary DRAM, or in an SSD-backed file mapping when the
deployment declares ``backing_path``; only a bounded pinned staging window is
allocated for device transfers. Payload mutations and release require exclusive
ownership by the caller.
"""

import math
import weakref
from collections.abc import Mapping
from pathlib import Path

import torch

try:
    import fcntl
except ImportError:  # Windows: no POSIX file locking; tests run single-process
    fcntl = None

from memt_stack.inference.protocol import CapacityError
from memt_stack.inference.runtime.state.geometry import StateGeometry
from memt_stack.inference.runtime.state.host_budget import HostPoolConfig, preflight_host_pool
from memt_stack.inference.runtime.state.slots import SlotAllocator
from memt_stack.inference.runtime.state.types import PhysicalHostSlotLease


class HostStatePool:
    def __init__(
        self,
        layer_shapes: Mapping[int, tuple[int, ...]],
        *,
        config: HostPoolConfig,
    ):
        geometry = StateGeometry(layer_shapes)
        budget = preflight_host_pool(geometry, config)
        storage = {}
        self._backing_lock = None
        try:
            storage = self._allocate(geometry, config)
            for layer, tensor in storage.items():
                if tensor.is_pinned():
                    raise RuntimeError(
                        "Host state backing must stay pageable, not pinned"
                    )
        except BaseException as error:
            storage.clear()
            error.add_note(
                f"Host pool initialization failed: capacity={config.capacity}, "
                f"requested_bytes={budget.requested_bytes}"
            )
            raise
        self.geometry = geometry
        self.config = config
        self.budget = budget
        self.capacity = config.capacity
        self.storage = storage
        self.staging = self._allocate_staging(config.staging_bytes)
        self._slots = SlotAllocator(self.capacity, lease_type=PhysicalHostSlotLease)

    def _allocate(self, geometry, config):
        """One contiguous mapping per layer; the file doubles as the spill tier."""
        if config.backing_path is None:
            return {
                layer: torch.zeros(
                    (config.capacity, *shape), dtype=torch.float32, device="cpu"
                )
                for layer, shape in geometry.layer_shapes.items()
            }
        directory = Path(config.backing_path)
        directory.mkdir(parents=True, exist_ok=True)
        lock = (directory / ".memt-pool.lock").open("a+b")
        try:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                # Windows fallback: rely on the caller owning the directory
                # (single-process tests). A cross-process lock is not available
                # without msvcrt byte-range locking; production runs on Linux.
                pass
        except BlockingIOError as error:
            lock.close()
            raise CapacityError(
                f"Host backing directory is already in use: {directory}"
            ) from error
        self._backing_lock = lock
        self._backing_finalizer = weakref.finalize(self, lock.close)
        storage = {}
        for layer, shape in geometry.layer_shapes.items():
            path = directory / f"layer-{layer}.state"
            numel = config.capacity * math.prod(shape)
            # Truncating first drops any previous run's contents, so a fresh
            # sparse file reads back as zeroed state instead of stale payload.
            with path.open("wb") as handle:
                handle.truncate(numel * 4)
            storage[layer] = torch.from_file(
                str(path), shared=True, size=numel, dtype=torch.float32
            ).view(config.capacity, *shape)
        return storage

    @staticmethod
    def _allocate_staging(staging_bytes):
        """Pin one bounded transfer window; without CUDA no window is needed."""
        if staging_bytes < 4:
            return None
        try:
            staging = torch.empty(
                staging_bytes // 4, dtype=torch.float32, pin_memory=True
            )
        except RuntimeError:
            return None
        if not staging.is_pinned():
            return None
        return staging

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.storage.values())

    @property
    def staging_nbytes(self) -> int:
        return 0 if self.staging is None else self.staging.numel() * 4

    @property
    def free_slots(self) -> int:
        return self._slots.free_slots

    def read_layer(self, slot, layer):
        return self.storage[layer][slot]

    def write_layer(self, slot, layer, value):
        if value is None:
            self.storage[layer][slot].zero_()
        else:
            self.storage[layer][slot].copy_(value)

    def take_slot(self) -> PhysicalHostSlotLease:
        return self._slots.take_slot()

    def validate_slot(self, lease: PhysicalHostSlotLease) -> None:
        self._slots.validate_slot(lease)

    def zero_slot(self, lease: PhysicalHostSlotLease) -> None:
        self.validate_access(lease)
        for tensor in self.storage.values():
            tensor[lease.slot_id].zero_()

    def return_slot(self, lease: PhysicalHostSlotLease) -> None:
        self.zero_slot(lease)
        self._slots.return_slot(lease)

    def validate_access(self, lease: PhysicalHostSlotLease, *, owner=None) -> None:
        self._slots.validate_access(lease, owner=owner)

    def acquire_transfer(self, lease: PhysicalHostSlotLease, owner: object) -> None:
        self._slots.acquire_transfer(lease, owner)

    def release_transfer(self, lease: PhysicalHostSlotLease, owner: object) -> None:
        self._slots.release_transfer(lease, owner)
