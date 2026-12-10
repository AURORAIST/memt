# DevicePool 的分配记录、租约记录、统计视图与缓冲区句柄。

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from threading import RLock
from typing import TYPE_CHECKING, Optional

import numpy as np

from ...errors import DeviceBufferReleased
from ..device_lease import DeviceLease

if TYPE_CHECKING:
    from .pool import DevicePool


@dataclass(frozen=True)
class _Allocation:
    allocation_id: str
    offset: int
    length: int
    generation: int
    owner: str


@dataclass
class _LeaseRecord:
    lease_id: str
    allocation_id: str
    generation: int
    owner: str
    events: list
    close_requested: bool = False
    keepalive: list = field(default_factory=list)


@dataclass(frozen=True)
class DevicePoolStats:
    capacity_bytes: int
    allocated_bytes: int
    free_bytes: int
    peak_allocated_bytes: int
    active_allocations: int
    total_allocations: int
    total_frees: int
    free_block_count: int
    largest_free_block: int
    fragmentation_bytes: int
    active_leases: int
    tracked_events: int
    deferred_release_allocations: int
    deferred_release_bytes: int
    alignment: int
    backend: str
    device: str
    closed: bool


@dataclass(frozen=True)
class DevicePoolReapReport:
    completed_leases: int
    released_allocations: int
    released_bytes: int
    pending_leases: int
    pending_events: int


class DeviceBuffer:
    """A generation-checked suballocation inside one DevicePool."""

    def __init__(
        self,
        pool: "DevicePool",
        allocation: _Allocation,
    ):
        self._pool = pool
        self.pool_id = pool.pool_id
        self.allocation_id = allocation.allocation_id
        self.offset = allocation.offset
        self.byte_length = allocation.length
        self.generation = allocation.generation
        self.owner = allocation.owner
        self.closed = False
        self._moved = False
        self._close_lock = RLock()

    def _ensure_live(self) -> _Allocation:
        if self.closed:
            raise DeviceBufferReleased(
                f"DeviceBuffer {self.allocation_id} has been released"
            )
        return self._pool._validate_buffer(self)

    def write(self, payload, relative_offset: int = 0) -> None:
        raw = self._pool._coerce_bytes(payload)
        self._pool._write_buffer(self, raw, relative_offset)

    def read(
        self, length: Optional[int] = None, relative_offset: int = 0
    ) -> bytes:
        return self._pool._read_buffer(self, length, relative_offset)

    def view(self, dtype: str, shape, relative_offset: int = 0):
        """Return a typed view for synchronous use only.

        For asynchronous CUDA work, obtain a DeviceLease and call
        ``lease.view()`` so the allocation remains protected until its recorded
        stream events complete.
        """
        if isinstance(dtype, str) and dtype.lower() == "bfloat16":
            dtype_name, itemsize, dtype_alignment = "bfloat16", 2, 2
        else:
            np_dtype = np.dtype(dtype)
            if np_dtype.kind not in "biufc":
                raise TypeError("DeviceBuffer views require a primitive numeric dtype")
            dtype_name = np_dtype.name
            itemsize = np_dtype.itemsize
            dtype_alignment = np_dtype.alignment

        normalized_shape = tuple(shape)
        if not normalized_shape or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim < 0
            for dim in normalized_shape
        ):
            raise ValueError("shape must contain non-negative integer dimensions")
        byte_length = int(prod(normalized_shape)) * itemsize
        return self._pool._view_buffer(
            self, dtype_name, normalized_shape, relative_offset, byte_length,
            dtype_alignment,
        )

    def lease(self, *, owner: Optional[str] = None) -> DeviceLease:
        """Acquire a lease protecting this allocation during device work."""
        return self._pool.acquire_lease(self, owner=owner or self.owner)

    def close(self) -> None:
        with self._close_lock:
            if not self.closed:
                self._pool.release(self)
                self.closed = True

    def __enter__(self):
        self._ensure_live()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __repr__(self):
        return (
            f"DeviceBuffer(allocation_id={self.allocation_id!r}, "
            f"offset={self.offset}, bytes={self.byte_length}, "
            f"generation={self.generation}, closed={self.closed})"
        )
