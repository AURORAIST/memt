from __future__ import annotations

from collections import deque
from threading import Condition, RLock
from uuid import uuid4

import numpy as np


class PinnedStagingLease:
    """A bounded Host staging slot retained until its transfer Event completes."""

    def __init__(self, pool: "PinnedHostStagingPool", slot_index: int):
        self._pool = pool
        self.slot_index = slot_index
        self.lease_id = f"staging-lease-{uuid4().hex}"
        self.closed = False

    @property
    def capacity_bytes(self) -> int:
        return self._pool.slot_bytes

    @property
    def host_buffer(self):
        if self.closed:
            raise RuntimeError("staging lease is closed")
        if self._pool._torch is not None:
            return self._pool._slots[self.slot_index]
        return memoryview(self._pool._slots[self.slot_index])

    def write_array(self, array: np.ndarray) -> int:
        if self.closed:
            raise RuntimeError("staging lease is closed")
        contiguous = np.ascontiguousarray(array)
        raw_bytes = int(contiguous.nbytes)
        if raw_bytes > self.capacity_bytes:
            raise ValueError(
                f"staging payload {raw_bytes} exceeds slot capacity {self.capacity_bytes}"
            )
        if self._pool._torch is not None:
            torch = self._pool._torch
            source = torch.from_numpy(contiguous.view(np.uint8).reshape(-1))
            self._pool._slots[self.slot_index][:raw_bytes].copy_(source)
        else:
            self._pool._slots[self.slot_index][:raw_bytes] = contiguous.tobytes(order="C")
        self._pool._mark_used(self.slot_index, raw_bytes)
        return raw_bytes

    def to_numpy(self, dtype: str, shape, nbytes: int) -> np.ndarray:
        return self._numpy_view(dtype, shape, nbytes).copy()

    def _numpy_view(self, dtype: str, shape, nbytes: int) -> np.ndarray:
        if self.closed:
            raise RuntimeError("staging lease is closed")
        if nbytes < 0 or nbytes > self.capacity_bytes:
            raise ValueError("invalid staging read length")
        if self._pool._torch is not None:
            raw = self._pool._slots[self.slot_index][:nbytes].numpy()
            return np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(tuple(shape))
        raw = memoryview(self._pool._slots[self.slot_index])[:nbytes]
        return np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(tuple(shape))

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._pool._release(self.slot_index)

    def __enter__(self):
        if self.closed:
            raise RuntimeError("staging lease is closed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class PinnedHostStagingPool:
    """Fixed-slot Host staging pool.

    CUDA mode allocates pinned CPU tensors so H2D/D2H copies can be asynchronous.
    CPU test mode uses bytearrays and validates the same bounded-slot ownership
    protocol, but does not simulate transfer/compute overlap.
    """

    def __init__(
        self,
        slot_bytes: int,
        *,
        slots: int,
        pin_memory: bool,
        device: str = "cuda:0",
    ):
        if not isinstance(slot_bytes, int) or isinstance(slot_bytes, bool) or slot_bytes <= 0:
            raise ValueError("slot_bytes must be a positive integer")
        if not isinstance(slots, int) or isinstance(slots, bool) or slots <= 0:
            raise ValueError("slots must be a positive integer")
        self.slot_bytes = slot_bytes
        self.slot_count = slots
        self.pin_memory = bool(pin_memory)
        self.device = str(device)
        self._torch = None
        if self.pin_memory:
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("pinned staging requires PyTorch") from exc
            if not torch.cuda.is_available():
                raise RuntimeError("pinned CUDA staging requires CUDA-enabled PyTorch and an available GPU")
            self._torch = torch
            self._slots = [
                torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True)
                for _ in range(slots)
            ]
        else:
            self._slots = [bytearray(slot_bytes) for _ in range(slots)]
        self._free = deque(range(slots))
        self._active: dict[int, int] = {}
        self._peak_active_bytes = 0
        self._lock = RLock()
        self._condition = Condition(self._lock)
        self._closed = False

    @property
    def capacity_bytes(self) -> int:
        return self.slot_bytes * self.slot_count

    @property
    def active_bytes(self) -> int:
        with self._lock:
            return len(self._active) * self.slot_bytes

    @property
    def peak_active_bytes(self) -> int:
        with self._lock:
            return self._peak_active_bytes

    def acquire(self, *, timeout: float | None = None) -> PinnedStagingLease:
        with self._condition:
            if self._closed:
                raise RuntimeError("PinnedHostStagingPool is closed")
            if not self._free:
                if timeout is None:
                    raise RuntimeError("PinnedHostStagingPool has no free slot")
                if not self._condition.wait_for(lambda: bool(self._free) or self._closed, timeout):
                    raise TimeoutError("timed out waiting for a pinned staging slot")
                if self._closed:
                    raise RuntimeError("PinnedHostStagingPool is closed")
            index = self._free.popleft()
            self._active[index] = 0
            self._peak_active_bytes = max(
                self._peak_active_bytes, len(self._active) * self.slot_bytes
            )
            return PinnedStagingLease(self, index)

    def _mark_used(self, index: int, nbytes: int) -> None:
        with self._lock:
            if index not in self._active:
                raise RuntimeError("staging slot is not leased")
            self._active[index] = nbytes

    def _release(self, index: int) -> None:
        with self._condition:
            if index not in self._active:
                return
            del self._active[index]
            self._free.append(index)
            self._condition.notify()

    def stats(self) -> dict:
        with self._lock:
            return {
                "slot_bytes": self.slot_bytes,
                "slot_count": self.slot_count,
                "capacity_bytes": self.capacity_bytes,
                "active_slots": len(self._active),
                "active_bytes": len(self._active) * self.slot_bytes,
                "peak_active_bytes": self._peak_active_bytes,
                "pin_memory": self.pin_memory,
            }

    def close(self) -> None:
        with self._lock:
            if self._active:
                raise RuntimeError(
                    f"cannot close staging pool with {len(self._active)} active slot(s)"
                )
            self._closed = True
            self._slots = []
            self._free.clear()
            self._condition.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
