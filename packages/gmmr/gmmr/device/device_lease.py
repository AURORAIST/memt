from __future__ import annotations

from threading import RLock
from typing import Any, TYPE_CHECKING
from uuid import uuid4

from .device_events import validate_device_event
from ..errors import DeviceLeaseClosed, DevicePoolBusy

if TYPE_CHECKING:  # pragma: no cover
    from .device_pool import DeviceBuffer, DevicePool


class _StreamUse:
    """Records a completion event when a stream-use scope exits."""

    def __init__(self, lease: "DeviceLease", stream: Any):
        self._lease = lease
        self._stream = stream

    def __enter__(self):
        self._lease._begin_stream_use()
        return self._lease

    def __exit__(self, exc_type, exc, tb):
        # Record even when the body raises: already-enqueued GPU work is not
        # cancelled by a Python exception and must continue to protect memory.
        try:
            self._lease.record_stream(self._stream)
        finally:
            self._lease._end_stream_use()
        return False


class DeviceLease:
    """Protects one DeviceBuffer while CPU/GPU work may still reference it.

    A lease may track completion events from multiple CUDA streams. Calling
    ``close()`` prevents further lease use immediately, but the underlying
    allocation remains pinned until every tracked event completes.
    """

    def __init__(self, pool: "DevicePool", buffer: "DeviceBuffer", owner: str):
        self._pool = pool
        self._buffer = buffer
        self.pool_id = buffer.pool_id
        self.allocation_id = buffer.allocation_id
        self.generation = buffer.generation
        self.owner = str(owner)
        self.lease_id = f"device-lease-{uuid4().hex}"
        self._closed = False
        self._unsafe_after_event_error = False
        self._active_stream_uses = 0
        self._lock = RLock()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def byte_length(self) -> int:
        return self._buffer.byte_length

    @property
    def offset(self) -> int:
        return self._buffer.offset

    @property
    def pending_event_count(self) -> int:
        return self._pool._lease_event_count(self.lease_id)

    def _ensure_open(self) -> None:
        if self._closed:
            raise DeviceLeaseClosed(f"DeviceLease {self.lease_id} is closed")
        self._pool._validate_lease(self.lease_id)

    def _begin_stream_use(self) -> None:
        with self._lock:
            self._ensure_open()
            self._active_stream_uses += 1

    def _end_stream_use(self) -> None:
        with self._lock:
            if self._active_stream_uses <= 0:
                raise RuntimeError("DeviceLease stream-use scope underflow")
            self._active_stream_uses -= 1

    def view(self, dtype: str, shape, relative_offset: int = 0):
        with self._lock:
            self._ensure_open()
            return self._pool._view_lease(
                self.lease_id, dtype, shape, relative_offset
            )

    def record_stream(self, stream=None):
        """Record an event after all previously enqueued work on ``stream``.

        If stream is omitted, the CUDA backend records on the current stream for
        the pool's device. Synchronous test backends return a completed event.
        """
        with self._lock:
            self._ensure_open()
            try:
                return self._pool._record_stream_event(self.lease_id, stream)
            except BaseException:
                # If event creation/recording fails after work may have been queued,
                # close() performs a conservative device synchronization before it
                # permits the allocation to be released.
                self._unsafe_after_event_error = True
                raise

    def copy_from_host_async(self, host_buffer, length: int, stream=None, relative_offset: int = 0):
        """Enqueue an asynchronous H2D copy and attach its completion Event."""
        with self._lock:
            self._ensure_open()
            try:
                return self._pool._copy_from_host_async(
                    self.lease_id, host_buffer, length, relative_offset, stream
                )
            except BaseException:
                self._unsafe_after_event_error = True
                raise

    def copy_to_host_async(self, host_buffer, length: int, stream=None, relative_offset: int = 0):
        """Enqueue an asynchronous D2H copy and attach its completion Event."""
        with self._lock:
            self._ensure_open()
            try:
                return self._pool._copy_to_host_async(
                    self.lease_id, host_buffer, length, relative_offset, stream
                )
            except BaseException:
                self._unsafe_after_event_error = True
                raise

    def retain_until_complete(self, obj):
        """Keep a host-side object alive until every tracked device Event completes.

        This is used for pinned staging buffers whose memory must not be freed
        while asynchronous DMA may still access it.
        """
        with self._lock:
            self._ensure_open()
            self._pool._retain_lease_object(self.lease_id, obj)

    def track_event(self, event):
        """Attach an externally-created completion event to this lease.

        The event must already be recorded after the final operation that uses
        this allocation. Prefer ``record_stream`` or ``use_on`` when possible.
        """
        with self._lock:
            self._ensure_open()
            try:
                validate_device_event(event)
                self._pool._track_lease_event(self.lease_id, event)
                return event
            except Exception:
                # The caller may already have submitted work before trying to
                # attach an invalid/mismatched event. Force safe sync on close.
                self._unsafe_after_event_error = True
                raise

    def use_on(self, stream=None) -> _StreamUse:
        """Context manager that records a completion event on scope exit.

        Example::

            with lease.use_on(stream):
                tensor = lease.view("float32", (1024,))
                launch_kernel(tensor, stream=stream)
        """
        self._ensure_open()
        return _StreamUse(self, stream)

    def wait_on(self, stream) -> None:
        """Make ``stream`` wait for all events recorded so far on this lease."""
        with self._lock:
            self._ensure_open()
            self._pool._wait_lease_events_on_stream(self.lease_id, stream)

    def synchronize(self) -> None:
        """Synchronize all events currently attached to this lease."""
        with self._lock:
            self._ensure_open()
            self._pool._synchronize_lease_events(self.lease_id)

    def close(self, *, wait: bool = False) -> None:
        """Close the handle; optionally wait for tracked work to complete.

        With ``wait=False`` (default), release is deferred and can be completed
        by ``DevicePool.reap()``. With ``wait=True``, tracked events are
        synchronized before returning.
        """
        with self._lock:
            if self._closed:
                return
            if self._active_stream_uses:
                raise DevicePoolBusy(
                    f"cannot close DeviceLease {self.lease_id} while "
                    f"{self._active_stream_uses} stream-use scope(s) are active"
                )
            if self._unsafe_after_event_error:
                # Event recording failed, so the only safe recovery is a
                # conservative backend/device synchronization.
                self._pool._synchronize_device_after_event_error()
                self._unsafe_after_event_error = False
            self._pool._request_lease_close(self.lease_id)
            self._closed = True
        self._pool.reap(wait=wait)

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __repr__(self):
        return (
            f"DeviceLease(lease_id={self.lease_id!r}, "
            f"allocation_id={self.allocation_id!r}, owner={self.owner!r}, "
            f"closed={self.closed})"
        )
