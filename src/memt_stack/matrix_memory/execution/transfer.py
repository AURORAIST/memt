"""Coalesced H2D/D2H submission batches.

A batch is a submission unit, not a transaction: either every merged range is
enqueued or the whole batch is rejected before any copy is issued.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from time import monotonic_ns
from uuid import uuid4

from ..device.device_events import CompletedDeviceEvent
from ..errors import DevicePoolError, ResourceBudgetExceeded

DIRECTIONS = ("H2D", "D2H")


@dataclass
class TransferEntry:
    direction: str
    lease_id: str
    device_offset: int
    host_ref: object
    length: int
    host_offset: int = 0
    status: str = "PENDING"


class TransferBatch:
    """Merge adjacent same-buffer regions into one copy submission each."""

    MAX_BATCH_BYTES = 64 << 20

    def __init__(self, pool, *, stream=None):
        self.pool = pool
        self.stream = stream
        self.batch_id = f"transfer-batch-{uuid4().hex}"
        self.entries = []
        self.state = "OPEN"
        self.event = None
        self.submitted_runs = 0
        self._host_views = []
        self._lock = RLock()

    @property
    def batch_limit_bytes(self) -> int:
        return min(self.pool.capacity_bytes // 8, self.MAX_BATCH_BYTES)

    def _ensure_open(self):
        if self.state != "OPEN":
            raise DevicePoolError(
                f"{self.batch_id} is {self.state}; no further entries can be appended"
            )

    def _validate(self, lease, direction, host_view, device_offset, length, host_offset):
        if direction not in DIRECTIONS:
            raise ValueError(f"unsupported transfer direction {direction!r}")
        if lease is None or getattr(lease, "pool_id", None) != self.pool.pool_id:
            raise DevicePoolError("lease belongs to another DevicePool")
        record = self.pool._validate_lease(lease.lease_id)
        allocation = self.pool._allocations.get(record.allocation_id)
        if allocation is None:
            raise DevicePoolError("lease refers to a stale allocation")
        try:
            view = memoryview(host_view)
        except TypeError as exc:
            raise TypeError("host_view must expose the buffer protocol") from exc
        if length is None:
            length = view.nbytes - host_offset
        for value, name in (
            (device_offset, "device_offset"),
            (length, "length"),
            (host_offset, "host_offset"),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if device_offset + length > allocation.length:
            raise ValueError("device range exceeds the lease allocation")
        if host_offset + length > view.nbytes:
            raise ValueError("host range exceeds the supplied host view")
        if direction == "D2H" and view.readonly:
            raise TypeError("D2H requires a writable host buffer")
        return view, length

    def _append(self, direction, lease, host_view, device_offset, length, host_offset):
        with self._lock:
            self._ensure_open()
            view, length = self._validate(
                lease, direction, host_view, device_offset, length, host_offset
            )
            self.entries.append(
                TransferEntry(
                    direction=direction,
                    lease_id=lease.lease_id,
                    device_offset=device_offset,
                    host_ref=view.obj,
                    length=length,
                    host_offset=host_offset,
                )
            )
            self._host_views.append(view)
            return self.entries[-1]

    def copy_to_device(self, lease, host_view, *, device_offset=0, length=None, host_offset=0):
        return self._append("H2D", lease, host_view, device_offset, length, host_offset)

    def copy_to_host(self, lease, host_view, *, device_offset=0, length=None, host_offset=0):
        return self._append("D2H", lease, host_view, device_offset, length, host_offset)

    def status(self):
        return tuple(self.entries)

    def _merge_runs(self):
        """Group entries into contiguous (parent buffer, direction, lease) runs."""
        groups = {}
        for index, entry in enumerate(self.entries):
            key = (entry.direction, entry.lease_id, id(entry.host_ref))
            groups.setdefault(key, []).append(index)
        runs = []
        for key, indexes in groups.items():
            indexes.sort(key=lambda i: self.entries[i].device_offset)
            run = []
            for index in indexes:
                entry = self.entries[index]
                if run:
                    previous = self.entries[run[-1]]
                    contiguous = (
                        previous.device_offset + previous.length == entry.device_offset
                        and previous.host_offset + previous.length == entry.host_offset
                    )
                    if contiguous:
                        run.append(index)
                        continue
                if run:
                    runs.append(run)
                run = [index]
            if run:
                runs.append(run)
        return runs

    def _record_resource_transfers(self, started_ns, ended_ns, status):
        totals = {
            direction: sum(entry.length for entry in self.entries if entry.direction == direction)
            for direction in DIRECTIONS
        }
        for direction, byte_count in totals.items():
            if not byte_count:
                continue
            event_type = "h2d" if direction == "H2D" else "d2h"
            source_tier, destination_tier = (
                ("host", "hbm") if direction == "H2D" else ("hbm", "host")
            )
            self.pool._record_resource_event(
                event_type,
                source_tier=source_tier,
                destination_tier=destination_tier,
                bytes=byte_count,
                start_ns=started_ns,
                end_ns=ended_ns,
                status=status,
                metadata={
                    "path": "transfer_batch",
                    "batch_id": self.batch_id,
                    "entry_count": sum(1 for entry in self.entries if entry.direction == direction),
                    "submitted_runs": self.submitted_runs,
                    "timing_scope": "host_wall_including_synchronize",
                },
            )

    def submit(self):
        with self._lock:
            if self.state != "OPEN":
                raise DevicePoolError(f"{self.batch_id} is not open")
            started_ns = monotonic_ns()
            total = sum(entry.length for entry in self.entries)
            if total > self.batch_limit_bytes:
                for entry in self.entries:
                    entry.status = "FAILED"
                self.state = "FAILED"
                raise ResourceBudgetExceeded(
                    f"transfer batch requires {total} bytes, limit is "
                    f"{self.batch_limit_bytes}"
                )

            runs = self._merge_runs()
            events = []
            try:
                for run in runs:
                    first = self.entries[run[0]]
                    length = sum(self.entries[index].length for index in run)
                    view = memoryview(first.host_ref)[
                        first.host_offset:first.host_offset + length
                    ]
                    if first.direction == "H2D":
                        event = self.pool._copy_from_host_async(
                            first.lease_id, view, length, first.device_offset, self.stream
                        )
                    else:
                        event = self.pool._copy_to_host_async(
                            first.lease_id, view, length, first.device_offset, self.stream
                        )
                    events.append(event)
            except Exception:
                for entry in self.entries:
                    entry.status = "FAILED"
                self.state = "FAILED"
                self.submitted_runs = len(runs)
                self._record_resource_transfers(started_ns, monotonic_ns(), "failed")
                raise
            finally:
                self.submitted_runs = len(runs)

            self.state = "SUBMITTED"
            try:
                for event in events:
                    event.synchronize()
            except Exception as exc:
                for entry in self.entries:
                    entry.status = "FAILED"
                self.state = "FAILED"
                self._record_resource_transfers(started_ns, monotonic_ns(), "failed")
                raise DevicePoolError(
                    f"transfer batch {self.batch_id} failed to complete"
                ) from exc

            self._record_resource_transfers(started_ns, monotonic_ns(), "completed")
            for entry in self.entries:
                entry.status = "DONE"
            self.state = "COMPLETED"
            self.event = events[-1] if events else CompletedDeviceEvent()
            return self.event
