# 固定容量 Device 内存池：对齐 best-fit 分配、租约与事件延迟回收。

from __future__ import annotations

import os
from math import prod
from threading import RLock
from typing import Dict, Optional
from uuid import uuid4

import numpy as np

from ...errors import (
    DeviceBufferLeased,
    DeviceBufferReleased,
    DeviceEventError,
    DeviceLeaseClosed,
    DeviceOutOfMemory,
    DevicePoolBusy,
    DevicePoolClosed,
)
from ..device_events import CompletedDeviceEvent, validate_device_event
from ..device_lease import DeviceLease
from .backends import TorchCudaBackend
from .buffers import (
    DeviceBuffer,
    DevicePoolReapReport,
    DevicePoolStats,
    _Allocation,
    _LeaseRecord,
)


class DevicePool:
    """Fixed-capacity contiguous Device memory pool with aligned best-fit allocation.

    The default backend is real CUDA via PyTorch. Tests and CPU-only environments
    should explicitly pass BytearrayDeviceBackend.
    """

    def __init__(
        self,
        capacity_bytes: int,
        *,
        backend=None,
        device: str = "cuda:0",
        alignment: int = 256,
    ):
        self._validate_positive_int(capacity_bytes, "capacity_bytes")
        self._validate_alignment(alignment)
        self.pool_id = f"device-pool-{uuid4().hex}"
        self.capacity_bytes = capacity_bytes
        self.alignment = alignment
        self._backend = backend if backend is not None else TorchCudaBackend(device)
        self.device = str(getattr(self._backend, "device", device))
        self._lock = RLock()
        self._closed = False
        self._storage = self._backend.allocate_pool(capacity_bytes, alignment)
        base_offset_fn = getattr(self._backend, "aligned_base_offset", None)
        self._base_offset = (
            int(base_offset_fn(self._storage, alignment))
            if base_offset_fn is not None else 0
        )
        if self._base_offset < 0 or self._base_offset + capacity_bytes > len(self._storage):
            self._backend.free_pool(self._storage)
            raise RuntimeError("DevicePool backend returned an invalid aligned base offset")
        self._free_ranges = [(0, capacity_bytes)]
        self._allocations: Dict[str, _Allocation] = {}
        self._allocation_leases: Dict[str, set] = {}
        self._leases: Dict[str, _LeaseRecord] = {}
        self._release_requested = set()
        self._generation = 0
        self._allocated_bytes = 0
        self._peak_allocated_bytes = 0
        self._total_allocations = 0
        self._total_frees = 0
        # 观测性账本：只记录，不参与分配/回收正确性；异常只计数不抛出。
        self._resource_ledger = None
        self._resource_ledger_errors = 0
        self._ledger_output = os.environ.get("MEMT_RESOURCE_LEDGER") or None
        if self._ledger_output:
            from ...observability import ResourceCostLedger

            self._resource_ledger = ResourceCostLedger()

    @property
    def resource_ledger(self):
        return self._resource_ledger

    @property
    def resource_ledger_errors(self) -> int:
        return self._resource_ledger_errors

    def _record_resource_event(self, event_type, **fields):
        ledger = self._resource_ledger
        if ledger is None:
            return
        try:
            ledger.record(event_type, **fields)
        except Exception:
            # 观测性不得改变分配器正确性或释放安全性。
            self._resource_ledger_errors += 1

    def set_resource_ledger(self, ledger) -> None:
        """附加一个账本，并把当前存活分配作为基线写入。"""
        if ledger is None or not callable(getattr(ledger, "record", None)):
            raise TypeError("ledger must provide record(event_type, **fields)")
        with self._lock:
            if self._resource_ledger is ledger:
                return
            if self._resource_ledger is not None:
                raise ValueError("a different resource ledger is already attached")
            self._resource_ledger = ledger
            for allocation in tuple(self._allocations.values()):
                self._record_allocation_event("allocate", allocation, baseline=True)

    def _record_allocation_event(self, event_type, allocation, *, baseline=False) -> None:
        owner = str(allocation.owner)
        metadata = {
            "pool_id": self.pool_id,
            "owner": allocation.owner,
            "offset": allocation.offset,
            "generation": allocation.generation,
        }
        if event_type == "allocate":
            metadata["backend"] = str(
                getattr(self._backend, "name", type(self._backend).__name__)
            )
            metadata["device"] = self.device
            if baseline:
                metadata["baseline"] = True
        self._record_resource_event(
            event_type,
            resource_id=allocation.allocation_id,
            resource_tier="hbm",
            page_id=owner[5:] if owner.startswith("page:") else None,
            bytes=allocation.length,
            metadata=metadata,
        )

    @staticmethod
    def _validate_positive_int(value, name):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    @staticmethod
    def _validate_alignment(alignment):
        if (
            not isinstance(alignment, int)
            or isinstance(alignment, bool)
            or alignment <= 0
            or alignment & (alignment - 1)
        ):
            raise ValueError("alignment must be a positive power of two")

    @staticmethod
    def _check_subrange(capacity: int, offset: int, length: int):
        if (
            not isinstance(offset, int) or isinstance(offset, bool)
            or not isinstance(length, int) or isinstance(length, bool)
            or offset < 0 or length < 0 or offset + length > capacity
        ):
            raise ValueError("buffer range is invalid or exceeds the allocation")

    @staticmethod
    def _coerce_bytes(payload) -> bytes:
        if isinstance(payload, bytes):
            return payload
        if isinstance(payload, (bytearray, memoryview)):
            return bytes(payload)
        if isinstance(payload, np.ndarray):
            return np.ascontiguousarray(payload).tobytes(order="C")
        raise TypeError("payload must be bytes-like or a NumPy ndarray")

    def _ensure_open(self):
        if self._closed:
            raise DevicePoolClosed("DevicePool is closed")

    def allocate(self, size_bytes: int, *, owner: str = "anonymous", alignment=None) -> DeviceBuffer:
        self._validate_positive_int(size_bytes, "size_bytes")
        if alignment is not None:
            self._validate_alignment(alignment)
        alignment = max(self.alignment, alignment or self.alignment)
        self.reap()

        with self._lock:
            self._ensure_open()
            best_index = -1
            best_start = 0
            best_key = None
            for index, (free_start, free_length) in enumerate(self._free_ranges):
                aligned_start = (
                    (free_start + alignment - 1)
                    // alignment
                    * alignment
                )
                prefix = aligned_start - free_start
                if prefix + size_bytes > free_length:
                    continue
                # Best fit: smallest satisfying free range, then lowest address
                # so the choice stays deterministic.
                key = (free_length, free_start)
                if best_key is None or key < best_key:
                    best_key = key
                    best_index = index
                    best_start = aligned_start

            if best_index >= 0:
                free_start, free_length = self._free_ranges[best_index]
                prefix = best_start - free_start
                suffix_start = best_start + size_bytes
                suffix = free_start + free_length - suffix_start
                replacement = []
                if prefix:
                    replacement.append((free_start, prefix))
                if suffix:
                    replacement.append((suffix_start, suffix))
                self._free_ranges[best_index:best_index + 1] = replacement

                self._generation += 1
                allocation = _Allocation(
                    allocation_id=f"device-allocation-{uuid4().hex}",
                    offset=best_start,
                    length=size_bytes,
                    generation=self._generation,
                    owner=str(owner),
                )
                self._allocations[allocation.allocation_id] = allocation
                self._allocation_leases[allocation.allocation_id] = set()
                self._allocated_bytes += size_bytes
                self._peak_allocated_bytes = max(
                    self._peak_allocated_bytes, self._allocated_bytes
                )
                self._total_allocations += 1
                self._record_allocation_event("allocate", allocation)
                return DeviceBuffer(self, allocation)

            free_bytes = self.capacity_bytes - self._allocated_bytes
            largest = max((length for _, length in self._free_ranges), default=0)
            raise DeviceOutOfMemory(size_bytes, free_bytes, largest)

    def _write_buffer(
        self, buffer: DeviceBuffer, payload: bytes, relative_offset: int
    ) -> None:
        with self._lock:
            allocation = self._validate_unleased_buffer(buffer)
            self._check_subrange(allocation.length, relative_offset, len(payload))
            self._backend.write(
                self._storage,
                self._base_offset + allocation.offset + relative_offset,
                payload,
            )

    def _read_buffer(
        self, buffer: DeviceBuffer, length: Optional[int], relative_offset: int
    ) -> bytes:
        with self._lock:
            allocation = self._validate_unleased_buffer(buffer)
            if length is None:
                length = allocation.length - relative_offset
            self._check_subrange(allocation.length, relative_offset, length)
            return self._backend.read(
                self._storage,
                self._base_offset + allocation.offset + relative_offset,
                length,
            )

    def _view_buffer(
        self,
        buffer: DeviceBuffer,
        dtype: str,
        shape,
        relative_offset: int,
        byte_length: int,
        dtype_alignment: int,
    ):
        with self._lock:
            allocation = self._validate_unleased_buffer(buffer)
            self._check_subrange(allocation.length, relative_offset, byte_length)
            absolute_offset = allocation.offset + relative_offset
            if absolute_offset % dtype_alignment:
                raise ValueError(
                    f"buffer offset {absolute_offset} is not aligned for {dtype}"
                )
            return self._backend.view(
                self._storage, self._base_offset + absolute_offset, dtype, shape
            )

    def _validate_buffer(self, buffer: DeviceBuffer) -> _Allocation:
        with self._lock:
            self._ensure_open()
            if buffer.pool_id != self.pool_id:
                raise DeviceBufferReleased("DeviceBuffer belongs to another DevicePool")
            if buffer.closed or buffer.allocation_id in self._release_requested:
                raise DeviceBufferReleased(
                    f"DeviceBuffer {buffer.allocation_id} has a release request"
                )
            allocation = self._allocations.get(buffer.allocation_id)
            if allocation is None:
                raise DeviceBufferReleased(
                    f"allocation {buffer.allocation_id} is no longer active"
                )
            if (
                allocation.generation != buffer.generation
                or allocation.offset != buffer.offset
                or allocation.length != buffer.byte_length
            ):
                raise DeviceBufferReleased(
                    f"stale DeviceBuffer generation {buffer.generation}"
                )
            return allocation

    def _move_unleased_buffer(self, buffer: DeviceBuffer) -> DeviceBuffer:
        """Internal ownership handoff, preserving physical allocation identity.

        The producer must have stopped using all borrowed views. An existing
        Python/Torch view cannot be revoked by this operation.
        """
        with buffer._close_lock, self._lock:
            allocation = self._validate_unleased_buffer(buffer)
            moved = DeviceBuffer(self, allocation)
            buffer._moved = True
            buffer.closed = True
            return moved

    def _validate_unleased_buffer(self, buffer: DeviceBuffer) -> _Allocation:
        allocation = self._validate_buffer(buffer)
        with self._lock:
            if self._allocation_leases.get(allocation.allocation_id):
                raise DeviceBufferLeased(
                    f"allocation {allocation.allocation_id} has active DeviceLease(s); "
                    "use the lease for access or wait until it closes"
                )
        return allocation

    def begin_transfer_batch(self, *, stream=None):
        """Start a batch that coalesces adjacent lease copies into one submit."""
        from ...execution.transfer import TransferBatch

        with self._lock:
            self._ensure_open()
        return TransferBatch(self, stream=stream)

    def acquire_lease(self, buffer: DeviceBuffer, *, owner: Optional[str] = None) -> DeviceLease:
        with self._lock:
            allocation = self._validate_buffer(buffer)
            lease = DeviceLease(self, buffer, owner or buffer.owner)
            record = _LeaseRecord(
                lease_id=lease.lease_id,
                allocation_id=allocation.allocation_id,
                generation=allocation.generation,
                owner=str(owner or buffer.owner),
                events=[],
            )
            self._leases[lease.lease_id] = record
            self._allocation_leases[allocation.allocation_id].add(lease.lease_id)
            return lease

    def _validate_lease(self, lease_id: str) -> _LeaseRecord:
        with self._lock:
            self._ensure_open()
            record = self._leases.get(lease_id)
            if record is None or record.close_requested:
                raise DeviceLeaseClosed(f"DeviceLease {lease_id} is no longer active")
            allocation = self._allocations.get(record.allocation_id)
            if allocation is None or allocation.generation != record.generation:
                raise DeviceBufferReleased(
                    f"DeviceLease {lease_id} refers to a stale allocation"
                )
            return record

    def _copy_from_host_async(self, lease_id: str, host_buffer, length: int, relative_offset: int, stream=None):
        with self._lock:
            record = self._leases.get(lease_id)
            if record is None or record.close_requested:
                raise DeviceLeaseClosed(f"DeviceLease {lease_id} is no longer active")
            allocation = self._allocations.get(record.allocation_id)
            if allocation is None or allocation.generation != record.generation:
                raise DeviceBufferReleased("DeviceLease refers to a stale allocation")
            self._check_subrange(allocation.length, relative_offset, length)
            copier = getattr(self._backend, "copy_from_host_async", None)
            if not callable(copier):
                raise RuntimeError("DevicePool backend does not support asynchronous H2D copies")
            record.keepalive.append(host_buffer)
            event = copier(
                self._storage,
                self._base_offset + allocation.offset + relative_offset,
                host_buffer,
                length,
                stream,
            )
            validate_device_event(event)
            event_device = getattr(event, "device", None)
            if event_device is not None and str(event_device) != self.device:
                raise ValueError("H2D completion Event belongs to another device")
            record.events.append(event)
            self._record_resource_event(
                "h2d",
                source_tier="host",
                destination_tier="hbm",
                resource_id=allocation.allocation_id,
                resource_tier="hbm",
                bytes=length,
                metadata={
                    "path": "device_pool_copy",
                    "lease_id": lease_id,
                    "offset": allocation.offset + relative_offset,
                    "timing_scope": "host_enqueue",
                },
            )
            return event

    def _copy_to_host_async(self, lease_id: str, host_buffer, length: int, relative_offset: int, stream=None):
        with self._lock:
            record = self._leases.get(lease_id)
            if record is None or record.close_requested:
                raise DeviceLeaseClosed(f"DeviceLease {lease_id} is no longer active")
            allocation = self._allocations.get(record.allocation_id)
            if allocation is None or allocation.generation != record.generation:
                raise DeviceBufferReleased("DeviceLease refers to a stale allocation")
            self._check_subrange(allocation.length, relative_offset, length)
            copier = getattr(self._backend, "copy_to_host_async", None)
            if not callable(copier):
                raise RuntimeError("DevicePool backend does not support asynchronous D2H copies")
            record.keepalive.append(host_buffer)
            event = copier(
                self._storage,
                self._base_offset + allocation.offset + relative_offset,
                host_buffer,
                length,
                stream,
            )
            validate_device_event(event)
            event_device = getattr(event, "device", None)
            if event_device is not None and str(event_device) != self.device:
                raise ValueError("D2H completion Event belongs to another device")
            record.events.append(event)
            self._record_resource_event(
                "d2h",
                source_tier="hbm",
                destination_tier="host",
                resource_id=allocation.allocation_id,
                resource_tier="hbm",
                bytes=length,
                metadata={
                    "path": "device_pool_copy",
                    "lease_id": lease_id,
                    "offset": allocation.offset + relative_offset,
                    "timing_scope": "host_enqueue",
                },
            )
            return event

    def _view_lease(self, lease_id: str, dtype: str, shape, relative_offset: int):
        if isinstance(dtype, str) and dtype.lower() == "bfloat16":
            dtype_name, itemsize, dtype_alignment = "bfloat16", 2, 2
        else:
            np_dtype = np.dtype(dtype)
            if np_dtype.kind not in "biufc":
                raise TypeError("DeviceLease views require a primitive numeric dtype")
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
        with self._lock:
            record = self._leases.get(lease_id)
            if record is None or record.close_requested:
                raise DeviceBufferReleased(f"DeviceLease {lease_id} is no longer active")
            self._ensure_open()
            allocation = self._allocations.get(record.allocation_id)
            if allocation is None or allocation.generation != record.generation:
                raise DeviceBufferReleased("DeviceLease refers to a stale allocation")
            self._check_subrange(allocation.length, relative_offset, byte_length)
            absolute_offset = allocation.offset + relative_offset
            if absolute_offset % dtype_alignment:
                raise ValueError(
                    f"buffer offset {absolute_offset} is not aligned for {dtype}"
                )
            return self._backend.view(
                self._storage, self._base_offset + absolute_offset,
                dtype_name, normalized_shape,
            )

    def _record_stream_event(self, lease_id: str, stream=None):
        with self._lock:
            record = self._leases.get(lease_id)
            if record is None or record.close_requested:
                raise DeviceBufferReleased(f"DeviceLease {lease_id} is no longer active")
            recorder = getattr(self._backend, "record_event", None)
            event = recorder(stream) if callable(recorder) else CompletedDeviceEvent()
            validate_device_event(event)
            event_device = getattr(event, "device", None)
            if event_device is not None and str(event_device) != self.device:
                raise ValueError(
                    f"event device {event_device} does not match pool device {self.device}"
                )
            record.events.append(event)
            return event

    def _retain_lease_object(self, lease_id: str, obj) -> None:
        """Keep a Host object alive until all Events on this DeviceLease complete."""
        with self._lock:
            record = self._leases.get(lease_id)
            if record is None or record.close_requested:
                raise DeviceLeaseClosed(f"DeviceLease {lease_id} is no longer active")
            record.keepalive.append(obj)

    def _track_lease_event(self, lease_id: str, event) -> None:
        validate_device_event(event)
        event_device = getattr(event, "device", None)
        if event_device is not None and str(event_device) != self.device:
            raise ValueError(
                f"event device {event_device} does not match pool device {self.device}"
            )
        with self._lock:
            record = self._leases.get(lease_id)
            if record is None or record.close_requested:
                raise DeviceBufferReleased(f"DeviceLease {lease_id} is no longer active")
            record.events.append(event)

    def _lease_event_count(self, lease_id: str) -> int:
        with self._lock:
            record = self._leases.get(lease_id)
            return 0 if record is None else len(record.events)

    def _wait_lease_events_on_stream(self, lease_id: str, stream) -> None:
        with self._lock:
            record = self._leases.get(lease_id)
            if record is None or record.close_requested:
                raise DeviceBufferReleased(f"DeviceLease {lease_id} is no longer active")
            events = tuple(record.events)
        for event in events:
            waiter = getattr(event, "wait_on", None)
            if callable(waiter):
                waiter(stream)
            else:
                # Conservative fallback for third-party event implementations.
                event.synchronize()

    def _synchronize_lease_events(self, lease_id: str) -> None:
        with self._lock:
            record = self._leases.get(lease_id)
            if record is None or record.close_requested:
                raise DeviceBufferReleased(f"DeviceLease {lease_id} is no longer active")
            events = tuple(record.events)
        for event in events:
            event.synchronize()

    def _synchronize_device_after_event_error(self) -> None:
        synchronizer = getattr(self._backend, "synchronize_device", None)
        if callable(synchronizer):
            synchronizer()
            return
        # If a backend can record asynchronous events, it must also provide a
        # device-wide fallback. Synchronizing only previously-recorded events
        # cannot cover the event whose recording just failed.
        if callable(getattr(self._backend, "record_event", None)):
            raise DeviceEventError(
                "backend implements record_event() but not synchronize_device(); "
                "cannot safely recover from event-record failure"
            )
        # A backend without event recording is treated as synchronous.
        return

    def _request_lease_close(self, lease_id: str) -> None:
        with self._lock:
            record = self._leases.get(lease_id)
            if record is None:
                return
            record.close_requested = True

    def _finalize_allocation_locked(self, allocation_id: str) -> int:
        allocation = self._allocations.get(allocation_id)
        if allocation is None:
            return 0
        if self._allocation_leases.get(allocation_id):
            return 0
        if allocation_id not in self._release_requested:
            return 0
        del self._allocations[allocation_id]
        self._allocation_leases.pop(allocation_id, None)
        self._release_requested.discard(allocation_id)
        self._allocated_bytes -= allocation.length
        self._total_frees += 1
        self._insert_and_coalesce_free_range(allocation.offset, allocation.length)
        self._record_allocation_event("release", allocation)
        return allocation.length

    def reap(self, *, wait: bool = False) -> DevicePoolReapReport:
        """Complete deferred releases whose recorded device events have finished.

        No background thread is created. Callers may poll ``reap()`` or rely on
        opportunistic reaping before allocation, stats, and pool close.
        """
        with self._lock:
            candidates = [
                (lease_id, tuple(record.events))
                for lease_id, record in self._leases.items()
                if record.close_requested
            ]

        completed_ids = []
        pending_events = 0
        for lease_id, events in candidates:
            try:
                if wait:
                    for event in events:
                        event.synchronize()
                    completed = True
                else:
                    states = [bool(event.query()) for event in events]
                    completed = all(states)
                    pending_events += sum(not state for state in states)
            except Exception as exc:
                raise DeviceEventError(
                    f"failed to query/synchronize completion events for lease {lease_id}"
                ) from exc
            if completed:
                completed_ids.append(lease_id)

        released_allocations = 0
        released_bytes = 0
        removed_leases = 0
        with self._lock:
            for lease_id in completed_ids:
                record = self._leases.get(lease_id)
                if record is None or not record.close_requested:
                    continue
                del self._leases[lease_id]
                removed_leases += 1
                lease_ids = self._allocation_leases.get(record.allocation_id)
                if lease_ids is not None:
                    lease_ids.discard(lease_id)
                released_bytes_for_allocation = self._finalize_allocation_locked(
                    record.allocation_id
                )
                if released_bytes_for_allocation:
                    released_allocations += 1
                    released_bytes += released_bytes_for_allocation
            # Open leases also protect allocations whose owners have requested
            # release; report every outstanding lease, not only closed handles.
            pending_lease_count = len(self._leases)
            return DevicePoolReapReport(
                completed_leases=removed_leases,
                released_allocations=released_allocations,
                released_bytes=released_bytes,
                pending_leases=pending_lease_count,
                pending_events=pending_events,
            )

    def has_lease(self, lease_id: str) -> bool:
        """Return whether a lease still protects an allocation.

        A close-requested lease remains present until its completion events are
        reaped, so higher-level managers can retain their logical PageLease.
        This is observational and does not allow further submissions.
        """
        with self._lock:
            return lease_id in self._leases

    def has_allocation(self, allocation_id: str, generation: int | None = None) -> bool:
        """Check whether an allocation generation is still physically reserved."""
        with self._lock:
            allocation = self._allocations.get(allocation_id)
            return bool(
                allocation is not None
                and (generation is None or allocation.generation == generation)
            )

    def lease(self, buffer: DeviceBuffer, *, owner: Optional[str] = None) -> DeviceLease:
        """Acquire a DeviceLease for a buffer owned by this pool."""
        return self.acquire_lease(buffer, owner=owner)

    def release(self, buffer: DeviceBuffer) -> None:
        with self._lock:
            self._ensure_open()
            if buffer._moved:
                raise DeviceBufferReleased("DeviceBuffer ownership has been transferred")
            if buffer.pool_id != self.pool_id:
                raise DeviceBufferReleased("DeviceBuffer belongs to another DevicePool")
            allocation = self._allocations.get(buffer.allocation_id)
            if allocation is None:
                # Idempotent close for a buffer whose deferred release already ran.
                buffer.closed = True
                return
            if (
                allocation.generation != buffer.generation
                or allocation.offset != buffer.offset
                or allocation.length != buffer.byte_length
            ):
                raise DeviceBufferReleased(
                    f"stale DeviceBuffer generation {buffer.generation}"
                )
            if buffer.allocation_id not in self._release_requested:
                self._release_requested.add(buffer.allocation_id)
            buffer.closed = True
            if not self._allocation_leases.get(buffer.allocation_id):
                self._finalize_allocation_locked(buffer.allocation_id)
        self.reap()

    def _insert_and_coalesce_free_range(self, offset: int, length: int):
        ranges = sorted(self._free_ranges + [(offset, length)])
        merged = []
        for start, size in ranges:
            if merged and merged[-1][0] + merged[-1][1] == start:
                previous_start, previous_size = merged[-1]
                merged[-1] = (previous_start, previous_size + size)
            else:
                merged.append((start, size))
        self._free_ranges = merged

    def stats(self) -> DevicePoolStats:
        # Observational only: do not poll events or mutate allocator state here.
        with self._lock:
            free_bytes = self.capacity_bytes - self._allocated_bytes
            largest = max((length for _, length in self._free_ranges), default=0)
            deferred_ids = self._release_requested
            return DevicePoolStats(
                capacity_bytes=self.capacity_bytes,
                allocated_bytes=self._allocated_bytes,
                free_bytes=free_bytes,
                peak_allocated_bytes=self._peak_allocated_bytes,
                active_allocations=len(self._allocations),
                total_allocations=self._total_allocations,
                total_frees=self._total_frees,
                free_block_count=len(self._free_ranges),
                largest_free_block=largest,
                fragmentation_bytes=free_bytes - largest,
                active_leases=len(self._leases),
                tracked_events=sum(len(record.events) for record in self._leases.values()),
                deferred_release_allocations=len(deferred_ids),
                deferred_release_bytes=sum(
                    self._allocations[allocation_id].length
                    for allocation_id in deferred_ids
                    if allocation_id in self._allocations
                ),
                alignment=self.alignment,
                backend=str(getattr(self._backend, "name", type(self._backend).__name__)),
                device=self.device,
                closed=self._closed,
            )

    def close(self, *, wait: bool = False) -> None:
        if wait:
            self.reap(wait=True)
        else:
            self.reap()
        with self._lock:
            if self._closed:
                return
            if self._allocations:
                active_leases = len(self._leases)
                pending_events = sum(len(record.events) for record in self._leases.values())
                raise DevicePoolBusy(
                    f"cannot close DevicePool with {len(self._allocations)} active allocation(s), "
                    f"{active_leases} lease(s), and {pending_events} tracked event(s); "
                    "close buffers/leases and call reap(), or use close(wait=True) "
                    "for already-closing leases"
                )
            self._backend.free_pool(self._storage)
            self._storage = None
            self._closed = True
            self._write_resource_ledger()

    def _write_resource_ledger(self) -> None:
        path = self._ledger_output
        ledger = self._resource_ledger
        if not path or ledger is None:
            return
        try:
            # 同一进程可能有多个池；追加写入同一 JSONL，避免互相覆盖。
            ledger.write_jsonl(path, append=True)
        except Exception:
            self._resource_ledger_errors += 1

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
