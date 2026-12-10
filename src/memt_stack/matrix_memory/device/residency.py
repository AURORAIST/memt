from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from time import monotonic_ns
from typing import Optional
from uuid import uuid4

import numpy as np

from ..core.metadata import PageVersion
from ..errors import (
    DataCorruption,
    DeviceBufferLeased,
    DeviceBufferReleased,
    DeviceOutOfMemory,
    DevicePoolBusy,
    PageResidencyBusy,
    PageResidencyClosed,
)
from ..storage.staging import StageReceipt
from ..storage.storage import content_checksum
from .device_events import CompletedDeviceEvent
from .device_pool import DeviceBuffer, DevicePool


@dataclass(frozen=True)
class DeviceReplicaInfo:
    """Public, immutable description of one materialized device Page replica."""

    replica_id: str
    page_version_id: str
    allocation_id: str
    allocation_generation: int
    byte_offset: int
    byte_length: int
    dtype: str
    shape: tuple[int, ...]
    device: str
    content_checksum: Optional[str]
    state: str


@dataclass(frozen=True)
class DeviceResidencyStats:
    capacity_bytes: int
    resident_bytes: int
    peak_resident_bytes: int
    resident_pages: int
    active_page_leases: int
    pending_page_leases: int
    upload_count: int
    upload_bytes: int
    readback_count: int
    readback_bytes: int
    cache_hit_count: int
    cache_miss_count: int
    eviction_count: int
    retirement_count: int
    backend: str
    device: str
    closed: bool
    retained_candidate_count: int = 0
    retained_candidate_bytes: int = 0
    reclaimed_candidate_count: int = 0
    reclaimed_candidate_bytes: int = 0
    candidate_cleanup_pending_count: int = 0
    candidate_cleanup_pending_bytes: int = 0
    adopted_candidate_count: int = 0
    adopted_candidate_bytes: int = 0


@dataclass(frozen=True)
class _BackedCandidateKey:
    transaction_id: str
    coordinate: tuple[int, ...]
    revision: int


@dataclass
class _BackedCandidate:
    key: _BackedCandidateKey
    buffer: DeviceBuffer
    receipt: StageReceipt | None = None
    cleanup_pending: bool = False
    successor_preferred: bool = False


@dataclass
class _DeviceReplica:
    info: DeviceReplicaInfo
    buffer: DeviceBuffer
    active_leases: int = 0
    state: str = "VALID"
    upload_event: object | None = None
    upload_staging_lease: object | None = None


class _PageStreamUse:
    def __init__(self, lease: "PageDeviceLease", stream):
        self._lease = lease
        self._scope = lease._device_lease.use_on(stream)

    def __enter__(self):
        self._scope.__enter__()
        return self._lease

    def __exit__(self, exc_type, exc, tb):
        return self._scope.__exit__(exc_type, exc, tb)


class PageDeviceLease:
    """Joint logical PageLease + physical DeviceLease for one immutable PageVersion.

    The logical PageLease is intentionally retained after ``close()`` until all
    DeviceLease completion events have been reaped. This couples PageVersion GC
    to actual device use rather than to the time Python submitted a kernel.
    """

    def __init__(self, manager, record: _DeviceReplica, page_lease, device_lease):
        self._manager = manager
        self._record = record
        self._page_lease = page_lease
        self._device_lease = device_lease
        self.page_version_id = record.info.page_version_id
        self.replica_id = record.info.replica_id
        self.allocation_id = record.info.allocation_id
        self.allocation_generation = record.info.allocation_generation
        self.device = record.info.device
        self.owner = device_lease.owner
        self._closed = False
        self._queued = False
        self._lock = RLock()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def pending_event_count(self) -> int:
        return self._device_lease.pending_event_count

    def view(self, dtype: str | None = None, shape=None, relative_offset: int = 0):
        """Borrow the resident Page view for read-only kernel use.

        Published PageVersions are immutable. NumPy test-backend views are
        marked read-only. PyTorch does not expose read-only CUDA tensors, so GPU
        callers must honor the same immutable-input contract.
        """
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            dtype = dtype or self._record.info.dtype
            shape = self._record.info.shape if shape is None else tuple(shape)
            view = self._device_lease.view(dtype, shape, relative_offset)
            if isinstance(view, np.ndarray):
                view.setflags(write=False)
            return view

    def use_on(self, stream=None) -> _PageStreamUse:
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            return _PageStreamUse(self, stream)

    def record_stream(self, stream=None):
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            return self._device_lease.record_stream(stream)

    def track_event(self, event):
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            return self._device_lease.track_event(event)

    def wait_on(self, stream) -> None:
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            self._device_lease.wait_on(stream)

    def wait_ready_on(self, stream) -> None:
        """Make a compute stream wait for the Page's asynchronous upload, if any."""
        self.wait_on(stream)

    def synchronize(self) -> None:
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            self._device_lease.synchronize()

    def close(self, *, wait: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self._device_lease.close(wait=wait)
            except Exception:
                # DeviceLease may have closed its submission handle but retain
                # the allocation after an event-query error. In that case the
                # logical PageLease must move to the manager's deferred queue.
                if self._device_lease.closed:
                    self._closed = True
                    if not self._queued:
                        self._manager._defer_page_lease(self)
                        self._queued = True
                raise
            self._closed = True
            if not self._queued:
                self._manager._defer_page_lease(self)
                self._queued = True
        self._manager.reap(wait=wait)

    def __enter__(self):
        if self._closed:
            raise PageResidencyBusy("cannot enter a closed PageDeviceLease")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __repr__(self):
        return (
            f"PageDeviceLease(page_version_id={self.page_version_id!r}, "
            f"allocation_id={self.allocation_id!r}, closed={self.closed})"
        )


class PageResidencyManager:
    """Manages immutable PageVersion replicas in a bounded DevicePool.

    The manager supports both synchronous materialization and asynchronous
    pinned-staging H2D uploads. DeviceLease Events protect the physical replica;
    PageDeviceLease retains the logical PageVersion until those Events complete.
    """

    def __init__(self, runtime, pool: DevicePool, capacity_bytes: int | None = None):
        if not isinstance(pool, DevicePool):
            raise TypeError("pool must be a GMMR DevicePool")
        if capacity_bytes is None:
            capacity_bytes = pool.capacity_bytes
        if (
            not isinstance(capacity_bytes, int)
            or isinstance(capacity_bytes, bool)
            or capacity_bytes < 0
            or capacity_bytes > pool.capacity_bytes
        ):
            raise ValueError("capacity_bytes must be between 0 and DevicePool capacity")
        self.runtime = runtime
        self.pool = pool
        self.capacity_bytes = capacity_bytes
        self._lock = RLock()
        self._records: dict[str, _DeviceReplica] = {}
        self._lru: OrderedDict[str, None] = OrderedDict()
        self._pending_page_leases: dict[str, tuple[str, object]] = {}
        self._backed_candidates: OrderedDict[_BackedCandidateKey, _BackedCandidate] = OrderedDict()
        self._reclaimed_candidate_count = 0
        self._reclaimed_candidate_bytes = 0
        self._adopted_candidate_count = 0
        self._adopted_candidate_bytes = 0
        self._resident_bytes = 0
        self._peak_resident_bytes = 0
        self._upload_count = 0
        self._upload_bytes = 0
        self._readback_count = 0
        self._readback_bytes = 0
        self._cache_hit_count = 0
        self._cache_miss_count = 0
        self._eviction_count = 0
        self._retirement_count = 0
        self._closed = False
        self._residency_authority = None

    def configure_residency_authority(self, authority):
        """Attach optional synchronous replica accounting before any allocations.

        The authority owns quota and allocation evidence, the manager retains
        its existing PageVersion index, lease and eviction machinery.
        """
        with self.runtime._metadata_lock, self._lock:
            self._ensure_open()
            if (self._residency_authority is not None or self._records
                    or self._backed_candidates or self.pool.stats().allocated_bytes):
                raise ValueError("residency authority requires a pristine pool")
            if authority.runtime is not self.runtime:
                raise ValueError("residency authority belongs to another runtime")
            self._residency_authority = authority

    def _ensure_open(self):
        if self._closed:
            raise PageResidencyClosed("PageResidencyManager is closed")

    @staticmethod
    def _info(record: _DeviceReplica) -> DeviceReplicaInfo:
        info = record.info
        return DeviceReplicaInfo(
            replica_id=info.replica_id,
            page_version_id=info.page_version_id,
            allocation_id=info.allocation_id,
            allocation_generation=info.allocation_generation,
            byte_offset=info.byte_offset,
            byte_length=info.byte_length,
            dtype=info.dtype,
            shape=info.shape,
            device=info.device,
            content_checksum=info.content_checksum,
            state=record.state,
        )

    def _remove_record_locked(self, page_version_id: str) -> None:
        record = self._records.get(page_version_id)
        if record is not None and self._residency_authority is not None:
            # Do not discard the index if retirement evidence is incomplete.
            self._residency_authority.retire(page_version_id, record.buffer)
        self._records.pop(page_version_id, None)
        self._lru.pop(page_version_id, None)
        if record is not None:
            self._resident_bytes -= record.info.byte_length
            if self._resident_bytes < 0:
                raise RuntimeError("Device residency byte accounting underflow")

    @property
    def _candidate_metadata_count(self):
        with self._lock:
            return len(self._backed_candidates)

    def _try_retain_backed(
        self, key: _BackedCandidateKey, buffer: DeviceBuffer, *,
        receipt: StageReceipt | None = None,
        successor_preferred: bool = False,
    ) -> bool:
        """Internal producer handoff, not a public staging/commit API.

        Caller certifies a completed, fenced full-Page staging write and no
        escaped writable views. This layer verifies physical ownership only.
        The producer handle is invalidated on success, not on rejection.
        The supplied receipt is retained for post-publication adoption; this
        method still validates only physical ownership, not PageVersion semantics.
        """
        if not isinstance(key, _BackedCandidateKey) or not key.transaction_id:
            raise ValueError("a transaction candidate key is required")
        if (type(key.revision) is not int or key.revision < 1 or not key.coordinate
                or any(type(i) is not int or i < 0 for i in key.coordinate)):
            raise ValueError("invalid candidate coordinate or revision")
        if not isinstance(buffer, DeviceBuffer) or buffer._pool is not self.pool:
            return False
        if receipt is not None and (
            not isinstance(receipt, StageReceipt)
            or receipt.coordinate != key.coordinate
            or receipt.revision != key.revision
            or receipt.nbytes != buffer.byte_length
        ):
            return False
        with self.runtime._metadata_lock, self._lock:
            self._ensure_open()
            if any(k.transaction_id == key.transaction_id and k.coordinate == key.coordinate
                   for k in self._backed_candidates):
                return False  # revision invalidation is an explicit producer operation
            if any(r.buffer.allocation_id == buffer.allocation_id for r in self._records.values()):
                return False
            if any(r.buffer.allocation_id == buffer.allocation_id for r in self._backed_candidates.values()):
                return False
            budget = self.runtime.budget
            if budget is not None and self.runtime._metadata_entry_count() + 1 > budget.cached_metadata_entries:
                return False
            if (self._residency_authority is not None
                    and not self._residency_authority.validate_candidate(key, buffer)):
                return False
            # Reserve metadata before moving. Registry is inaccessible while
            # the lock is held. Failed physical validation leaves the caller owner.
            record = _BackedCandidate(key, buffer, receipt=receipt,
                                      successor_preferred=bool(successor_preferred))
            self._backed_candidates[key] = record
            try:
                record.buffer = self.pool._move_unleased_buffer(buffer)
            except (DeviceBufferReleased, DeviceBufferLeased):
                del self._backed_candidates[key]
                return False
            except BaseException:
                del self._backed_candidates[key]
                raise
            if self._residency_authority is not None:
                self._residency_authority.retained(key, record.buffer)
            return True

    def _candidate_reclaimable_locked(self, record):
        """Requires manager and pool locks. Also used by ResourceObservation."""
        buffer = record.buffer
        key = buffer.allocation_id
        allocation = self.pool._allocations.get(key)
        return (not record.cleanup_pending and buffer._pool is self.pool
                and not buffer.closed and key not in self.pool._release_requested
                and allocation is not None and allocation.generation == buffer.generation
                and allocation.offset == buffer.offset and allocation.length == buffer.byte_length
                and not self.pool._allocation_leases.get(key))

    def _release_candidate_locked(self, key, *, reclaimed=False, wait=False):
        """Keep cleanup responsibility until physical release is confirmed."""
        record = self._backed_candidates.get(key)
        if record is None:
            return False
        buffer = record.buffer
        record.cleanup_pending = True
        try:
            buffer.close()
            if self.pool.has_allocation(buffer.allocation_id, buffer.generation):
                self.pool.reap(wait=wait)
            if self.pool.has_allocation(buffer.allocation_id, buffer.generation):
                raise DevicePoolBusy("candidate allocation still has outstanding ownership")
        finally:
            if not self.pool.has_allocation(buffer.allocation_id, buffer.generation):
                if self._residency_authority is not None:
                    self._residency_authority.discard_candidate(key, buffer)
                del self._backed_candidates[key]
                if reclaimed:
                    self._reclaimed_candidate_count += 1
                    self._reclaimed_candidate_bytes += buffer.byte_length
        return True

    def _invalidate_backed_candidate(
        self, transaction_id: str, coordinate, *, wait: bool = True,
    ) -> tuple[str, ...]:
        """Invalidate retained output after a newer staging write to its Page."""
        coordinate = tuple(coordinate)
        errors = []
        with self._lock:
            self._ensure_open()
            for key in tuple(self._backed_candidates):
                if key.transaction_id != transaction_id or key.coordinate != coordinate:
                    continue
                try:
                    self._release_candidate_locked(key, wait=wait)
                except Exception as exc:
                    errors.append(
                        f"invalidate candidate {coordinate}: {type(exc).__name__}: {exc}"
                    )
        return tuple(errors)

    def _discard_backed_candidate(self, key, *, wait=False):
        with self._lock:
            self._ensure_open()
            return self._release_candidate_locked(key, wait=wait)

    def _discard_transaction_candidates(self, transaction_id, *, wait=False):
        with self._lock:
            self._ensure_open()
            for key in tuple(self._backed_candidates):
                if key.transaction_id == transaction_id:
                    self._release_candidate_locked(key, wait=wait)

    def _adopt_backed_candidates(
        self, transaction_id: str, page_versions, *, layout_epoch: int,
        stage_receipts=None,
    ) -> tuple[str, ...]:
        """Best-effort post-publication transfer from private candidates to replicas.

        The caller holds Runtime._metadata_lock and has already switched the
        published root. A failed optimization is cold-published, never rolled
        back or reported as a retryable transaction failure.
        """
        errors = []
        with self.runtime._metadata_lock, self._lock:
            self._ensure_open()
            by_coordinate = {
                tuple(page.page_key.coordinate): page for page in page_versions
            }
            # Stable priority order; no-hint candidates keep insertion order.
            keys = sorted(
                (key for key in self._backed_candidates if key.transaction_id == transaction_id),
                key=lambda key: not self._backed_candidates[key].successor_preferred,
            )
            for key in keys:
                if key.transaction_id != transaction_id:
                    continue
                record = self._backed_candidates.get(key)
                if record is None:
                    continue
                page = by_coordinate.get(key.coordinate)
                receipt = record.receipt
                current_receipt = (
                    None if stage_receipts is None
                    else stage_receipts.get(key.coordinate)
                )
                reason = None
                if record.cleanup_pending:
                    reason = "candidate cleanup is already pending"
                elif page is None:
                    reason = "no prepared PageVersion for candidate coordinate"
                elif receipt is None:
                    reason = "candidate has no staging receipt"
                elif receipt.coordinate != key.coordinate or receipt.revision != key.revision:
                    reason = "staging receipt identity mismatch"
                elif current_receipt != receipt:
                    reason = "candidate staging revision is no longer current"
                elif receipt.layout_epoch != layout_epoch:
                    reason = "staging layout epoch mismatch"
                elif receipt.shape != tuple(page.valid_region.shape):
                    reason = "staging shape does not match PageVersion"
                elif receipt.dtype != page.dtype:
                    reason = "staging dtype does not match PageVersion"
                elif receipt.nbytes != record.buffer.byte_length:
                    reason = "staging byte length does not match Allocation"
                elif receipt.checksum != page.content_checksum:
                    reason = "staging checksum does not match PageVersion"
                elif self.runtime.page_version_store.get(page.page_version_id) != page:
                    reason = "prepared PageVersion is not registered"
                elif page.page_version_id in self._records:
                    reason = "PageVersion already has a device replica"
                elif self.capacity_bytes is not None and (
                    self._resident_bytes + record.buffer.byte_length > self.capacity_bytes
                ):
                    reason = "published residency capacity is insufficient"
                else:
                    try:
                        with self.pool._lock:
                            allocation = self.pool._validate_unleased_buffer(record.buffer)
                        if allocation.generation != record.buffer.generation:
                            reason = "Allocation generation changed"
                    except Exception as exc:
                        reason = f"Allocation is not adoptable: {type(exc).__name__}: {exc}"

                if reason is not None:
                    try:
                        self._release_candidate_locked(key, wait=True)
                    except Exception as exc:
                        errors.append(
                            f"candidate {key.coordinate} not adopted ({reason}); "
                            f"cleanup pending: {type(exc).__name__}: {exc}"
                        )
                    else:
                        errors.append(f"candidate {key.coordinate} not adopted: {reason}")
                    continue

                buffer = record.buffer
                info = DeviceReplicaInfo(
                    replica_id=f"device-replica-{uuid4().hex}",
                    page_version_id=page.page_version_id,
                    allocation_id=buffer.allocation_id,
                    allocation_generation=buffer.generation,
                    byte_offset=buffer.offset,
                    byte_length=buffer.byte_length,
                    dtype=page.dtype,
                    shape=tuple(page.valid_region.shape),
                    device=self.pool.device,
                    content_checksum=page.content_checksum,
                    state="VALID",
                )
                # Registry handoff is atomic under manager + metadata locks.
                if self._residency_authority is not None:
                    try:
                        self._residency_authority.adopt(key, page, buffer)
                    except Exception as exc:
                        errors.append(f"candidate {key.coordinate} accounting adoption: {exc}")
                        self._release_candidate_locked(key, wait=True)
                        continue
                del self._backed_candidates[key]
                replica = _DeviceReplica(info=info, buffer=buffer)
                self._records[page.page_version_id] = replica
                self._lru[page.page_version_id] = None
                self._resident_bytes += buffer.byte_length
                self._peak_resident_bytes = max(
                    self._peak_resident_bytes, self._resident_bytes
                )
                self._adopted_candidate_count += 1
                self._adopted_candidate_bytes += buffer.byte_length
        return tuple(errors)

    def _reclaim_one_backed_locked(self):
        # Preference changes order only. Even a preferred candidate is
        # reclaimable, and published replicas retain the original policy.
        fallback = None
        for key, record in self._backed_candidates.items():
            with self.pool._lock:
                eligible = self._candidate_reclaimable_locked(record)
            if not eligible:
                continue
            if not record.successor_preferred:
                return self._release_candidate_locked(key, reclaimed=True)
            if fallback is None:
                fallback = key
        if fallback is not None:
            return self._release_candidate_locked(fallback, reclaimed=True)
        return False

    def _allocate_physical_locked(self, size, *, owner, alignment=None):
        while True:
            try:
                return self.pool.allocate(size, owner=owner, alignment=alignment)
            except DeviceOutOfMemory:
                # Coordinated execution owns reclamation at a pre-launch
                # boundary, after compensating the attempted allocation.
                if self._residency_authority is not None:
                    raise
                if self._reclaim_one_backed_locked():
                    continue
                if not self._evict_one_locked():
                    raise

    def _evict_one_locked(self) -> bool:
        for page_version_id in tuple(self._lru.keys()):
            record = self._records.get(page_version_id)
            if record is None:
                self._lru.pop(page_version_id, None)
                continue
            if record.state != "VALID" or record.active_leases:
                continue
            record.buffer.close()
            self._remove_record_locked(page_version_id)
            self._eviction_count += 1
            self.runtime._record_resource_event(
                "evict",
                resource_id=record.info.allocation_id,
                resource_tier="hbm",
                page_id=page_version_id,
                bytes=record.info.byte_length,
                metadata={"replica_id": record.info.replica_id, "reason": "residency_lru_or_explicit"},
            )
            return True
        return False

    def _allocate_buffer_locked(self, page_version: PageVersion, payload: np.ndarray) -> DeviceBuffer:
        size = int(payload.nbytes)
        if size > self.capacity_bytes:
            pool_stats = self.pool.stats()
            raise DeviceOutOfMemory(
                size,
                max(0, self.capacity_bytes - self._resident_bytes),
                min(self.capacity_bytes, pool_stats.largest_free_block),
            )

        while self._resident_bytes + size > self.capacity_bytes:
            if self._residency_authority is not None or not self._evict_one_locked():
                pool_stats = self.pool.stats()
                raise DeviceOutOfMemory(
                    size,
                    max(0, self.capacity_bytes - self._resident_bytes),
                    min(self.capacity_bytes, pool_stats.largest_free_block),
                )

        return self._allocate_physical_locked(
            size, owner=f"page:{page_version.page_version_id}",
            alignment=np.dtype(page_version.dtype).alignment,
        )

    def _ensure_resident_locked(self, page_version: PageVersion) -> _DeviceReplica:
        self._ensure_open()
        current = self.runtime.page_version_store.get(page_version.page_version_id)
        if current != page_version:
            raise DataCorruption(
                f"PageVersion metadata changed for {page_version.page_version_id}"
            )

        existing = self._records.get(page_version.page_version_id)
        if existing is not None and existing.state in ("VALID", "UPLOADING") and not existing.buffer.closed:
            # A synchronous consumer may encounter a replica first uploaded by
            # the overlapped path. It must not observe partially copied bytes.
            if existing.upload_event is not None:
                existing.upload_event.synchronize()
                if existing.upload_staging_lease is not None:
                    existing.upload_staging_lease.close()
                    existing.upload_staging_lease = None
                if existing.state == "UPLOADING":
                    existing.state = "VALID"
                    existing.info = DeviceReplicaInfo(
                        replica_id=existing.info.replica_id,
                        page_version_id=existing.info.page_version_id,
                        allocation_id=existing.info.allocation_id,
                        allocation_generation=existing.info.allocation_generation,
                        byte_offset=existing.info.byte_offset,
                        byte_length=existing.info.byte_length,
                        dtype=existing.info.dtype,
                        shape=existing.info.shape,
                        device=existing.info.device,
                        content_checksum=existing.info.content_checksum,
                        state="VALID",
                    )
            self._lru.move_to_end(page_version.page_version_id)
            self._cache_hit_count += 1
            return existing
        if existing is not None:
            if existing.active_leases:
                raise PageResidencyBusy(
                    f"PageVersion {page_version.page_version_id} has a retiring device replica in use"
                )
            self._remove_record_locked(page_version.page_version_id)

        self._cache_miss_count += 1
        payload = np.asarray(
            self.runtime.page_store.read_page(page_version),
            dtype=np.dtype(page_version.dtype),
        )
        if tuple(payload.shape) != page_version.valid_region.shape:
            raise DataCorruption(
                f"stored shape {tuple(payload.shape)} does not match "
                f"PageVersion region {page_version.valid_region.shape}"
            )
        # PageStore.read_page already verified this payload against
        # page_version.content_checksum, so skip a second full-page hash here.
        payload = np.ascontiguousarray(payload)

        if self._residency_authority is not None:
            buffer = self._residency_authority.allocate(
                page_version, payload,
                lambda: self._allocate_buffer_locked(page_version, payload),
            )
        else:
            buffer = self._allocate_buffer_locked(page_version, payload)
            try:
                upload_started_ns = monotonic_ns()
                buffer.write(payload)
                upload_ended_ns = monotonic_ns()
                self.runtime._record_resource_event(
                    "h2d",
                    resource_id=buffer.allocation_id,
                    page_id=page_version.page_version_id,
                    source_tier="host",
                    destination_tier="hbm",
                    bytes=buffer.byte_length,
                    start_ns=upload_started_ns,
                    end_ns=upload_ended_ns,
                    status="completed",
                    metadata={
                        "path": "synchronous_page_upload",
                        "timing_scope": "host_wall_including_copy",
                        "device": self.pool.device,
                    },
                )
            except Exception:
                buffer.close()
                raise

        info = DeviceReplicaInfo(
            replica_id=f"device-replica-{uuid4().hex}",
            page_version_id=page_version.page_version_id,
            allocation_id=buffer.allocation_id,
            allocation_generation=buffer.generation,
            byte_offset=buffer.offset,
            byte_length=buffer.byte_length,
            dtype=page_version.dtype,
            shape=tuple(payload.shape),
            device=self.pool.device,
            content_checksum=page_version.content_checksum,
            state="VALID",
        )
        record = _DeviceReplica(info=info, buffer=buffer)
        self._records[page_version.page_version_id] = record
        self._lru[page_version.page_version_id] = None
        self._resident_bytes += buffer.byte_length
        self._peak_resident_bytes = max(self._peak_resident_bytes, self._resident_bytes)
        self._upload_count += 1
        self._upload_bytes += buffer.byte_length
        return record

    def _ensure_resident_async_locked(
        self, page_version: PageVersion, *, staging_pool, copy_stream, owner: str
    ):
        """Create or reuse a Page replica, scheduling H2D on the supplied copy Stream.

        Returns (replica, device_lease). The returned DeviceLease already tracks
        the upload completion Event, so closing it cannot free the allocation
        while the copy is still in flight.
        """
        self._ensure_open()
        current = self.runtime.page_version_store.get(page_version.page_version_id)
        if current != page_version:
            raise DataCorruption(
                f"PageVersion metadata changed for {page_version.page_version_id}"
            )

        existing = self._records.get(page_version.page_version_id)
        if existing is not None and existing.state in ("VALID", "UPLOADING") and not existing.buffer.closed:
            self._lru.move_to_end(page_version.page_version_id)
            self._cache_hit_count += 1
            device_lease = existing.buffer.lease(owner=owner)
            if existing.upload_event is not None:
                device_lease.track_event(existing.upload_event)
            return existing, device_lease
        if existing is not None:
            if existing.active_leases:
                raise PageResidencyBusy(
                    f"PageVersion {page_version.page_version_id} has a retiring device replica in use"
                )
            self._remove_record_locked(page_version.page_version_id)

        self._cache_miss_count += 1
        payload = np.asarray(
            self.runtime.page_store.read_page(page_version),
            dtype=np.dtype(page_version.dtype),
        )
        if tuple(payload.shape) != page_version.valid_region.shape:
            raise DataCorruption(
                f"stored shape {tuple(payload.shape)} does not match "
                f"PageVersion region {page_version.valid_region.shape}"
            )
        # PageStore.read_page already verified this payload against
        # page_version.content_checksum; re-hashing it here only re-proves the
        # same bytes and is a measurable per-Page cost.
        payload = np.ascontiguousarray(payload)

        buffer = self._allocate_buffer_locked(page_version, payload)
        device_lease = None
        staging_lease = None
        upload_event = None
        upload_started_ns = monotonic_ns()
        try:
            if self.pool.device.startswith("cuda"):
                device_lease = buffer.lease(owner=owner)
                staging_lease = staging_pool.acquire()
                staged_bytes = staging_lease.write_array(payload)
                if staged_bytes != buffer.byte_length:
                    raise DataCorruption("staging payload size does not match DeviceBuffer size")
                device_lease.retain_until_complete(staging_lease)
                upload_event = device_lease.copy_from_host_async(
                    staging_lease.host_buffer, staged_bytes, copy_stream
                )
            else:
                # CPU reference backend is synchronous; write before taking a
                # lease because ordinary DeviceBuffer.write rejects leased buffers.
                buffer.write(payload)
                device_lease = buffer.lease(owner=owner)
                upload_event = CompletedDeviceEvent()
                device_lease.track_event(upload_event)

            upload_ended_ns = monotonic_ns()
            is_async_cuda = self.pool.device.startswith("cuda")
            self.runtime._record_resource_event(
                "h2d",
                resource_id=buffer.allocation_id,
                page_id=page_version.page_version_id,
                source_tier="host",
                destination_tier="hbm",
                bytes=buffer.byte_length,
                start_ns=upload_started_ns,
                end_ns=upload_ended_ns,
                status="submitted" if is_async_cuda else "completed",
                metadata={
                    "path": "asynchronous_page_upload" if is_async_cuda else "synchronous_cpu_page_upload",
                    "timing_scope": "host_enqueue" if is_async_cuda else "host_execution",
                    "completion_event_tracked": True,
                    "device": self.pool.device,
                },
            )
            replica_state = "UPLOADING" if is_async_cuda else "VALID"
            info = DeviceReplicaInfo(
                replica_id=f"device-replica-{uuid4().hex}",
                page_version_id=page_version.page_version_id,
                allocation_id=buffer.allocation_id,
                allocation_generation=buffer.generation,
                byte_offset=buffer.offset,
                byte_length=buffer.byte_length,
                dtype=page_version.dtype,
                shape=tuple(payload.shape),
                device=self.pool.device,
                content_checksum=page_version.content_checksum,
                state=replica_state,
            )
            record = _DeviceReplica(
                info=info,
                buffer=buffer,
                state=replica_state,
                upload_event=upload_event,
                upload_staging_lease=staging_lease,
            )
            self._records[page_version.page_version_id] = record
            self._lru[page_version.page_version_id] = None
            self._resident_bytes += buffer.byte_length
            self._peak_resident_bytes = max(self._peak_resident_bytes, self._resident_bytes)
            self._upload_count += 1
            self._upload_bytes += buffer.byte_length
            return record, device_lease
        except Exception:
            # If an async copy was submitted, the DeviceLease keeps the buffer
            # reserved until its Event or conservative device sync completes.
            safe_to_release = device_lease is None
            try:
                if device_lease is not None and not device_lease.closed:
                    device_lease.close(wait=True)
                safe_to_release = device_lease is None or not self.pool.has_lease(device_lease.lease_id)
            finally:
                if staging_lease is not None and safe_to_release:
                    staging_lease.close()
                buffer.close()
            raise

    def lease_page_async(
        self, page_version: PageVersion, *, staging_pool, copy_stream, owner: str = "device-prefetch"
    ) -> PageDeviceLease:
        """Acquire a PageDeviceLease while scheduling a pinned H2D upload asynchronously."""
        if self._residency_authority is not None:
            raise ValueError("accounted residency currently requires synchronous uploads")
        with self.runtime._metadata_lock:
            page_lease = self.runtime._lease_page_version(page_version, owner=owner)
            device_lease = None
            try:
                self.reap()
                with self._lock:
                    record, device_lease = self._ensure_resident_async_locked(
                        page_version,
                        staging_pool=staging_pool,
                        copy_stream=copy_stream,
                        owner=owner,
                    )
                    record.active_leases += 1
                    self._lru.move_to_end(page_version.page_version_id)
                    return PageDeviceLease(self, record, page_lease, device_lease)
            except Exception:
                if device_lease is not None and not device_lease.closed:
                    device_lease.close(wait=True)
                page_lease.close()
                raise

    def allocate_workspace_buffer(self, size_bytes: int, *, owner: str = "streaming-workspace",
                                  alignment=None) -> DeviceBuffer:
        """Allocate a transient DevicePool buffer, evicting only unleased replicas.

        Workspace allocations are not PageVersion replicas and are therefore not
        counted in ``resident_bytes``. They still consume the same physical pool
        capacity and are released by the caller after its completion Event.
        """
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes <= 0:
            raise ValueError("size_bytes must be a positive integer")
        with self._lock:
            self._ensure_open()
            return self._allocate_physical_locked(size_bytes, owner=f"workspace:{owner}", alignment=alignment)

    def prefetch(self, page_version: PageVersion) -> DeviceReplicaInfo:
        """Materialize one immutable PageVersion in the DevicePool."""
        # Serialize the logical lease + residency publication against Runtime GC.
        with self.runtime._metadata_lock:
            page_lease = self.runtime._lease_page_version(
                page_version, owner="device-prefetch"
            )
            try:
                self.reap()
                with self._lock:
                    record = self._ensure_resident_locked(page_version)
                    return self._info(record)
            finally:
                page_lease.close()

    ensure_resident = prefetch

    def try_lease_valid(self, page_version: PageVersion, *, owner="protected-input"):
        """Acquire an exact ready resident version, never upload or evict on a miss."""
        with self.runtime._metadata_lock, self._lock:
            self._ensure_open()
            if self.runtime.page_version_store.get(page_version.page_version_id) != page_version:
                raise DataCorruption("PageVersion metadata changed")
            record = self._records.get(page_version.page_version_id)
            if record is None or record.state != "VALID" or record.buffer.closed:
                return None
            page_lease = self.runtime._lease_page_version(page_version, owner=owner)
            try:
                device_lease = record.buffer.lease(owner=owner)
            except BaseException:
                page_lease.close()
                raise
            record.active_leases += 1
            self._cache_hit_count += 1
            self._lru.move_to_end(page_version.page_version_id)
            return PageDeviceLease(self, record, page_lease, device_lease)

    def try_optional_output(self, size, *, alignment):
        """Allocate O only from actual free space, with no eviction of hot Pages."""
        if self._residency_authority is not None:
            raise ValueError("accounted output must be prepared before Grant start")
        with self._lock:
            self._ensure_open()
            retained = sum(r.buffer.byte_length for r in self._backed_candidates.values())
            if self._resident_bytes + retained + size > self.capacity_bytes:
                return None
            try:
                return self.pool.allocate(size, owner="optional-output", alignment=alignment)
            except DeviceOutOfMemory:
                return None

    def lease_page(self, page_version: PageVersion, *, owner: str = "device-kernel") -> PageDeviceLease:
        """Acquire a logical + physical lease for an already/potentially resident Page."""
        # The Runtime metadata lock orders this operation with Snapshot roots,
        # transaction publication, and GC retirement.
        with self.runtime._metadata_lock:
            page_lease = self.runtime._lease_page_version(page_version, owner=owner)
            try:
                self.reap()
                with self._lock:
                    record = self._ensure_resident_locked(page_version)
                    device_lease = record.buffer.lease(owner=owner)
                    record.active_leases += 1
                    self._lru.move_to_end(page_version.page_version_id)
                    return PageDeviceLease(self, record, page_lease, device_lease)
            except Exception:
                page_lease.close()
                raise

    def _defer_page_lease(self, lease: PageDeviceLease) -> None:
        with self._lock:
            self._pending_page_leases[lease._device_lease.lease_id] = (
                lease.page_version_id,
                lease._page_lease,
            )

    def reap(self, *, wait: bool = False):
        """Reap completed transfers/leases and release their pinned staging slots."""
        first_error = None
        with self._lock:
            for record in tuple(self._records.values()):
                staging_lease = record.upload_staging_lease
                event = record.upload_event
                if staging_lease is None or event is None:
                    continue
                try:
                    if wait:
                        event.synchronize()
                        complete = True
                    else:
                        complete = bool(event.query())
                except Exception as exc:
                    first_error = first_error or exc
                    complete = False
                if complete:
                    staging_lease.close()
                    record.upload_staging_lease = None
                    if record.state == "UPLOADING":
                        record.state = "VALID"
                        record.info = DeviceReplicaInfo(
                            replica_id=record.info.replica_id,
                            page_version_id=record.info.page_version_id,
                            allocation_id=record.info.allocation_id,
                            allocation_generation=record.info.allocation_generation,
                            byte_offset=record.info.byte_offset,
                            byte_length=record.info.byte_length,
                            dtype=record.info.dtype,
                            shape=record.info.shape,
                            device=record.info.device,
                            content_checksum=record.info.content_checksum,
                            state="VALID",
                        )
        if first_error is not None:
            raise first_error
        pool_report = self.pool.reap(wait=wait)
        first_error = None
        with self._lock:
            for lease_id, (page_version_id, page_lease) in tuple(self._pending_page_leases.items()):
                if self.pool.has_lease(lease_id):
                    continue
                try:
                    page_lease.close()
                except Exception as exc:  # cleanup bookkeeping must still complete
                    first_error = first_error or exc
                self._pending_page_leases.pop(lease_id, None)
                record = self._records.get(page_version_id)
                if record is not None:
                    record.active_leases -= 1
                    if record.active_leases < 0:
                        raise RuntimeError("device Page lease accounting underflow")
                    if record.state == "RETIRING" and record.active_leases == 0:
                        self._remove_record_locked(page_version_id)
        if first_error is not None:
            raise first_error
        return pool_report

    def readback(self, page_version: PageVersion) -> np.ndarray:
        """Synchronously copy a resident immutable Page back to a caller-owned NumPy array."""
        with self.runtime._metadata_lock:
            page_lease = self.runtime._lease_page_version(
                page_version, owner="device-readback"
            )
            try:
                self.reap()
                with self._lock:
                    record = self._ensure_resident_locked(page_version)
                    if record.active_leases:
                        raise DeviceBufferLeased(
                            f"cannot synchronously read back PageVersion {page_version.page_version_id} "
                            "while a DeviceLease is active"
                        )
                    readback_started_ns = monotonic_ns()
                    raw = record.buffer.read()
                    readback_ended_ns = monotonic_ns()
                    self.runtime._record_resource_event(
                        "d2h",
                        resource_id=record.info.allocation_id,
                        page_id=page_version.page_version_id,
                        source_tier="hbm",
                        destination_tier="host",
                        bytes=len(raw),
                        start_ns=readback_started_ns,
                        end_ns=readback_ended_ns,
                        status="completed",
                        metadata={
                            "path": "synchronous_page_readback",
                            "timing_scope": "host_wall_including_copy",
                            "device": self.pool.device,
                        },
                    )
                    array = np.frombuffer(raw, dtype=np.dtype(page_version.dtype)).copy()
                    array = array.reshape(record.info.shape)
                    checksum = content_checksum(array)
                    if page_version.content_checksum is not None and checksum != page_version.content_checksum:
                        record.state = "INVALID"
                        record.buffer.close()
                        self._remove_record_locked(page_version.page_version_id)
                        raise DataCorruption(
                            f"device replica checksum mismatch for {page_version.page_version_id}"
                        )
                    self._readback_count += 1
                    self._readback_bytes += len(raw)
                    self._lru.move_to_end(page_version.page_version_id)
                    return array
            finally:
                page_lease.close()

    def evict(self, page_version_id: str) -> bool:
        """Evict a cached device replica without changing logical PageVersion data."""
        with self._lock:
            self._ensure_open()
            record = self._records.get(page_version_id)
            if record is None:
                return False
            if record.active_leases:
                raise PageResidencyBusy(
                    f"cannot evict PageVersion {page_version_id}: {record.active_leases} device lease(s) active"
                )
            record.buffer.close()
            self._remove_record_locked(page_version_id)
            self._eviction_count += 1
            return True

    def retire_page_version(self, page_version_id: str) -> bool:
        """Invalidate the device cache entry before Runtime GC retires its PageVersion."""
        with self.runtime._metadata_lock:
            with self._lock:
                record = self._records.get(page_version_id)
                if record is None:
                    return False
                if record.state == "RETIRING":
                    return False
                record.state = "RETIRING"
                self._lru.pop(page_version_id, None)
                record.buffer.close()
                self._retirement_count += 1
                if record.active_leases == 0:
                    self._remove_record_locked(page_version_id)
                return True

    def _lru_snapshot(self) -> tuple[tuple[str, int], ...]:
        """Return a read-only (PageVersionId, bytes) snapshot, oldest first.

        This is an internal observation hook for planning/diagnostics. Callers
        must not mutate the returned order or treat it as a reservation.
        """
        with self._lock:
            return tuple(
                (page_version_id, record.info.byte_length)
                for page_version_id in self._lru
                if (record := self._records.get(page_version_id)) is not None
                and record.state == "VALID"
            )

    def get_replica(self, page_version_id: str) -> DeviceReplicaInfo | None:
        with self._lock:
            record = self._records.get(page_version_id)
            if record is None or record.state != "VALID":
                return None
            return self._info(record)

    def stats(self) -> DeviceResidencyStats:
        with self._lock, self.pool._lock:
            # Keep registry responsibility distinct from live physical bytes:
            # a deferred release can complete before the next manager cleanup.
            retained_count = retained_bytes = pending_count = pending_bytes = 0
            for record in self._backed_candidates.values():
                buffer = record.buffer
                allocation = self.pool._allocations.get(buffer.allocation_id)
                live_bytes = (allocation.length if allocation is not None
                              and allocation.generation == buffer.generation else 0)
                if record.cleanup_pending:
                    pending_count += 1
                    pending_bytes += live_bytes
                elif live_bytes:
                    retained_count += 1
                    retained_bytes += live_bytes
            return DeviceResidencyStats(
                capacity_bytes=self.capacity_bytes,
                resident_bytes=self._resident_bytes,
                peak_resident_bytes=self._peak_resident_bytes,
                resident_pages=sum(record.state in ("VALID", "UPLOADING") for record in self._records.values()),
                active_page_leases=sum(record.active_leases for record in self._records.values()),
                pending_page_leases=len(self._pending_page_leases),
                upload_count=self._upload_count,
                upload_bytes=self._upload_bytes,
                readback_count=self._readback_count,
                readback_bytes=self._readback_bytes,
                cache_hit_count=self._cache_hit_count,
                cache_miss_count=self._cache_miss_count,
                eviction_count=self._eviction_count,
                retirement_count=self._retirement_count,
                backend=str(getattr(self.pool._backend, "name", type(self.pool._backend).__name__)),
                device=self.pool.device,
                closed=self._closed,
                retained_candidate_count=retained_count,
                retained_candidate_bytes=retained_bytes,
                reclaimed_candidate_count=self._reclaimed_candidate_count,
                reclaimed_candidate_bytes=self._reclaimed_candidate_bytes,
                candidate_cleanup_pending_count=pending_count,
                candidate_cleanup_pending_bytes=pending_bytes,
                adopted_candidate_count=self._adopted_candidate_count,
                adopted_candidate_bytes=self._adopted_candidate_bytes,
            )

    def close(self, *, wait: bool = False) -> None:
        with self.runtime._metadata_lock:
            if self._closed:
                return
            self.reap(wait=wait)
            with self._lock:
                active = sum(record.active_leases for record in self._records.values())
                if active or self._pending_page_leases:
                    raise DevicePoolBusy(
                        f"cannot close PageResidencyManager with {active} active/deferred Page lease(s)"
                    )
                for key in tuple(self._backed_candidates):
                    self._release_candidate_locked(key, wait=wait)
                for page_version_id in tuple(self._records):
                    record = self._records[page_version_id]
                    record.buffer.close()
                    self._remove_record_locked(page_version_id)
                self._closed = True
