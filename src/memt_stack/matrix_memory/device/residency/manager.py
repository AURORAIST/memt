# 设备驻留管理器：固定池内的 Page 副本、异步上传、驱逐与回收。

from __future__ import annotations

from collections import OrderedDict
from threading import RLock
from time import monotonic_ns
from uuid import uuid4

import numpy as np

from ...core.metadata import PageVersion
from ...errors import (
    DataCorruption,
    DeviceBufferLeased,
    DeviceOutOfMemory,
    DevicePoolBusy,
    PageResidencyBusy,
    PageResidencyClosed,
)
from ...storage.storage import content_checksum
from ..device_events import CompletedDeviceEvent
from ..pool import DeviceBuffer, DevicePool
from .candidates import CandidateMixin
from .records import (
    DeviceReplicaInfo,
    DeviceResidencyStats,
    PageDeviceLease,
    _BackedCandidateKey,
    _DeviceReplica,
)


class PageResidencyManager(CandidateMixin):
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
        self._backed_candidates: OrderedDict[_BackedCandidateKey, object] = OrderedDict()
        self._reclaimed_candidate_count = 0
        self._reclaimed_candidate_bytes = 0
        self._adopted_candidate_count = 0
        self._adopted_candidate_bytes = 0
        self._adopted_candidate_lifetime_ns = 0
        self._reclaimed_candidate_lifetime_ns = 0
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
            if (
                self._residency_authority is not None
                or self._records
                or self._backed_candidates
                or self.pool.stats().allocated_bytes
            ):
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
                page_version,
                payload,
                lambda: self._allocate_buffer_locked(page_version, payload),
            )
        else:
            buffer = self._allocate_buffer_locked(page_version, payload)
            upload_started_ns = monotonic_ns()
            try:
                buffer.write(payload)
            except Exception:
                buffer.close()
                raise
            self.runtime._record_resource_event(
                "h2d",
                resource_id=buffer.allocation_id,
                page_id=page_version.page_version_id,
                source_tier="host",
                destination_tier="hbm",
                bytes=buffer.byte_length,
                start_ns=upload_started_ns,
                end_ns=monotonic_ns(),
                status="completed",
                metadata={
                    "path": "synchronous_page_upload",
                    "timing_scope": "host_wall_including_copy",
                    "device": self.pool.device,
                },
            )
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

            replica_state = "UPLOADING" if self.pool.device.startswith("cuda") else "VALID"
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
                    self.runtime._record_resource_event(
                        "d2h",
                        resource_id=record.info.allocation_id,
                        page_id=page_version.page_version_id,
                        source_tier="hbm",
                        destination_tier="host",
                        bytes=len(raw),
                        start_ns=readback_started_ns,
                        end_ns=monotonic_ns(),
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
                adopted_candidate_lifetime_ns=self._adopted_candidate_lifetime_ns,
                reclaimed_candidate_lifetime_ns=self._reclaimed_candidate_lifetime_ns,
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
