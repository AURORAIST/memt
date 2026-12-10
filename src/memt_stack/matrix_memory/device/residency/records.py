# 设备驻留的数据模型：副本信息、统计、候选记录与 PageDeviceLease。

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Optional

import numpy as np

from ...errors import PageResidencyBusy
from ...storage.staging import StageReceipt
from ..pool import DeviceBuffer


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
    # 候选从保留到被采纳/回收的累计纳秒，用于 U5 candidate_lifetime。
    adopted_candidate_lifetime_ns: int = 0
    reclaimed_candidate_lifetime_ns: int = 0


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
    # 单调时钟保留时刻；观测候选项生命周期，不参与策略。
    retained_at_ns: int = 0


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
