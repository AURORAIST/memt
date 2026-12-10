# 分层 Page 访问门面：后备副本 + Host LRU 缓存的组合读取路径。

from __future__ import annotations

from time import monotonic_ns

import numpy as np

from ...core.metadata import PageVersion
from ...core.region import Region
from ...errors import DataCorruption, DataUnavailable
from .cache import PageCache
from .disk import DiskStore
from .host import HostStore
from .replicas import VerificationCache


class PageStore:
    """Tiered page access: immutable file backing plus a bounded Host LRU cache."""

    def __init__(
        self,
        host_store: HostStore,
        disk_store: DiskStore,
        working_set_bytes: int | None,
        pin_checker=None,
        begin_eviction=None,
        end_eviction=None,
        verification_capacity: int = 4096,
        resource_ledger=None,
    ):
        self.host_store = host_store
        self.disk_store = disk_store
        self._resource_ledger = resource_ledger
        self._resource_ledger_errors = 0
        self.verification = VerificationCache(verification_capacity)
        self.cache = PageCache(
            host_store,
            working_set_bytes,
            pin_checker=pin_checker,
            begin_eviction=begin_eviction,
            end_eviction=end_eviction,
        )
        self.cache_recovery_count = 0
        self._closed = False

    def set_resource_ledger(self, ledger) -> None:
        if ledger is None or not callable(getattr(ledger, "record", None)):
            raise TypeError("ledger must provide record(event_type, **fields)")
        if self._resource_ledger is not None and self._resource_ledger is not ledger:
            raise ValueError("a different resource ledger is already attached")
        self._resource_ledger = ledger

    def _record_resource_event(self, event_type, **fields):
        if self._resource_ledger is None:
            return
        try:
            self._resource_ledger.record(event_type, **fields)
        except Exception:
            self._resource_ledger_errors += 1

    def create_page(self, page_version: PageVersion, payload) -> None:
        write_started_ns = monotonic_ns()
        replica = self.disk_store.create_disk_replica(page_version, payload)
        write_ended_ns = monotonic_ns()
        self._record_resource_event(
            "ssd_write",
            resource_id=replica.allocation_id,
            page_id=page_version.page_version_id,
            source_tier="host",
            destination_tier="ssd",
            bytes=int(np.asarray(payload).nbytes),
            start_ns=write_started_ns,
            end_ns=write_ended_ns,
            status="completed",
            metadata={
                "replica_id": replica.replica_id,
                "storage_mode": "pack_or_standalone",
                "byte_semantics": "logical_page_payload",
                "timing_scope": "host_wall_including_storage_write",
            },
        )
        try:
            self.cache.insert(page_version, payload)
        except Exception:
            self.disk_store.discard_page_version(page_version.page_version_id)
            raise

    def read_page(self, page_version: PageVersion) -> np.ndarray:
        if self._closed:
            raise RuntimeError("PageStore is closed")
        try:
            resident_payload = self.cache.read_if_resident(
                page_version, verification=self.verification
            )
        except (DataUnavailable, DataCorruption):
            # A Host replica is only a cache copy. Drop a missing/corrupt copy
            # and recover the immutable PageVersion from its backing replica.
            self.cache.discard_page_version(page_version.page_version_id, force=True)
            self.cache_recovery_count += 1
            resident_payload = None

        if resident_payload is not None:
            return resident_payload

        read_started_ns = monotonic_ns()
        payload = self.disk_store.read_page(page_version, verification=self.verification)
        read_ended_ns = monotonic_ns()
        replica = self.disk_store.catalog.find_valid_disk_replica(page_version.page_version_id)
        self._record_resource_event(
            "ssd_read",
            resource_id=None if replica is None else replica.allocation_id,
            page_id=page_version.page_version_id,
            source_tier="ssd",
            destination_tier="host",
            bytes=int(payload.nbytes),
            start_ns=read_started_ns,
            end_ns=read_ended_ns,
            status="completed",
            metadata={
                "replica_id": None if replica is None else replica.replica_id,
                "byte_semantics": "logical_page_payload",
                "timing_scope": "host_wall_including_storage_read_and_verify",
            },
        )
        # The backing copy is authoritative and was just checksum-verified.
        try:
            self.cache.insert(page_version, payload, trusted=True)
        except MemoryError:
            pass
        return payload

    def read_page_region(self, page_version: PageVersion, region: Region) -> np.ndarray:
        payload = self.read_page(page_version)
        if region.rank != payload.ndim:
            raise ValueError("region rank does not match stored Page rank")
        region.validate_within(tuple(payload.shape))
        slices = tuple(slice(start, stop) for start, stop in zip(region.starts, region.stops))
        return np.array(payload[slices], copy=True, order="C")

    def release_page_version(self, page_version_id: str) -> None:
        self.verification.invalidate(page_version_id)
        self.cache.release_page_version(page_version_id)
        self.disk_store.discard_page_version(page_version_id)

    def discard_page_version(self, page_version_id: str) -> None:
        self.verification.invalidate(page_version_id)
        self.cache.discard_page_version(page_version_id)
        self.disk_store.discard_page_version(page_version_id)

    @property
    def working_set_bytes(self) -> int | None:
        return self.cache.capacity_bytes

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.host_store.clear()
        self.cache.clear_backing()
        self.disk_store.close()
