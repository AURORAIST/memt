# Host 内存副本：原始驻留分配的创建、读取与释放。

from __future__ import annotations

from typing import Dict, Optional
from uuid import uuid4

import numpy as np

from ...core.metadata import PageVersion
from ...core.region import Region
from ...errors import DataCorruption
from .common import content_checksum
from .replicas import Replica, ReplicaCatalog, VerificationCache


class HostStore:
    """Physical resident Host RAM allocations.

    Capacity and replacement policy are owned by PageCache, not by HostStore.
    This keeps raw allocation and residency policy separate.
    """

    def __init__(self, catalog: Optional[ReplicaCatalog] = None, *, resource_ledger=None):
        self.catalog = catalog or ReplicaCatalog()
        self._arrays: Dict[str, np.ndarray] = {}
        self._resource_ledger = resource_ledger
        self._resource_ledger_errors = 0

    def _record_resource_event(self, event_type, **fields):
        if self._resource_ledger is None:
            return
        try:
            self._resource_ledger.record(event_type, **fields)
        except Exception:
            self._resource_ledger_errors += 1

    def set_resource_ledger(self, ledger) -> None:
        if ledger is None or not callable(getattr(ledger, "record", None)):
            raise TypeError("ledger must provide record(event_type, **fields)")
        if self._resource_ledger is ledger:
            return
        if self._resource_ledger is not None:
            raise ValueError("a different resource ledger is already attached")
        self._resource_ledger = ledger
        for replica in self.catalog.all():
            if replica.replica_id in self._arrays:
                self._record_resource_event(
                    "allocate",
                    resource_id=replica.allocation_id,
                    resource_tier="host",
                    page_id=replica.page_version_id,
                    bytes=replica.byte_length,
                    metadata={"replica_id": replica.replica_id, "baseline": True},
                )

    def create_host_replica(self, page_version: PageVersion, data) -> Replica:
        return self._create_host_replica(page_version, data, verify=True)

    def _create_host_replica(self, page_version: PageVersion, data, *, verify: bool) -> Replica:
        """Allocate a Host replica.

        ``verify=False`` is only for callers that already validated the payload
        against ``page_version.content_checksum`` on this code path, such as a
        cache fill right after a verified backing read.
        """
        array = np.asarray(data, dtype=np.dtype(page_version.dtype))
        if tuple(array.shape) != page_version.valid_region.shape:
            raise ValueError(
                f"page payload shape {tuple(array.shape)} does not match "
                f"valid region {page_version.valid_region.shape}"
            )
        array = np.array(array, copy=True, order="C")
        if verify:
            checksum = content_checksum(array)
            if page_version.content_checksum is not None and checksum != page_version.content_checksum:
                raise DataCorruption(
                    f"payload checksum does not match PageVersion {page_version.page_version_id}"
                )

        array.setflags(write=False)
        replica = Replica(
            replica_id=f"replica-{uuid4().hex}",
            page_version_id=page_version.page_version_id,
            tier="HOST",
            allocation_id=f"host-allocation-{uuid4().hex}",
            byte_offset=0,
            byte_length=int(array.nbytes),
        )
        self._arrays[replica.replica_id] = array
        self.catalog.add(replica)
        self._record_resource_event(
            "allocate",
            resource_id=replica.allocation_id,
            resource_tier="host",
            page_id=page_version.page_version_id,
            bytes=replica.byte_length,
            metadata={"replica_id": replica.replica_id},
        )
        return replica

    def read_page(
        self,
        replica_id: str,
        expected_checksum: Optional[str] = None,
        *,
        verification: Optional["VerificationCache"] = None,
        page_version_id: Optional[str] = None,
    ) -> np.ndarray:
        replica = self.catalog.get(replica_id)
        if replica.validity != "VALID":
            raise DataCorruption(f"replica {replica_id} is {replica.validity}")
        try:
            array = self._arrays[replica_id]
        except KeyError as exc:
            raise DataCorruption(f"replica {replica_id} has no Host allocation") from exc

        already_verified = (
            verification is not None
            and page_version_id is not None
            and verification.is_verified(page_version_id)
        )
        if not already_verified:
            actual = content_checksum(array)
            if expected_checksum is not None and actual != expected_checksum:
                self.catalog.set_validity(replica_id, "INVALID")
                raise DataCorruption(f"checksum mismatch for replica {replica_id}")
            if verification is not None and page_version_id is not None:
                verification.mark_verified(page_version_id)
        return np.array(array, copy=True, order="C")

    def read_host_region(
        self,
        replica_id: str,
        region: Region,
        expected_checksum: Optional[str] = None,
    ) -> np.ndarray:
        array = self.read_page(replica_id, expected_checksum=expected_checksum)
        if region.rank != array.ndim:
            raise ValueError("region rank does not match stored Page rank")
        region.validate_within(tuple(array.shape))
        slices = tuple(slice(start, stop) for start, stop in zip(region.starts, region.stops))
        return np.array(array[slices], copy=True, order="C")

    def invalidate_replica(self, replica_id: str) -> None:
        self.catalog.set_validity(replica_id, "INVALID")

    def release_replica(self, replica_id: str) -> None:
        replica = self.catalog.get(replica_id)
        array = self._arrays.pop(replica_id, None)
        self.catalog.set_validity(replica_id, "RELEASED")
        if array is not None:
            self._record_resource_event(
                "release", resource_id=replica.allocation_id, resource_tier="host",
                page_id=replica.page_version_id, bytes=replica.byte_length,
                metadata={"replica_id": replica.replica_id},
            )

    def discard_replica(self, replica_id: str) -> None:
        replica = next(
            (item for item in self.catalog.all() if item.replica_id == replica_id),
            None,
        )
        array = self._arrays.pop(replica_id, None)
        self.catalog.remove(replica_id)
        if array is not None:
            self._record_resource_event(
                "release", resource_id=replica.allocation_id, resource_tier="host",
                page_id=replica.page_version_id, bytes=replica.byte_length,
                metadata={"replica_id": replica.replica_id, "discarded": True},
            )

    def discard_page_version(self, page_version_id: str) -> None:
        for replica in tuple(self.catalog.all()):
            if replica.page_version_id == page_version_id:
                self.discard_replica(replica.replica_id)

    def release_page_version(self, page_version_id: str) -> None:
        for replica in tuple(self.catalog.all()):
            if replica.page_version_id == page_version_id:
                self.release_replica(replica.replica_id)

    @property
    def used_bytes(self) -> int:
        return sum(int(array.nbytes) for array in self._arrays.values())

    @property
    def allocation_count(self) -> int:
        return len(self._arrays)

    def clear(self) -> None:
        for replica in tuple(self.catalog.all()):
            if replica.replica_id in self._arrays:
                self._record_resource_event(
                    "release", resource_id=replica.allocation_id, resource_tier="host",
                    page_id=replica.page_version_id, bytes=replica.byte_length,
                    metadata={"replica_id": replica.replica_id, "cleared": True},
                )
            self._arrays.pop(replica.replica_id, None)
            self.catalog.remove(replica.replica_id)
