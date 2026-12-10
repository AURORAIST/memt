# Host 驻留缓存：按字节预算的 LRU、驱逐与租户配额。

from __future__ import annotations

from collections import OrderedDict
from threading import RLock
from typing import Optional

import numpy as np

from ...core.metadata import PageVersion
from ...errors import DataUnavailable
from .host import HostStore
from .replicas import Replica


class PageCache:
    """Byte-bounded LRU residency manager for HostStore allocations."""

    def __init__(
        self,
        host_store: HostStore,
        capacity_bytes: int | None,
        pin_checker=None,
        begin_eviction=None,
        end_eviction=None,
    ):
        if capacity_bytes is not None:
            if not isinstance(capacity_bytes, int) or isinstance(capacity_bytes, bool):
                raise ValueError("working_set_bytes must be a non-negative integer or None")
            if capacity_bytes < 0:
                raise ValueError("working_set_bytes must be non-negative")
        self.host_store = host_store
        self.capacity_bytes = capacity_bytes
        self._resident: OrderedDict[str, str] = OrderedDict()
        self._resident_bytes = 0
        self._tenant_limits = None
        self._tenant_for_page = None
        self._backing_authority = None
        self._backing_tickets = {}
        self.peak_bytes = 0
        self.hit_count = 0
        self.miss_count = 0
        self.eviction_count = 0
        self._lock = RLock()
        self._pin_checker = pin_checker or (lambda _page_version_id: False)
        self._begin_eviction = begin_eviction or (
            lambda page_version_id: not self._pin_checker(page_version_id)
        )
        self._end_eviction = end_eviction or (lambda _page_version_id: None)

    def configure_tenants(self, limits, tenant_for_page, *, authority=None):
        with self._lock:
            if self._tenant_limits is not None or self._resident:
                raise ValueError("tenant cache requires a pristine cache")
            self._tenant_limits = dict(limits)
            self._tenant_for_page = tenant_for_page
            self._backing_authority = authority

    def _return_host_backing(self, replica_id):
        ticket = self._backing_tickets.get(replica_id)
        if ticket is not None:
            self._backing_authority.return_backing(ticket)
            del self._backing_tickets[replica_id]

    def clear_backing(self):
        with self._lock:
            for replica_id in tuple(self._backing_tickets):
                self._return_host_backing(replica_id)

    def tenant_usage(self):
        with self._lock:
            if self._tenant_limits is None:
                return None
            usage = {tenant: dict(used_bytes=0, limit_bytes=limit)
                     for tenant, limit in self._tenant_limits.items()}
            for page_id, replica_id in self._resident.items():
                tenant = self._tenant_for_page(page_id)
                if tenant not in usage:
                    raise RuntimeError("resident Host page has no backing tenant")
                usage[tenant]["used_bytes"] += self.host_store.catalog.get(replica_id).byte_length
            return usage

    def set_pin_checker(
        self, pin_checker, begin_eviction=None, end_eviction=None
    ) -> None:
        self._pin_checker = pin_checker or (lambda _page_version_id: False)
        self._begin_eviction = begin_eviction or (
            lambda page_version_id: not self._pin_checker(page_version_id)
        )
        self._end_eviction = end_eviction or (lambda _page_version_id: None)

    def _evict_one(self) -> bool:
        victim_page_version_id = None
        victim_replica_id = None
        for page_version_id, replica_id in self._resident.items():
            if self._begin_eviction(page_version_id):
                victim_page_version_id = page_version_id
                victim_replica_id = replica_id
                break
        if victim_replica_id is None:
            return False
        try:
            self._resident.pop(victim_page_version_id)
            replica = self.host_store.catalog.get(victim_replica_id)
            self._resident_bytes -= replica.byte_length
            self.host_store.discard_replica(victim_replica_id)
            self._return_host_backing(victim_replica_id)
            self.eviction_count += 1
            return True
        finally:
            self._end_eviction(victim_page_version_id)

    def insert(self, page_version: PageVersion, payload, *, trusted: bool = False) -> Optional[Replica]:
        """Admit a Page into the Host cache.

        ``trusted=True`` means the caller already verified this payload against
        the PageVersion checksum (for example, the read path just decoded and
        verified the backing replica), so the cache skips a second full hash.
        """
        array = np.asarray(payload, dtype=np.dtype(page_version.dtype))
        size = int(array.nbytes)
        if self.capacity_bytes == 0:
            return None
        if self.capacity_bytes is not None and size > self.capacity_bytes:
            return None

        with self._lock:
            existing = self._resident.get(page_version.page_version_id)
            if existing is not None:
                replica = self.host_store.catalog.get(existing)
                if replica.validity == "VALID":
                    self._resident.move_to_end(page_version.page_version_id)
                    return replica
                self._resident.pop(page_version.page_version_id, None)
                self._resident_bytes -= replica.byte_length
                self.host_store.discard_replica(existing)
                self._return_host_backing(existing)

            if self._tenant_limits is not None:
                tenant = self._tenant_for_page(page_version.page_version_id)
                if tenant not in self._tenant_limits:
                    raise ValueError("registered Host backing tenant required")
                row = self.tenant_usage()[tenant]
                if row["used_bytes"] + size > row["limit_bytes"]:
                    # Cache fills are optional. The authoritative SSD copy
                    # remains readable; do not evict another tenant to admit.
                    return None

            if self.capacity_bytes is not None:
                while self._resident and self._resident_bytes + size > self.capacity_bytes:
                    if not self._evict_one():
                        # All resident Pages are pinned. Keep this read uncached.
                        return None

            ticket = None
            if self._backing_authority is not None and size:
                ticket = self._backing_authority.admit_backing(tenant, "host", size)
                if ticket is None:
                    return None
            try:
                replica = (
                    self.host_store._create_host_replica(page_version, array, verify=False)
                    if trusted
                    else self.host_store.create_host_replica(page_version, array)
                )
            except BaseException:
                if ticket is not None:
                    # Uncertain allocation remains charged, block future admissions.
                    self._backing_authority.freeze_backing()
                raise
            if ticket is not None:
                self._backing_tickets[replica.replica_id] = ticket
            self._resident[page_version.page_version_id] = replica.replica_id
            self._resident_bytes += replica.byte_length
            self.peak_bytes = max(self.peak_bytes, self._resident_bytes)
            return replica

    def contains_valid(self, page_version_id: str) -> bool:
        """Advisory membership only; do not touch LRU, pins, or read counters.

        The subsequent read must still validate checksum and identity, and
        can miss if residency changes after this observation.
        """
        with self._lock:
            replica_id = self._resident.get(page_version_id)
            if replica_id is None:
                return False
            try:
                replica = self.host_store.catalog.get(replica_id)
            except KeyError:
                return False
            return replica.validity == "VALID"

    def read_if_resident(self, page_version: PageVersion, *, verification=None):
        """Copy a resident Page while holding the cache lock against concurrent eviction."""
        page_version_id = page_version.page_version_id
        with self._lock:
            replica_id = self._resident.get(page_version_id)
            if replica_id is not None:
                replica = self.host_store.catalog.get(replica_id)
                self._resident.move_to_end(page_version_id)
                self.hit_count += 1
                if replica.validity != "VALID":
                    raise DataUnavailable(
                        f"no valid Host replica for PageVersion {page_version_id}"
                    )
                return self.host_store.read_page(
                    replica_id,
                    expected_checksum=page_version.content_checksum,
                    verification=verification,
                    page_version_id=page_version_id,
                )

            # Only replicas admitted by this cache are served. A Host replica
            # created through HostStore directly is not tracked here and must
            # not bypass the cache budget or the eviction invariant.
            self.miss_count += 1
            return None

    def release_page_version(self, page_version_id: str) -> None:
        with self._lock:
            if self._pin_checker(page_version_id):
                raise RuntimeError(f"PageVersion {page_version_id} is pinned")
            replica_id = self._resident.pop(page_version_id, None)
            if replica_id is not None:
                replica = self.host_store.catalog.get(replica_id)
                self._resident_bytes -= replica.byte_length
                self.host_store.release_replica(replica_id)
                self._return_host_backing(replica_id)
            else:
                self.host_store.release_page_version(page_version_id)

    def discard_page_version(self, page_version_id: str, *, force=False) -> None:
        with self._lock:
            if not force and self._pin_checker(page_version_id):
                raise RuntimeError(f"PageVersion {page_version_id} is pinned")
            replica_id = self._resident.pop(page_version_id, None)
            if replica_id is not None:
                replica = self.host_store.catalog.get(replica_id)
                self._resident_bytes -= replica.byte_length
                self.host_store.discard_replica(replica_id)
                self._return_host_backing(replica_id)
            else:
                self.host_store.discard_page_version(page_version_id)

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._resident_bytes

    @property
    def resident_page_count(self) -> int:
        with self._lock:
            return len(self._resident)
