# 副本目录与校验缓存：按不可变 PageVersion 身份索引物理副本。

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Dict, Optional

from ...errors import ReplicaNotFound


@dataclass(frozen=True)
class Replica:
    replica_id: str
    page_version_id: str
    tier: str
    allocation_id: str
    byte_offset: int
    byte_length: int
    validity: str = "VALID"


class ReplicaCatalog:
    """Indexes physical replicas by immutable logical PageVersion identity."""

    def __init__(self):
        self._replicas: Dict[str, Replica] = {}
        self._by_page = {}

    def add(self, replica: Replica) -> None:
        if replica.replica_id in self._replicas:
            raise ValueError(f"duplicate replica id: {replica.replica_id}")
        self._replicas[replica.replica_id] = replica
        self._by_page.setdefault(replica.page_version_id, {})[replica.replica_id] = None

    def get(self, replica_id: str) -> Replica:
        try:
            return self._replicas[replica_id]
        except KeyError as exc:
            raise ReplicaNotFound(replica_id) from exc

    def find_valid_host_replica(self, page_version_id: str) -> Optional[Replica]:
        return self._find_valid(page_version_id, "HOST")

    def find_valid_disk_replica(self, page_version_id: str) -> Optional[Replica]:
        return self._find_valid(page_version_id, "SSD")

    def _find_valid(self, page_version_id, tier):
        for replica in self.for_page(page_version_id):
            if replica.tier == tier and replica.validity == "VALID":
                return replica
        return None

    def for_page(self, page_version_id):
        return tuple(self._replicas[key] for key in self._by_page.get(page_version_id, ()))

    def set_validity(self, replica_id: str, validity: str) -> Replica:
        if validity not in {"VALID", "INVALID", "RELEASED"}:
            raise ValueError(f"unsupported replica validity: {validity}")
        current = self.get(replica_id)
        updated = Replica(
            replica_id=current.replica_id,
            page_version_id=current.page_version_id,
            tier=current.tier,
            allocation_id=current.allocation_id,
            byte_offset=current.byte_offset,
            byte_length=current.byte_length,
            validity=validity,
        )
        self._replicas[replica_id] = updated
        return updated

    def remove(self, replica_id: str) -> None:
        replica = self._replicas.pop(replica_id, None)
        if replica is not None:
            ids = self._by_page[replica.page_version_id]
            del ids[replica_id]
            if not ids:
                del self._by_page[replica.page_version_id]

    def all(self):
        return tuple(self._replicas.values())

    def count_valid(self) -> int:
        return sum(replica.validity == "VALID" for replica in self._replicas.values())


class VerificationCache:
    """Bounded set of PageVersion ids whose payload checksum was verified.

    Published PageVersions are immutable (invariant I-01), so a verified
    checksum stays valid for the lifetime of the version. The cache is purely
    an optimisation: a miss only costs one recomputation.
    """

    def __init__(self, capacity: int = 4096):
        self.capacity = max(0, int(capacity))
        self._entries = OrderedDict()
        self._lock = RLock()
        self.verified_count = 0
        self.skipped_count = 0

    def is_verified(self, page_version_id: str, token=None) -> bool:
        if self.capacity == 0:
            return False
        with self._lock:
            if page_version_id in self._entries:
                stored = self._entries[page_version_id]
                if (
                    token is not None
                    and stored is not True
                    and stored != token
                ):
                    # The backing file changed since it was verified.
                    self._entries.pop(page_version_id, None)
                    return False
                self._entries.move_to_end(page_version_id)
                self.skipped_count += 1
                return True
            return False

    def mark_verified(self, page_version_id: str, token=None) -> None:
        self.verified_count += 1
        if self.capacity == 0:
            return
        with self._lock:
            self._entries[page_version_id] = True if token is None else token
            self._entries.move_to_end(page_version_id)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)

    def invalidate(self, page_version_id: str) -> None:
        with self._lock:
            self._entries.pop(page_version_id, None)

    def stats(self) -> tuple[int, int, int]:
        with self._lock:
            return self.verified_count, self.skipped_count, len(self._entries)
