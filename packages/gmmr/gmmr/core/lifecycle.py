from __future__ import annotations

from dataclasses import dataclass, field
from threading import Condition, RLock
from typing import Callable, Dict, Optional
from uuid import uuid4


@dataclass
class _PageRecord:
    state: str = "LIVE"
    leases: Dict[str, str] = field(default_factory=dict)
    pending_count: int = 0
    evicting: bool = False
    reclaim_callback: Optional[Callable[[], None]] = None


class PageLease:
    """A physical-use lease that prevents eviction and reclamation of a PageVersion."""

    def __init__(
        self,
        page_version_id: str,
        lease_id: str,
        owner: str,
        page_version,
        release_callback,
        read_callback,
    ):
        self.page_version_id = page_version_id
        self.lease_id = lease_id
        self.owner = owner
        self.page_version = page_version
        self._release_callback = release_callback
        self._read_callback = read_callback
        self.closed = False

    def read(self):
        if self.closed:
            raise RuntimeError("PageLease is closed")
        return self._read_callback(self.page_version)

    def close(self) -> None:
        if not self.closed:
            try:
                self._release_callback(self.page_version_id, self.lease_id)
            finally:
                # The lease reference is removed before a deferred reclaim callback
                # runs, so even a failed physical cleanup must not retain the lease.
                self.closed = True

    def __enter__(self):
        if self.closed:
            raise RuntimeError("cannot enter a closed PageLease")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __repr__(self):
        return (
            f"PageLease(page_version_id={self.page_version_id!r}, "
            f"owner={self.owner!r}, closed={self.closed})"
        )


class PageLifecycleManager:
    """Separates logical reachability, pending publication, and physical use."""

    def __init__(self):
        self._records: Dict[str, _PageRecord] = {}
        self._lock = RLock()
        self._condition = Condition(self._lock)
        self._total_reclaimed = 0
        self._total_deferred = 0

    def register_page_version(self, page_version_id: str, *, pending=False) -> None:
        if not page_version_id:
            raise ValueError("page_version_id must be non-empty")
        with self._lock:
            record = self._records.get(page_version_id)
            if record is None:
                record = _PageRecord()
                self._records[page_version_id] = record
            elif record.state != "LIVE":
                if pending:
                    raise RuntimeError(
                        f"cannot add a pending reference to PageVersion {page_version_id} "
                        f"in state {record.state}"
                    )
                return
            if pending:
                record.pending_count += 1

    def protect_pending(self, page_version_id: str) -> None:
        with self._lock:
            record = self._records.get(page_version_id)
            if record is None or record.state != "LIVE":
                raise RuntimeError(f"PageVersion {page_version_id} is not live")
            record.pending_count += 1

    def release_pending(self, page_version_id: str) -> None:
        callback = None
        with self._lock:
            record = self._records.get(page_version_id)
            if record is None or record.pending_count <= 0:
                raise RuntimeError(
                    f"PageVersion {page_version_id} has no pending-publication reference"
                )
            record.pending_count -= 1
            callback = self._claim_reclamation_locked(record)
        if callback is not None:
            self._run_reclamation(page_version_id, callback)

    def forget_unpublished(self, page_version_id: str) -> None:
        """Forget a failed, never-published PageVersion after its storage is removed."""
        with self._lock:
            record = self._records.get(page_version_id)
            if record is None:
                return
            if record.leases:
                raise RuntimeError("cannot forget a PageVersion with active leases")
            if record.pending_count:
                record.pending_count = 0
            if record.state == "RETIRING":
                raise RuntimeError("cannot forget a PageVersion already being reclaimed")
            self._records.pop(page_version_id, None)

    def acquire(self, page_version, *, owner="anonymous", read_callback=None) -> PageLease:
        page_version_id = page_version.page_version_id
        with self._lock:
            record = self._records.get(page_version_id)
            if record is None:
                raise RuntimeError(
                    f"PageVersion {page_version_id} is not registered with the lifecycle manager"
                )
            while record.evicting:
                self._condition.wait()
            if record.state != "LIVE":
                raise RuntimeError(
                    f"PageVersion {page_version_id} is not leasable (state={record.state})"
                )
            lease_id = f"page-lease-{uuid4().hex}"
            record.leases[lease_id] = str(owner)
        return PageLease(
            page_version_id=page_version_id,
            lease_id=lease_id,
            owner=str(owner),
            page_version=page_version,
            release_callback=self.release,
            read_callback=read_callback or (lambda _page: None),
        )

    def release(self, page_version_id: str, lease_id: str) -> None:
        callback = None
        with self._lock:
            record = self._records.get(page_version_id)
            if record is None:
                return
            if lease_id not in record.leases:
                return
            del record.leases[lease_id]
            callback = self._claim_reclamation_locked(record)
        if callback is not None:
            self._run_reclamation(page_version_id, callback)

    def is_pinned(self, page_version_id: str) -> bool:
        with self._lock:
            record = self._records.get(page_version_id)
            return bool(record and record.leases)

    def begin_eviction(self, page_version_id: str) -> bool:
        """Atomically reserve an unpinned PageVersion for cache eviction."""
        with self._condition:
            record = self._records.get(page_version_id)
            if record is None:
                return True
            if record.state != "LIVE" or record.leases or record.evicting:
                return False
            record.evicting = True
            return True

    def end_eviction(self, page_version_id: str) -> None:
        with self._condition:
            record = self._records.get(page_version_id)
            if record is not None:
                record.evicting = False
            self._condition.notify_all()

    def pending_page_version_ids(self):
        with self._lock:
            return frozenset(
                page_version_id
                for page_version_id, record in self._records.items()
                if record.pending_count > 0
            )

    def retire_page_version(self, page_version_id: str, reclaim_callback) -> str:
        """Stop new leases; reclaim now or defer until the final lease closes."""
        callback = None
        with self._lock:
            record = self._records.get(page_version_id)
            if record is None:
                record = _PageRecord()
                self._records[page_version_id] = record
            if record.pending_count:
                return "PENDING"
            if record.state == "RECLAIMED":
                return "RECLAIMED"
            if record.state == "LIVE":
                record.state = "RETIRING"
                record.reclaim_callback = reclaim_callback
            elif record.reclaim_callback is None:
                record.reclaim_callback = reclaim_callback

            callback = self._claim_reclamation_locked(record)
            if callback is None:
                self._total_deferred += 1
                return "DEFERRED"

        self._run_reclamation(page_version_id, callback)
        return "RECLAIMED"

    def _claim_reclamation_locked(self, record):
        if (
            record.state == "RETIRING"
            and not record.leases
            and record.pending_count == 0
            and record.reclaim_callback is not None
        ):
            callback = record.reclaim_callback
            record.state = "RECLAIMING"
            return callback
        return None

    def _run_reclamation(self, page_version_id: str, callback) -> None:
        try:
            callback()
        except Exception:
            with self._lock:
                record = self._records.get(page_version_id)
                if record is not None and record.state == "RECLAIMING":
                    record.state = "RETIRING"
            raise
        else:
            with self._lock:
                record = self._records.get(page_version_id)
                if record is not None and record.state == "RECLAIMING":
                    self._records.pop(page_version_id, None)
                    self._total_reclaimed += 1

    def retry_deferred_reclamation(self) -> int:
        ready = []
        with self._lock:
            for page_version_id, record in self._records.items():
                callback = self._claim_reclamation_locked(record)
                if callback is not None:
                    ready.append((page_version_id, callback))
        reclaimed = 0
        for page_version_id, callback in ready:
            self._run_reclamation(page_version_id, callback)
            reclaimed += 1
        return reclaimed

    def state(self, page_version_id: str) -> str:
        with self._lock:
            record = self._records.get(page_version_id)
            return "UNREGISTERED" if record is None else record.state

    @property
    def active_lease_count(self) -> int:
        with self._lock:
            return sum(len(record.leases) for record in self._records.values())

    @property
    def pending_page_count(self) -> int:
        with self._lock:
            return sum(record.pending_count > 0 for record in self._records.values())

    @property
    def retiring_page_count(self) -> int:
        with self._lock:
            return sum(
                record.state in ("RETIRING", "RECLAIMING")
                for record in self._records.values()
            )

    @property
    def total_reclaimed(self) -> int:
        with self._lock:
            return self._total_reclaimed

    @property
    def total_deferred(self) -> int:
        with self._lock:
            return self._total_deferred
