# 事务候选副本的保留、失效、回收与发布后采纳。

from __future__ import annotations

from time import monotonic_ns
from uuid import uuid4

from ...errors import DeviceBufferLeased, DeviceBufferReleased, DevicePoolBusy
from ...storage.staging import StageReceipt
from ..pool import DeviceBuffer
from .records import (
    DeviceReplicaInfo,
    _BackedCandidate,
    _BackedCandidateKey,
    _DeviceReplica,
)


class CandidateMixin:
    """PageResidencyManager 的事务候选缓冲区管理。"""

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
            if (
                self._residency_authority is not None
                and not self._residency_authority.validate_candidate(key, buffer)
            ):
                return False
            # Reserve metadata before moving. Registry is inaccessible while
            # the lock is held. Failed physical validation leaves the caller owner.
            record = _BackedCandidate(key, buffer, receipt=receipt,
                                      successor_preferred=bool(successor_preferred),
                                      retained_at_ns=monotonic_ns())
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
                    retained_at = getattr(record, "retained_at_ns", 0)
                    if retained_at:
                        self._reclaimed_candidate_lifetime_ns += max(
                            0, monotonic_ns() - retained_at
                        )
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
                        errors.append(
                            f"candidate {key.coordinate} accounting adoption: {exc}"
                        )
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
                retained_at = getattr(record, "retained_at_ns", 0)
                if retained_at:
                    self._adopted_candidate_lifetime_ns += max(
                        0, monotonic_ns() - retained_at
                    )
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
