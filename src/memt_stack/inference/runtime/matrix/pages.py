"""Bounded tensor pages reusing the existing slab allocator and slot guards."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock

import torch

from memt_stack.inference.runtime.state.page_pool import PagePool


@dataclass(frozen=True, slots=True)
class PageRef:
    page_id: int
    owner: object = field(repr=False)


@dataclass(slots=True)
class _Record:
    shape: tuple
    lease: object
    references: int = 1
    sealed: bool = False
    revision: int = 0


class PageManager:
    def __init__(
        self,
        capacities,
        *,
        max_bytes,
        device="cpu",
        scratch_bytes=0,
        pools=None,
        ledger=None,
        host_budget_bytes=None,
        window_bytes=0,
        buffers=1,
    ):
        if not capacities or any(
            len(shape) != 2
            or any(type(n) is not int or n < 1 for n in shape)
            or type(count) is not int
            or count < 1
            for shape, count in capacities.items()
        ):
            raise ValueError("Page pools require positive 2D shapes and capacities")
        if type(scratch_bytes) is not int or scratch_bytes < 0:
            raise ValueError("Scratch budget must be nonnegative")
        required = (
            sum(pool.nbytes for pool in pools.values())
            if pools is not None
            else sum(
                count * (((shape[0] * shape[1] * 4 + 255) // 256) * 256 + 8)
                for shape, count in capacities.items()
            )
        )
        self.host_backed = (
            bool(pools)
            and torch.device(device).type == "cuda"
            and all(pool.device.type == "cpu" for pool in pools.values())
        )
        resident = 0 if self.host_backed else required
        from memt_stack.inference.runtime.matrix.page_table import metadata_budget_bytes

        self.metadata_budget_bytes = (
            metadata_budget_bytes(sum(capacities.values())) if self.host_backed else 0
        )
        if self.host_backed and (
            host_budget_bytes is None
            or required + self.metadata_budget_bytes + 2 * buffers * window_bytes
            > host_budget_bytes
        ):
            raise MemoryError("Host pages exceed the declared pageable Host budget")
        if (
            type(max_bytes) is not int
            or resident + scratch_bytes + buffers * window_bytes > max_bytes
        ):
            raise MemoryError(
                "Physical pools and scratch exceed the declared byte budget"
            )
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if pools is not None and set(pools) != set(capacities):
            raise ValueError("Reused pools must match the declared geometries")
        self.pools = (
            {
                tuple(shape): PagePool(shape, count, self.device)
                for shape, count in capacities.items()
            }
            if pools is None
            else dict(pools)
        )
        self.max_bytes, self.scratch_capacity = max_bytes, scratch_bytes
        self.identity, self._next = object(), 0
        self.records = {}
        self._lock = RLock()
        self._pending = []
        self._scratch_quarantine = []
        self.cleanup_errors = {}
        self.counters = dict(copied_bytes=0, written_bytes=0, h2d_bytes=0, d2h_bytes=0)
        self.scratch_live = self.scratch_peak = 0
        self._ledger = ledger
        self.replicas = None
        if self.host_backed:
            from memt_stack.inference.runtime.matrix.replicas import PageReplicaManager

            self.replicas = PageReplicaManager(
                self, window_bytes, buffers=buffers, device=self.device
            )

    def _attr(self, attribution):
        return attribution if attribution is not None else (None, None)

    def _record_reservation(self, ref, attribution):
        if self._ledger is None:
            return
        object_id, request_id = self._attr(attribution)
        self._ledger.record_reservation(
            object_id,
            request_id,
            ref,
            "host" if self.host_backed else "hbm",
            self.nbytes_of(ref),
        )

    def _release_reservation(self, ref, attribution):
        if self._ledger is None:
            return
        object_id, request_id = self._attr(attribution)
        self._ledger.release_reservation(object_id, request_id, ref)

    @property
    def nbytes(self):
        if self.host_backed:
            return self.replicas.nbytes
        return sum(pool.nbytes for pool in self.pools.values())

    @property
    def host_nbytes(self):
        return (
            sum(pool.nbytes for pool in self.pools.values()) if self.host_backed else 0
        )

    def nbytes_of(self, ref):
        """Byte size of a live page (FP32), for window budgets and ledgers."""
        record = self._record(ref)
        return record.shape[0] * record.shape[1] * 4

    def _record(self, ref):
        """Live record of a ref; membership is the authority on page liveness."""
        if not isinstance(ref, PageRef) or ref.owner is not self.identity:
            raise ValueError("Unknown or released page reference")
        record = self.records.get(ref)
        if record is None:
            raise ValueError("Unknown or released page reference")
        if record.references < 1:
            raise RuntimeError("Page is retained only for unfinished cleanup")
        return record

    def fence(self):
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def allocate(self, shape, *, zero=True):
        return self.allocate_many(shape, 1, zero=zero)[0]

    def allocate_many(self, shape, count, *, zero=True):
        """Reserve a batch of identical pages through one validated pass."""
        if type(count) is not int or count < 1:
            raise ValueError("Batch allocation requires a positive count")
        shape = tuple(shape)
        with self._lock:
            pool = self.pools.get(shape)
            if pool is None:
                raise ValueError("No declared pool for this tile geometry")
            refs, leases = [], []
            try:
                leases = pool.take_many(count)
                next_id, records = self._next, self.records
                for lease in leases:
                    ref = PageRef(next_id, self.identity)
                    next_id += 1
                    records[ref] = _Record(shape, lease)
                    refs.append(ref)
                self._next = next_id
                if zero:
                    views = pool.views
                    for lease in leases:
                        views[lease.physical.slot_id].zero_()
            except BaseException:
                for ref in refs:
                    self.release(ref)
                raise
            return refs

    def retain(self, ref):
        with self._lock:
            self._record(ref).references += 1

    def retain_many(self, refs, *, seal=False):
        """Retain and optionally seal a batch of published pages at once."""
        with self._lock:
            retained = []
            try:
                for ref in refs:
                    record = self._record(ref)
                    record.references += 1
                    if seal:
                        record.sealed = True
                    retained.append((ref, record))
            except BaseException:
                expired = []
                for ref, record in retained:
                    self._expire(ref, record, expired)
                self._release_expired(expired, fence=False)
                raise

    def seal(self, ref):
        with self._lock:
            self._record(ref).sealed = True

    def release(self, ref, *, fence=True):
        with self._lock:
            record = self._record(ref)
            record.references -= 1
            if not record.references:
                # A guarded page cannot be reclaimed; avoid a pointless drain.
                try:
                    pool = self.pools[record.shape]
                    pool.slots.check_access(record.lease.physical.slot_id)
                    if fence:
                        self.fence()
                    pool.reclaim(record.lease)
                except Exception as error:
                    self.cleanup_errors[ref] = str(error)
                else:
                    del self.records[ref]

    def release_many(self, refs, *, fence=True):
        """Drop one reference per page and reclaim them after a single drain."""
        with self._lock:
            expired = []
            for ref in refs:
                self._expire(ref, self._record(ref), expired)
            self._release_expired(expired, fence=fence)

    def _expire(self, ref, record, expired, pool=None):
        record.references -= 1
        if record.references:
            return
        # A guarded page cannot be reclaimed; avoid a pointless drain.
        pool = self.pools[record.shape] if pool is None else pool
        try:
            pool.slots.check_access(record.lease.physical.slot_id)
        except Exception as error:
            self.cleanup_errors[ref] = str(error)
        else:
            expired.append((ref, record, pool))

    def _release_expired(self, expired, *, fence):
        if not expired:
            return
        if fence:
            try:
                self.fence()
            except Exception as error:
                for ref, _, _ in expired:
                    self.cleanup_errors[ref] = str(error)
                return
        groups = {}
        for ref, record, pool in expired:
            # A transfer may have started while the drain was in flight.
            try:
                pool.slots.check_access(record.lease.physical.slot_id)
            except Exception as error:
                self.cleanup_errors[ref] = str(error)
                continue
            group = groups.get(pool)
            if group is None:
                groups[pool] = group = []
            group.append((ref, record))
        for pool, items in groups.items():
            try:
                pool.reclaim_many([record.lease for _, record in items])
            except Exception as error:
                for ref, _ in items:
                    self.cleanup_errors[ref] = str(error)
            else:
                records = self.records
                for ref, _ in items:
                    del records[ref]

    def lease(self, ref):
        """Expose the guarded physical lease for an existing resource backend."""
        return self._record(ref).lease

    def leases(self, refs):
        """Validate a batch of refs and expose their physical leases."""
        with self._lock:
            return [self._record(ref).lease for ref in refs]

    def _view(self, ref, *, write=False, owner=None):
        record = self._record(ref)
        pool = self.pools[record.shape]
        slot = record.lease.physical.slot_id
        if write:
            if record.sealed or record.references != 1:
                raise RuntimeError("Only an exclusive unpublished page may be written")
            pool.slots.validate_access(record.lease.physical, owner=owner)
        else:
            pool.slots.validate_read(record.lease.physical, owner=owner)
        return pool.views[slot]

    def copy(self, source, target, rows, columns, *, owner=None, attribution=None):
        with self._lock:
            read = self._view(source, owner=owner)
            write = self._view(target, write=True, owner=owner)
            write[:rows, :columns].copy_(read[:rows, :columns])
            self._record(target).revision += 1
            count = rows * columns * 4
            self.counters["copied_bytes"] += count
            if self._ledger is not None:
                object_id, request_id = self._attr(attribution)
                self._ledger.record_copy(object_id, request_id, count)

    def write(self, ref, row, column, value, *, owner=None, attribution=None):
        with self._lock:
            target = self._view(ref, write=True, owner=owner)
            if value.ndim != 2 or value.dtype != torch.float32:
                raise ValueError("Page writes require FP32 matrices")
            target[row : row + value.shape[0], column : column + value.shape[1]].copy_(
                value
            )
            self._record(ref).revision += 1
            count = value.numel() * 4
            self.counters["written_bytes"] += count
            if self._ledger is not None:
                object_id, request_id = self._attr(attribution)
                self._ledger.record_generate(object_id, request_id, count)
                if value.device.type == "cpu" and target.is_cuda:
                    self.counters["h2d_bytes"] += count
                    self._ledger.record_transfer(object_id, request_id, "h2d", count)

    def read_into(self, ref, source_slices, output, *, owner=None, attribution=None):
        with self._lock:
            source = self._view(ref, owner=owner)[source_slices]
            output.copy_(source)
            if source.is_cuda and output.device.type == "cpu":
                count = output.numel() * 4
                self.counters["d2h_bytes"] += count
                if self._ledger is not None:
                    object_id, request_id = self._attr(attribution)
                    self._ledger.record_transfer(object_id, request_id, "d2h", count)
            elif source.device.type == "cpu" and output.is_cuda:
                count = output.numel() * 4
                self.counters["h2d_bytes"] += count
                if self._ledger is not None:
                    self._ledger.record_transfer(*self._attr(attribution), "h2d", count)

    @contextmanager
    def pinned_addresses(self, refs, *, completion=None, attribution=None):
        """Pin a batch and expose its data pointers from one validated pass."""
        if self.host_backed:
            raise MemoryError(
                "Host-backed pages require a bounded TILED plan; FULL execution was not admitted"
            )
        owner = object()
        pinned, addresses = [], []
        try:
            self._pin(refs, owner, pinned, addresses, attribution)
            yield addresses
        finally:
            self._finish(pinned, owner, completion, attribution)

    def address_tensor(self, refs, *, out=None):
        """Read immutable pool metadata while the caller holds live page pins.

        Physical addresses already reside on the execution device. Reuse a
        strided view when possible; irregular layouts concatenate device views.
        No host address upload or persistent cache is needed. Page ownership and
        generations remain the responsibility of the caller's current pins.
        """
        with self._lock:
            if out is not None and (
                out.shape != (len(refs),)
                or out.dtype != torch.int64
                or out.device != self.device
            ):
                raise ValueError("Address output must match the resident metadata")
            records = [self._record(ref) for ref in refs]
            pools = [self.pools[record.shape] for record in records]
            slots = [record.lease.physical.slot_id for record in records]
            if not records:
                view = next(iter(self.pools.values())).addresses[:0]
            elif all(pool is pools[0] for pool in pools):
                stride = slots[1] - slots[0] if len(slots) > 1 else 1
                if stride >= 0 and all(
                    slot == slots[0] + i * stride for i, slot in enumerate(slots)
                ):
                    view = pools[0].addresses.as_strided(
                        (len(slots),), (stride,), slots[0]
                    )
                else:
                    view = None
            else:
                view = None
            if view is not None:
                if out is not None:
                    return out.copy_(view)
                return view.contiguous()
            parts = [
                pool.addresses.narrow(0, slot, 1)
                for pool, slot in zip(pools, slots, strict=True)
            ]
            return torch.cat(parts, out=out) if out is not None else torch.cat(parts)

    def _pin(self, refs, owner, pinned, addresses, attribution=None):
        with self._lock:
            for ref in dict.fromkeys(refs):
                record = self._record(ref)
                pool = self.pools[record.shape]
                physical = record.lease.physical
                pool.slots.pin(physical.slot_id, owner)
                record.references += 1
                self._record_reservation(ref, attribution)
                pinned.append(ref)
                if addresses is not None:
                    # The page is live and pinned above, so the view can be
                    # addressed directly instead of validating it again.
                    addresses.append(pool.views[physical.slot_id].data_ptr())

    def _finish(self, pinned, owner, completion, attribution=None):
        if completion is None:
            self.fence()
            self._unpin(pinned, owner, attribution)
        else:
            self._pending.append((tuple(pinned), owner, completion, attribution))
            self.poll()

    @contextmanager
    def scratch(self, shape, *, attribution=None):
        count = shape[0] * shape[1] * 4
        with self._lock:
            if self.scratch_live + count > self.scratch_capacity:
                raise MemoryError("Execution scratch budget exhausted")
            self.scratch_live += count
            self.scratch_peak = max(self.scratch_peak, self.scratch_live)
            if self._ledger is not None:
                object_id, request_id = self._attr(attribution)
                # Record the concurrent scratch high-water mark, not the single
                # allocation size: a TILED stage holds several read buffers at
                # once, so the window's true residency peak is the live sum.
                self._ledger.record_scratch_peak(
                    object_id, request_id, self.scratch_live
                )
        tensor = None
        try:
            tensor = torch.empty(shape, dtype=torch.float32, device=self.device)
            yield tensor
        finally:
            # Do not uncharge an allocation whose accesses cannot be confirmed.
            try:
                self.fence()
            except BaseException:
                self._scratch_quarantine.append((tensor, count, attribution))
                raise
            with self._lock:
                self.scratch_live -= count

    @contextmanager
    def use(self, refs, *, completion=None, attribution=None):
        """Retain execution/DMA sources until an optional completion is confirmed."""
        owner = object()
        pinned = []
        try:
            self._pin(refs, owner, pinned, None, attribution)
            yield
        finally:
            self._finish(pinned, owner, completion, attribution)

    def _unpin(self, refs, owner, attribution=None):
        with self._lock:
            expired = []
            for ref in refs:
                record = self._record(ref)
                pool = self.pools[record.shape]
                pool.slots.unpin(record.lease.physical.slot_id, owner)
                self._release_reservation(ref, attribution)
                self._expire(ref, record, expired, pool)
            self._release_expired(expired, fence=False)

    def poll(self):
        with self._lock:
            for item in tuple(self._pending):
                refs, owner, event, attribution = item
                if event.query():
                    self._unpin(refs, owner, attribution)
                    self._pending.remove(item)

    def collect(self):
        """Explicit recovery after a previously unconfirmed backend fence."""
        with self._lock:
            if self.replicas is not None:
                self.replicas.drain()
            self.fence()
            self.poll()
            for ref, record in tuple(self.records.items()):
                if record.references == 0:
                    try:
                        self.pools[record.shape].release(record.lease)
                    except Exception as error:
                        self.cleanup_errors[ref] = str(error)
                    else:
                        del self.records[ref]
                        self.cleanup_errors.pop(ref, None)
            for item in self._scratch_quarantine:
                self.scratch_live -= item[1]
            self._scratch_quarantine.clear()

    def quarantine_bytes(self):
        """Bytes whose accesses cannot be confirmed, keyed by object id.

        ``None`` groups pages that were never attributed to a logical object.
        These bytes stay resident until :meth:`collect` succeeds, so they are
        the real quarantine charge rather than a derived estimate.
        """
        with self._lock:
            result = {}
            for ref, record in self.records.items():
                if record.references == 0:
                    result[None] = (
                        result.get(None, 0) + record.shape[0] * record.shape[1] * 4
                    )
            for _tensor, count, attribution in self._scratch_quarantine:
                object_id = None if attribution is None else attribution[0]
                result[object_id] = result.get(object_id, 0) + count
            return result

    def metrics(self):
        return dict(
            self.counters,
            pool_bytes=self.nbytes,
            metadata_budget_bytes=self.metadata_budget_bytes,
            host_bytes=self.host_nbytes
            if self.host_backed
            else (self.nbytes if self.device.type == "cpu" else 0),
            gpu_bytes=self.nbytes if self.device.type == "cuda" else 0,
            scratch_live_bytes=self.scratch_live,
            scratch_peak_bytes=self.scratch_peak,
            pages_live=len(self.records),
            pages_free=sum(p.slots.free_slots for p in self.pools.values()),
            pending_uses=len(self._pending),
            quarantined_pages=sum(r.references == 0 for r in self.records.values()),
            replicas=None if self.replicas is None else self.replicas.metrics(),
        )
