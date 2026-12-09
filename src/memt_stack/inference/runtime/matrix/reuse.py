"""Recycle the pages each publication replaces instead of reallocating them.

A decode step rewrites the same tiles of the same objects every time. With
plain copy-on-write that means taking a page from the shared pool and returning
a different page to it on every commit. This module keeps the replaced pages of
an object as a per-geometry recycle set, so a steady-state commit only swaps
pages between the published table and that set.

Nothing else observes a different page lifetime: a replaced page is kept only
when its version owns it exclusively (``references == 1``), so snapshots,
clones, transfers and the native page interface keep their existing semantics.
A recycled page is never published, hence never sealed, and becomes writable
again when a writer claims it.
"""

from contextlib import contextmanager

from memt_stack.inference.protocol import CapacityError
from memt_stack.inference.runtime.matrix.segments import SegmentManager
from memt_stack.inference.runtime.matrix.transactions import (
    TransactionManager,
    UpdateTransaction,
)


class _RecycleAllocator:
    """Front one object's candidate allocation with its recycle set."""

    def __init__(self, manager, object_id):
        self.manager, self.object_id = manager, object_id

    def allocate_many(self, shape, count, *, zero=True):
        """Hand out recycled pages first, then allocate what is still missing.

        Recycled candidates are unpublished copies, so they are returned
        uninitialized, exactly as ``zero=False`` allocates them.
        """
        pages = self.manager.pages
        claimed = self.manager.claim(self.object_id, shape, count)
        missing = count - len(claimed)
        if not missing:
            return claimed
        try:
            claimed.extend(pages.allocate_many(shape, missing, zero=zero))
        except CapacityError:
            # Recycle sets are only a cache; hand them back before failing.
            self.manager.restore(self.object_id, shape, claimed)
            self.manager.release_caches()
            return pages.allocate_many(shape, count, zero=zero)
        except BaseException:
            self.manager.restore(self.object_id, shape, claimed)
            raise
        return claimed

    def __getattr__(self, name):
        return getattr(self.manager.pages, name)


class ReusingTransaction(UpdateTransaction):
    """Publish like a plain transaction and file the replaced pages."""

    def _prepare(self):
        pages, self.pages = self.pages, _RecycleAllocator(self.segments, self.object_id)
        try:
            super()._prepare()
        finally:
            self.pages = pages

    def commit(self, *, fence=True):
        adopted = self.segments.adopt(self.base.table, self.owned)
        try:
            published = super().commit(fence=fence)
        except BaseException:
            self.segments.discard(adopted)
            raise
        self.segments.recycle(self.object_id, adopted)
        return published


class ReusingTransactionManager(TransactionManager):
    """Admit writers through transactions that recycle replaced pages."""

    @contextmanager
    def _update(self, object_id, base, target_base, plan, owner, request_id=None):
        transaction = ReusingTransaction(
            self.segments,
            object_id,
            base,
            plan,
            owner=owner,
            target_base=target_base,
            request_id=request_id,
        )
        try:
            yield transaction
        finally:
            transaction.close()


class ReusingSegmentManager(SegmentManager):
    """Segment manager that recycles the pages a publication replaces."""

    def __init__(self, pages, *, compatibility_policy=None, ledger=None):
        super().__init__(
            pages, compatibility_policy=compatibility_policy, ledger=ledger
        )
        self._recycled = {}

    def claim(self, object_id, shape, count):
        """Take up to ``count`` writable pages of one geometry for a writer."""
        claimed, stale = [], []
        with self._lock:
            held = self._recycled.get(object_id)
            available = None if held is None else held.get(shape)
            if not available:
                return claimed
            records = self.pages.records
            with self.pages._lock:
                while available and len(claimed) < count:
                    ref = available.pop()
                    record = records.get(ref)
                    if record is None:
                        continue
                    if record.references != 1:
                        # A newer version still refers to it; let the writer
                        # allocate instead of overwriting a live page.
                        stale.append(ref)
                        continue
                    # An unshared recycled page is a private candidate again.
                    record.sealed = False
                    claimed.append(ref)
        if stale:
            self.pages.release_many(stale)
        return claimed

    def adopt(self, table, keys):
        """Keep one reference to every page the next publication replaces."""
        adopted = []
        records = self.pages.records
        with self.pages._lock:
            for key in keys:
                ref = table.get(key)
                if ref is None:
                    continue
                record = records.get(ref)
                if record is None or record.references != 1:
                    continue
                # Publication releases the old root; this reference is what
                # keeps the replaced page alive as the object's next candidate.
                record.references = 2
                adopted.append((record.shape, ref))
        return adopted

    def recycle(self, object_id, adopted):
        """File adopted pages as the object's next candidates."""
        if not adopted:
            return
        with self._lock:
            held = self._recycled.get(object_id)
            if held is None:
                self._recycled[object_id] = held = {}
            for shape, ref in adopted:
                available = held.get(shape)
                if available is None:
                    held[shape] = available = []
                available.append(ref)

    def restore(self, object_id, shape, refs):
        """Put claimed pages back after an allocation that never happened."""
        if not refs:
            return
        with self._lock:
            held = self._recycled.get(object_id)
            if held is None:
                self._recycled[object_id] = held = {}
            available = held.get(shape)
            if available is None:
                held[shape] = available = []
            available.extend(refs)

    def release_caches(self):
        """Return every recycled page once the pool has no capacity left."""
        with self._lock:
            cached = [
                ref
                for held in self._recycled.values()
                for refs in held.values()
                for ref in refs
            ]
            self._recycled.clear()
        if cached:
            self.pages.release_many(cached)

    def create(self, object_id, contract, values=None):
        try:
            super().create(object_id, contract, values)
        except CapacityError:
            self.release_caches()
            super().create(object_id, contract, values)

    def discard(self, adopted):
        """Drop references taken for a publication that never happened."""
        if adopted:
            self.pages.release_many([ref for _, ref in adopted])

    def drop(self, object_id):
        with self._lock:
            recycled = self._recycled.pop(object_id, None)
            try:
                super().drop(object_id)
            finally:
                if recycled:
                    refs = [ref for refs in recycled.values() for ref in refs]
                    if refs:
                        self.pages.release_many(refs)

    def drop_many(self, object_ids):
        names = tuple(object_ids)
        with self._lock:
            super().drop_many(names)
            for name in names:
                recycled = self._recycled.pop(name, {})
                refs = [ref for group in recycled.values() for ref in group]
                if refs:
                    self.pages.release_many(refs, fence=False)
