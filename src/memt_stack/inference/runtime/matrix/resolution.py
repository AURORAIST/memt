"""Bounded, non-owning reuse of immutable snapshot coordinate resolution.

Only PageRefs are reused. The caller still pins and validates every reference
on every use, and retains it through that use's completion event.
"""

import sys
import weakref
from collections import OrderedDict
from threading import RLock

from memt_stack.inference.runtime.matrix.descriptor import TileKey
from memt_stack.inference.runtime.matrix.page_table import PageTable
from memt_stack.inference.runtime.matrix.pages import PageRef


def resolve_refs(table, keys):
    refs = []
    for key in keys:
        ref = table.get(key)
        if ref is None:
            raise ValueError(f"No page is mapped for tile {key}")
        refs.append(ref)
    return tuple(refs)


class PageResolutionCache:
    MAX_GROUPS = 128
    MAX_REFS = 4096
    MAX_BYTES = 256 << 10
    # Conservative allowance for the bounded OrderedDict and lock. Per-entry
    # overhead below includes its weak key, tuple, links and integer counters.
    BASE_BYTES = 16 << 10

    def __init__(self):
        self._lock = RLock()
        self._entries = OrderedDict()
        self.refs = 0
        self.estimated_bytes = self.BASE_BYTES
        self.hits = self.misses = self.evictions = self.bypasses = 0

    def _drop(self, key):
        _, refs, cost = self._entries.pop(key)
        self.refs -= len(refs)
        self.estimated_bytes -= cost

    def _prune(self):
        for key in tuple(self._entries):
            if key[0]() is None:
                self._drop(key)

    def resolve(self, table, keys):
        # Identity lookup avoids a value-equal malformed key (e.g. bool == int)
        # bypassing route validation. Held tuples prevent identity reuse.
        if type(table) is not PageTable or type(keys) is not tuple or not keys:
            with self._lock:
                self.bypasses += 1
            return resolve_refs(table, keys)
        if len(keys) > self.MAX_REFS:
            with self._lock:
                self.bypasses += 1
            return resolve_refs(table, keys)
        key = (weakref.ref(table), id(keys))
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return cached[1]
            self.misses += 1
            refs = resolve_refs(table, keys)
            # A trusted frozen TileKey can be reused by identity. Custom keys
            # and str subclasses may change their lookup behaviour, so resolve
            # them normally and do not memoize them.
            if not all(type(ref) is PageRef for ref in refs) or not all(
                type(item) is TileKey
                and type(item.matrix_id) is str
                and all(
                    type(n) is int for n in (item.layout_epoch, item.row, item.column)
                )
                for item in keys
            ):
                self.bypasses += 1
                return refs
            cost = self._cost(keys, refs)
            self._prune()
            if cost + self.BASE_BYTES > self.MAX_BYTES:
                self.bypasses += 1
                return refs
            while self._entries and (
                len(self._entries) >= self.MAX_GROUPS
                or self.refs + len(refs) > self.MAX_REFS
                or self.estimated_bytes + cost > self.MAX_BYTES
            ):
                self._drop(next(iter(self._entries)))
                self.evictions += 1
            self._entries[key] = (keys, refs, cost)
            self.refs += len(refs)
            self.estimated_bytes += cost
            return refs

    @staticmethod
    def _cost(keys, refs):
        # Count borrowed immutable metadata conservatively on every entry,
        # even when several roots share the same adapter tuple or PageRef.
        return (
            1024
            + sys.getsizeof(keys)
            + sys.getsizeof(refs)
            + sum(
                sys.getsizeof(item)
                + sys.getsizeof(vars(item))
                + sys.getsizeof(item.matrix_id)
                + sum(
                    sys.getsizeof(n) for n in (item.layout_epoch, item.row, item.column)
                )
                + sys.getsizeof(ref)
                + sys.getsizeof(getattr(ref, "owner", None))
                for item, ref in zip(keys, refs, strict=True)
            )
        )

    def metrics(self):
        with self._lock:
            self._prune()
            return dict(
                groups=len(self._entries),
                refs=self.refs,
                estimated_retained_bytes=self.estimated_bytes,
                max_groups=self.MAX_GROUPS,
                max_refs=self.MAX_REFS,
                max_bytes=self.MAX_BYTES,
                hits=self.hits,
                misses=self.misses,
                evictions=self.evictions,
                bypasses=self.bypasses,
            )
