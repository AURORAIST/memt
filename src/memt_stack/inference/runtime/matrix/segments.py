"""Immutable roots, structural sharing and snapshot lifetimes."""

from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType

from memt_stack.inference.runtime.matrix.compatibility import (
    DependencyClosureCompatibility,
    require_compatible,
)
from memt_stack.inference.runtime.matrix.page_table import Node, PageTable
from memt_stack.inference.runtime.matrix.resolution import PageResolutionCache


@dataclass(frozen=True)
class Segment:
    generation: int
    descriptors: object
    table: PageTable
    compatibility: object


class SegmentManager:
    def __init__(self, pages, *, compatibility_policy=None, ledger=None):
        self.pages = pages
        self.policy = compatibility_policy or DependencyClosureCompatibility()
        self._lock = RLock()
        self.active = {}
        self.writers = set()
        self._nodes = {}
        self.quarantined_snapshots = []
        self._ledger = ledger
        self.page_resolutions = PageResolutionCache()

    def _record_manifest_nodes(self, object_id, before):
        if self._ledger is None:
            return
        delta = self.index_nodes - before
        if delta > 0:
            self._ledger.record_manifest_nodes(object_id, None, delta)

    def _retain(self, node):
        """Retain fresh paths only; unchanged subtrees cost one reference."""
        fresh, shared, leaves, pending = [], [], [], [node]
        while pending:
            current = pending.pop()
            count = self._nodes.get(current)
            if count is not None:
                self._nodes[current] = count + 1
                shared.append(current)
                continue
            self._nodes[current] = 1
            fresh.append(current)
            for child in current.children.values():
                if isinstance(child, Node):
                    pending.append(child)
                else:
                    leaves.append(child[1])
        if leaves:
            try:
                self.pages.retain_many(leaves, seal=True)
            except BaseException:
                for current in shared:
                    self._nodes[current] -= 1
                for current in fresh:
                    del self._nodes[current]
                raise

    def _release(self, node, *, fence=True):
        leaves = []
        self._drop(node, leaves)
        if leaves:
            self.pages.release_many(leaves, fence=fence)

    def _drop(self, node, leaves):
        pending = [node]
        while pending:
            current = pending.pop()
            count = self._nodes[current] - 1
            if count:
                self._nodes[current] = count
                continue
            del self._nodes[current]
            for child in current.children.values():
                if isinstance(child, Node):
                    pending.append(child)
                else:
                    leaves.append(child[1])

    def create(self, object_id, contract, values=None):
        with self._lock:
            if object_id in self.active:
                raise ValueError("Object already exists")
            before_nodes = self.index_nodes
            allocated, changes = [], {}
            try:
                for descriptor in contract.matrices:
                    value = None if values is None else values.get(descriptor.matrix_id)
                    if value is not None and (
                        tuple(value.shape) != descriptor.shape
                        or str(value.dtype) != "torch.float32"
                    ):
                        raise ValueError("Initial value does not match descriptor")
                    for key, tile in descriptor.tiles():
                        ref = self.pages.allocate(descriptor.tile_shape)
                        allocated.append(ref)
                        if value is not None:
                            self.pages.write(
                                ref,
                                0,
                                0,
                                value[
                                    tile.row_start : tile.row_stop,
                                    tile.column_start : tile.column_stop,
                                ],
                                attribution=(object_id, None),
                            )
                        changes[key] = ref
                self.pages.fence()
                table = PageTable().updated(changes)
                self._retain(table.root)
                self.active[object_id] = Segment(
                    0, contract.descriptors, table, contract.compatibility
                )
                self._record_manifest_nodes(object_id, before_nodes)
            finally:
                if allocated:
                    self.pages.release_many(allocated)

    @contextmanager
    def snapshot(self, object_id, *, consumer=None, fence=True):
        with self._lock:
            segment = self.active[object_id]
            if consumer is not None:
                try:
                    require_compatible(
                        self.policy,
                        segment.compatibility,
                        consumer,
                        ledger=self._ledger,
                        object_id=object_id,
                    )
                except Exception as error:
                    if self._ledger is not None:
                        self._ledger.record_invalidation(object_id, str(error))
                    raise
            self._retain(segment.table.root)
        try:
            yield segment
        finally:
            if fence:
                try:
                    self.pages.fence()
                except BaseException as error:
                    self.quarantined_snapshots.append((object_id, segment, error))
                    raise
            with self._lock:
                self._release(segment.table.root, fence=False)

    def clone(self, source, target):
        with self._lock:
            if target in self.active:
                raise ValueError("Clone target already exists")
            segment = self.active[source]
            self._retain(segment.table.root)
            self.active[target] = segment

    def publish(
        self, object_id, base, descriptors, table, *, target_base=None, fence=True
    ):
        with self._lock:
            previous = base if target_base is None else target_base
            if self.active.get(object_id) is not previous:
                raise RuntimeError("Base root changed before publication")
            before_nodes = self.index_nodes
            self._retain(table.root)
            self._record_manifest_nodes(object_id, before_nodes)
            new = Segment(
                base.generation + 1,
                MappingProxyType(dict(descriptors)),
                table,
                base.compatibility,
            )
            self.active[object_id] = new
            self._release(previous.table.root, fence=fence)
            return new

    def drop(self, object_id):
        self.drop_many((object_id,))

    def drop_many(self, object_ids):
        """Invalidate a set of roots with one visible publication.

        Drain before changing the active set. Physical reclamation failures are
        retained by PageManager; they cannot leave a partially invalidated set.
        """
        with self._lock:
            names = tuple(dict.fromkeys(object_ids))
            if any(name in self.writers for name in names):
                raise RuntimeError("Object has an active writer")
            previous = [self.active[name] for name in names]
            self.pages.fence()
            self.active = {
                name: root for name, root in self.active.items() if name not in names
            }
            for root in previous:
                self._release(root.table.root, fence=False)

    def publish_rebuilt(self, object_id, prepared_id, *, generation):
        """Atomically install a prepared root after its previous root was invalidated.

        Ownership of the prepared root's page-table reference is transferred to
        the requested object ID; no old root is visible or required.
        """
        if type(generation) is not int or generation < 0:
            raise ValueError("Rebuilt generation must be a nonnegative integer")
        with self._lock:
            if object_id in self.active:
                raise RuntimeError("Cannot publish rebuild over an active root")
            if object_id in self.writers or prepared_id in self.writers:
                raise RuntimeError("Object has an active writer")
            prepared = self.active[prepared_id]
            self.pages.fence()
            replacement = Segment(
                generation,
                prepared.descriptors,
                prepared.table,
                prepared.compatibility,
            )
            active = dict(self.active)
            active[object_id] = replacement
            del active[prepared_id]
            self.active = active
            return replacement

    def replace_root(self, object_id, expected, prepared_id):
        """Publish a fully prepared schema/model root after checking identity."""
        with self._lock:
            if object_id in self.writers or prepared_id in self.writers:
                raise RuntimeError("Object has an active writer")
            if self.active.get(object_id) is not expected:
                raise RuntimeError("Base root changed before replacement")
            prepared = self.active[prepared_id]
            self.pages.fence()
            replacement = Segment(
                expected.generation + 1,
                prepared.descriptors,
                prepared.table,
                prepared.compatibility,
            )
            active = dict(self.active)
            active[object_id] = replacement
            del active[prepared_id]
            self.active = active
            self._release(expected.table.root, fence=False)
            return replacement

    def read_into(self, segment, region, output, *, owner=None, attribution=None):
        descriptor = segment.descriptors[region.matrix_id]
        if (
            not descriptor.region.contains(region)
            or tuple(output.shape) != region.shape
        ):
            raise ValueError("Read exceeds descriptor or output shape")
        for key, tile in descriptor.tiles(region):
            part = tile.intersection(region)
            source = (
                slice(part.row_start - tile.row_start, part.row_stop - tile.row_start),
                slice(
                    part.column_start - tile.column_start,
                    part.column_stop - tile.column_start,
                ),
            )
            target = output[
                part.row_start - region.row_start : part.row_stop - region.row_start,
                part.column_start - region.column_start : part.column_stop
                - region.column_start,
            ]
            self.pages.read_into(
                segment.table.get(key),
                source,
                target,
                owner=owner,
                attribution=attribution,
            )

    @property
    def index_nodes(self):
        return len(self._nodes)

    def collect(self):
        with self._lock:
            self.pages.fence()
            for _object_id, segment, _error in tuple(self.quarantined_snapshots):
                self._release(segment.table.root)
            self.quarantined_snapshots.clear()
            self.pages.collect()

    def quarantined_bytes(self):
        """Retained snapshot bytes per object after an unconfirmed fence."""
        with self._lock:
            result = {}
            for object_id, segment, _error in self.quarantined_snapshots:
                total = sum(
                    self.pages.nbytes_of(ref) for _, ref in segment.table.items()
                )
                result[object_id] = result.get(object_id, 0) + total
            return result
