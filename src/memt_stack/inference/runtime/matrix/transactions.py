"""Region-based COW and atomic publication; no algorithm or update opcodes."""

from contextlib import contextmanager

import torch

from memt_stack.inference.runtime.matrix.compatibility import require_compatible
from memt_stack.inference.runtime.matrix.coverage import covers
from memt_stack.inference.runtime.matrix.descriptor import Region


class UpdateTransaction:
    def __init__(
        self,
        segments,
        object_id,
        base,
        plan,
        *,
        owner=None,
        target_base=None,
        request_id=None,
    ):
        self.segments, self.pages = segments, segments.pages
        self.object_id, self.base, self.plan = object_id, base, plan
        self.target_base = base if target_base is None else target_base
        self.owner = owner
        self.request_id = request_id
        self._attribution = (object_id, request_id)
        self.descriptors = dict(base.descriptors)
        self.owned = {}
        self.written = []
        self.closed = self.committed = self.failed = False
        try:
            self._prepare()
        except BaseException:
            self.close()
            raise

    def _prepare(self):
        self._declared = declared = set(self.plan.writes)
        for descriptor in self.plan.descriptors:
            old = self.descriptors.get(descriptor.matrix_id)
            if old is not None and (
                old.tile_shape,
                old.layout_epoch,
                old.dtype,
                old.layout,
            ) != (
                descriptor.tile_shape,
                descriptor.layout_epoch,
                descriptor.dtype,
                descriptor.layout,
            ):
                raise ValueError(
                    "Layout changes need an explicit conversion, not a resize"
                )
            self.descriptors[descriptor.matrix_id] = descriptor
            if old is None:
                introduced = () if descriptor.region is None else (descriptor.region,)
            else:
                rows, columns = old.shape
                new_rows, new_columns = descriptor.shape
                introduced = []
                if new_rows > rows and new_columns:
                    introduced.append(
                        Region(descriptor.matrix_id, rows, new_rows, 0, new_columns)
                    )
                if new_columns > columns and min(rows, new_rows):
                    introduced.append(
                        Region(
                            descriptor.matrix_id,
                            0,
                            min(rows, new_rows),
                            columns,
                            new_columns,
                        )
                    )
            if any(
                area not in declared and not covers(self.plan.writes, area)
                for area in introduced
            ):
                raise ValueError(
                    "New matrix coordinates must be completely initialized"
                )
        affected = {}
        for region in self.plan.writes:
            descriptor = self.descriptors[region.matrix_id]
            for key, tile in descriptor.tiles(region):
                affected[key] = tile
        # Reserve every candidate page before copying or applying any update.
        batches = {}
        for key in affected:
            batches.setdefault(self.descriptors[key.matrix_id].tile_shape, []).append(
                key
            )
        for shape, keys in batches.items():
            refs = self.pages.allocate_many(shape, len(keys), zero=False)
            self.owned.update(zip(keys, refs, strict=True))
        for key, tile in affected.items():
            old_ref = self.base.table.get(key)
            if (
                old_ref is not None
                and tile not in declared
                and not covers(self.plan.writes, tile)
            ):
                old = self.base.descriptors[key.matrix_id]
                rows = min(tile.row_stop, old.shape[0]) - tile.row_start
                columns = min(tile.column_stop, old.shape[1]) - tile.column_start
                if rows > 0 and columns > 0:
                    self.pages.copy(
                        old_ref,
                        self.owned[key],
                        rows,
                        columns,
                        owner=self.owner,
                        attribution=self._attribution,
                    )
        changes = dict(self.owned)
        # Shrinking removes unreachable tiles; historical roots retain theirs.
        for descriptor in self.plan.descriptors:
            old = self.base.descriptors.get(descriptor.matrix_id)
            if old is None or all(
                a >= b for a, b in zip(descriptor.shape, old.shape, strict=True)
            ):
                continue
            for key, _ in old.tiles():
                if (
                    key.row * descriptor.tile_shape[0] >= descriptor.shape[0]
                    or key.column * descriptor.tile_shape[1] >= descriptor.shape[1]
                ):
                    changes[key] = None
        self.table = self.base.table.updated(changes)

    def _require_open(self):
        if self.closed or self.committed or self.failed:
            raise RuntimeError("Transaction is closed, committed or failed")

    def write(self, region, value):
        self._require_open()
        try:
            if (
                tuple(value.shape) != region.shape
                or value.dtype != torch.float32
                or (region not in self._declared and not covers(self.plan.writes, region))
            ):
                raise ValueError(
                    "Write is outside the declared set or has invalid data"
                )
            descriptor = self.descriptors[region.matrix_id]
            for key, tile in descriptor.tiles(region):
                part = tile.intersection(region)
                source = value[
                    part.row_start - region.row_start : part.row_stop
                    - region.row_start,
                    part.column_start - region.column_start : part.column_stop
                    - region.column_start,
                ]
                self.pages.write(
                    self.owned[key],
                    part.row_start - tile.row_start,
                    part.column_start - tile.column_start,
                    source,
                    owner=self.owner,
                    attribution=self._attribution,
                )
            self.written.append(region)
        except BaseException:
            self.failed = True
            raise

    def mark_written(self, region):
        """Record that an adapter wrote a region through raw candidate page
        pointers (for example a native kernel consuming write_page_table). The
        region must still lie inside the declared write set; commit rejects any
        declared region that is neither written nor marked."""
        self._require_open()
        try:
            if region not in self._declared and not covers(self.plan.writes, region):
                raise ValueError("Marked write is outside the declared set")
            self.written.append(region)
        except BaseException:
            self.failed = True
            raise

    def mark_written_many(self, regions):
        """Mark a whole batch of adapter-written regions in one pass."""
        self._require_open()
        try:
            unique = dict.fromkeys(regions)
            declared = self._declared
            for region in unique:
                if region not in declared and not covers(self.plan.writes, region):
                    raise ValueError("Marked write is outside the declared set")
            self.written.extend(unique)
        except BaseException:
            self.failed = True
            raise

    def write_sparse(self, matrix_id, coordinates, values):
        self._require_open()
        try:
            coordinates = tuple(tuple(point) for point in coordinates)
            if values.ndim != 1 or len(coordinates) != len(values):
                raise ValueError(
                    "Sparse coordinates and values must have matching lengths"
                )
            regions = [
                Region(matrix_id, row, row + 1, column, column + 1)
                for row, column in coordinates
            ]
            if any(
                region not in self._declared
                and not covers(self.plan.writes, region)
                for region in regions
            ):
                raise ValueError("Sparse write exceeds its declared set")
            for index, region in enumerate(regions):
                self.write(region, values[index : index + 1].view(1, 1))
        except BaseException:
            self.failed = True
            raise

    def commit(self, *, fence=True):
        self._require_open()
        if set(self.written) != self._declared and any(
            not covers(self.written, region) for region in self.plan.writes
        ):
            raise RuntimeError("Incomplete candidate cannot be published")
        try:
            if fence:
                self.pages.fence()
            result = self.segments.publish(
                self.object_id,
                self.base,
                self.descriptors,
                self.table,
                target_base=self.target_base,
                fence=False,
            )
        except BaseException:
            self.failed = True
            raise
        self.committed = True
        return result

    def close(self):
        if not self.closed:
            self.closed = True
            if self.owned:
                self.pages.release_many(tuple(self.owned.values()))


class TransactionManager:
    def __init__(self, segments):
        self.segments = segments

    @contextmanager
    def _admit(self, object_id):
        with self.segments._lock:
            if object_id in self.segments.writers:
                raise RuntimeError("Object already has a writer")
            target_base = self.segments.active[object_id]
            self.segments.writers.add(object_id)
        try:
            yield target_base
        finally:
            with self.segments._lock:
                self.segments.writers.discard(object_id)

    @contextmanager
    def _update(self, object_id, base, target_base, plan, owner, request_id=None):
        transaction = UpdateTransaction(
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

    @contextmanager
    def begin(self, object_id, plan, *, consumer=None, owner=None, request_id=None):
        with self._admit(object_id) as target_base:
            with self.segments.snapshot(object_id, consumer=consumer) as base:
                if base is not target_base:
                    raise RuntimeError("Base root changed before write admission")
                with self._update(
                    object_id, base, target_base, plan, owner, request_id
                ) as transaction:
                    yield transaction

    @contextmanager
    def begin_from(
        self, source, object_id, base, plan, *, consumer=None, owner=None,
        request_id=None,
    ):
        """Base a target transaction on a snapshot already owned by the step."""
        with self._admit(object_id) as target_base:
            if source == object_id and base is not target_base:
                raise RuntimeError("Base root changed before write admission")
            if consumer is not None:
                ledger = getattr(self.segments, "_ledger", None)
                try:
                    require_compatible(
                        self.segments.policy,
                        base.compatibility,
                        consumer,
                        ledger=ledger,
                        object_id=object_id,
                    )
                except Exception as error:
                    if ledger is not None:
                        ledger.record_invalidation(object_id, str(error))
                    raise
            with self._update(
                object_id, base, target_base, plan, owner, request_id
            ) as transaction:
                yield transaction
