"""Per-stage window bindings for TILED execution.

A :class:`WindowBindings` resolves only the tiles one execution stage declared,
checks their total byte size against the access ``window_bytes`` budget *before*
pinning anything, and keeps the pinned pages alive until :meth:`close` (which
releases them, gated on an optional completion event).

One or two admitted lanes hold stages; a lane is reused only after its consumer
and output DMA complete. Each individual stage fits the declared window.
"""

from contextlib import ExitStack

import torch

from memt_stack.inference.runtime.matrix.coverage import covers


class WindowBindings:
    """Scoped, budget-checked bindings for a single TILED stage."""

    def __init__(
        self,
        segments,
        snapshot,
        access,
        stage,
        transaction=None,
        *,
        completion=None,
        object_id=None,
        request_id=None,
    ):
        self.segments = segments
        self.snapshot = snapshot
        self.access = access
        self.stage = stage
        self.transaction = transaction
        self.completion = completion
        self._attribution = (object_id, request_id)
        self._stack = ExitStack()
        self._allocated = 0
        self.replica_ticket = None
        self._replicas = getattr(segments.pages, "replicas", None)
        target_descriptors = (
            transaction.descriptors if transaction is not None else snapshot.descriptors
        )
        self._read_keys = self._resolve_keys(
            access.stage_reads(stage), snapshot.descriptors
        )
        self._write_keys = self._resolve_keys(
            access.stage_writes(stage), target_descriptors
        )
        refs = []
        for key in self._read_keys:
            ref = snapshot.table.get(key)
            if ref is None:
                raise ValueError(f"No page is mapped for read tile {key}")
            refs.append(ref)
        if transaction is not None:
            for key in self._write_keys:
                ref = transaction.owned.get(key)
                if ref is None:
                    raise ValueError(
                        f"No candidate page is mapped for write tile {key}"
                    )
                refs.append(ref)
        # Distinct physical pages only; a tile read and a tile written are
        # different pages (candidate vs snapshot) and both count toward peak.
        self._refs = tuple(dict.fromkeys(refs))
        self.nbytes = sum(segments.pages.nbytes_of(ref) for ref in self._refs)
        if self.nbytes > access.window_bytes:
            raise MemoryError(
                f"Stage {stage.name!r} requires {self.nbytes} bytes, exceeding "
                f"the TILED window budget of {access.window_bytes} bytes"
            )

    @staticmethod
    def _resolve_keys(regions, descriptors):
        keys = []
        for region in regions:
            descriptor = descriptors.get(region.matrix_id)
            if descriptor is None:
                raise ValueError(f"Unknown matrix {region.matrix_id!r} in stage access")
            for key, _ in descriptor.tiles(region):
                keys.append(key)
        return tuple(dict.fromkeys(keys))

    def _check_keys(self, keys, allowed):
        missing = [key for key in keys if key not in allowed]
        if missing:
            raise ValueError(
                f"Stage requested keys outside its declared window: {missing}"
            )

    def read_page_table(self, keys, device):
        self._check_keys(keys, self._read_keys)
        refs = []
        for key in keys:
            ref = self.snapshot.table.get(key)
            if ref is None:
                raise ValueError(f"No page is mapped for read tile {key}")
            refs.append(ref)
        if self.replica_ticket is not None:
            return torch.tensor(
                [self.replica_ticket.views[ref].data_ptr() for ref in refs],
                dtype=torch.int64,
                device=device,
            )
        return torch.tensor(self._pin(refs), dtype=torch.int64, device=device)

    def write_page_table(self, keys, device):
        if self._replicas is not None:
            raise ValueError(
                "Host-backed stages submit writes through bounded output DMA"
            )
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot provide write pages")
        self._check_keys(keys, self._write_keys)
        refs = []
        for key in keys:
            ref = self.transaction.owned.get(key)
            if ref is None:
                raise ValueError(f"No candidate page is mapped for write tile {key}")
            refs.append(ref)
        return torch.tensor(self._pin(refs), dtype=torch.int64, device=device)

    def mark_written(self):
        """Mark every region this stage declared as written by the adapter."""
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot mark writes")
        self.transaction.mark_written_many(self.access.stage_writes(self.stage))

    def read(self, region):
        """Read a region from the base snapshot into a scratch buffer."""
        return self._read_region(self.snapshot, region)

    def read_candidate(self, region):
        """Read a region from the transaction candidate (prior stage writes)."""
        if self.transaction is None:
            raise RuntimeError("Read-only execution has no candidate to read")
        return self._read_region(self.transaction, region)

    def _read_region(self, source, region):
        stage_reads = self.access.stage_reads(self.stage)
        if not covers(self.access.reads, region) and not covers(stage_reads, region):
            raise ValueError("Adapter read exceeds its declared set")
        if not covers(stage_reads, region):
            raise ValueError("Adapter read exceeds this stage's declared window")
        if self.replica_ticket is not None and source is self.snapshot:
            descriptor = source.descriptors[region.matrix_id]
            tiles = tuple(descriptor.tiles(region))
            if len(tiles) == 1:
                key, tile = tiles[0]
                ref = source.table.get(key)
                view = self.replica_ticket.views.get(ref)
                if view is not None:
                    return view[
                        region.row_start - tile.row_start : region.row_stop
                        - tile.row_start,
                        region.column_start - tile.column_start : region.column_stop
                        - tile.column_start,
                    ]
        count = region.shape[0] * region.shape[1] * 4
        if self._allocated + count > self.access.scratch_bytes:
            raise MemoryError("Adapter exceeded its declared scratch requirement")
        output = self._stack.enter_context(
            self.segments.pages.scratch(region.shape, attribution=self._attribution)
        )
        self._allocated += count
        self.segments.read_into(source, region, output, attribution=self._attribution)
        # A windowed dense read loads this stage's tiles from resident pages
        # into scratch; record that window-load byte count under the request.
        ledger = getattr(self.segments.pages, "_ledger", None)
        if ledger is not None:
            ledger.record_copy(self._attribution[0], self._attribution[1], count)
        return output

    def write(self, region, value):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot write")
        if not covers(self.access.stage_writes(self.stage), region):
            raise ValueError("Adapter write exceeds this stage's declared window")
        if self.replica_ticket is not None:
            self._replicas.stage_write(
                self.replica_ticket, self.transaction, region, value
            )
        else:
            self.transaction.write(region, value)

    def write_sparse(self, matrix_id, coordinates, values):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot write")
        self.transaction.write_sparse(matrix_id, coordinates, values)

    def _pin(self, refs):
        return self._stack.enter_context(
            self.segments.pages.pinned_addresses(
                refs, completion=self.completion, attribution=self._attribution
            )
        )

    def prefetch(self, lane):
        if self._replicas is not None:
            refs = tuple(self.snapshot.table.get(key) for key in self._read_keys)
            self.replica_ticket = self._replicas.prefetch(
                refs, lane=lane, attribution=self._attribution
            )

    def ready(self):
        if self.replica_ticket is not None:
            self._replicas.wait(self.replica_ticket)

    def close(self, *, discard=False):
        try:
            if self.replica_ticket is not None:
                self._replicas.finish(self.replica_ticket, discard=discard)
        finally:
            self._stack.close()
