from __future__ import annotations

from dataclasses import dataclass
from math import prod
from time import monotonic_ns
from uuid import uuid4

import numpy as np

from .._internal import check_metadata_room, host_window
from ..errors import (
    DataCorruption,
    ResourceBudgetExceeded,
    SnapshotClosed,
    StreamingPlanError,
)
from ..storage.staging import PackedStagingStore, StagingStore
from ..storage.storage import content_checksum
from .descriptor import MatrixDescriptor
from .metadata import Manifest, PageKey, PageMap, PageVersion, SegmentVersion
from .page_resolver import PageResolver
from .region import Region


@dataclass(frozen=True)
class CommitResult:
    manifest_id: str
    generation: int
    changed_pages: int
    reused_pages: int
    committed: bool
    cleanup_errors: tuple[str, ...] = ()
    candidate_payload_bytes_written: int = 0
    published_payload_bytes: int = 0


@dataclass(frozen=True)
class PreparedCommit:
    """Candidate metadata for one commit, before any visibility change."""

    manifest: Manifest
    segment: SegmentVersion
    page_versions: tuple[PageVersion, ...]
    changed_pages: int
    reused_pages: int
    published_payload_bytes: int
    base_segment_version_id: str | None = None

    @property
    def manifest_id(self) -> str:
        return self.manifest.manifest_id


class Transaction:
    """Copy-on-write transaction over one immutable SegmentVersion.

    Supported operations:
      * overwrite(data): full replacement at the current shape (A)
      * append(axis, data): grow one axis without changing other axes (B)
      * write(region, data): dense partial region update (C)
      * resize(shape): resize within the same rank
      * relayout(descriptor): re-page without changing shape or dtype

    Published PageVersions are immutable. A commit publishes a new Manifest
    with a PageMap that reuses unchanged PageVersions and points changed pages
    at newly allocated PageVersions.
    """

    def __init__(self, runtime, handle):
        self.runtime = runtime
        self.handle = handle
        self.object_id = handle.object_id
        self.backing_tenant = runtime._backing_tenants.get(self.object_id)
        runtime._validate_backing_tenant(self.backing_tenant)
        self.transaction_id = f"transaction-{uuid4().hex}"
        self._retained_candidate_keys = {}
        self._candidate_cleanup_errors = []
        self.base_snapshot = handle.snapshot()
        try:
            self.base_manifest = runtime.manifest_store.get_manifest(
                self.base_snapshot.manifest_id
            )
            self.base_segment = runtime.manifest_store.get_segment(
                self.base_manifest.segment_version_id
            )
            self.base_descriptor = self.base_segment.require_descriptor()
            self._staged_pages = (
                PackedStagingStore(runtime.disk_store, tenant_id=self.backing_tenant)
                if runtime.budget is not None
                else StagingStore()
            )
        except BaseException:
            # The base Snapshot is a GC root. Leaking it here would make the
            # Runtime impossible to close after any constructor failure.
            self.base_snapshot.close()
            raise
        self.descriptor = self.base_descriptor
        self._closed = False
        self._published = False
        self._relayout_applied = False
        self._device_candidate = None
        self._device_candidate_failed = False
        self._device_tile_cleanup = None
        self._device_pipeline = None
        self._completion = None

    def _ensure_open(self, *, for_rollback=False):
        if self._closed:
            raise RuntimeError("Transaction is closed")
        if self.base_snapshot.closed and not for_rollback:
            raise SnapshotClosed("Transaction base Snapshot is closed")
        if self._published and not for_rollback:
            raise RuntimeError("Transaction already published; only cleanup is allowed")
        if not for_rollback:
            if self._device_pipeline is not None:
                raise RuntimeError("Transaction has an active device pipeline")
            if self._device_candidate is not None:
                raise RuntimeError("Transaction has an active device candidate")
            if self._device_candidate_failed:
                raise RuntimeError("Device candidate failed; transaction must roll back")

    def reserve_update_pages(self, coordinates, *, _tile_entries=0):
        """Experimental: reserve a fixed, once-written set of output Pages."""
        self._ensure_open()
        if type(self) is not Transaction:
            raise ValueError("completion reservations require an ordinary Transaction")
        from ..planning.completion import CompletionReservation
        self._completion = CompletionReservation(self, coordinates, tile_entries=_tile_entries)
        return self

    def stage_update(self, spec, policy, kernel, *, sources=(), options=None,
                     coordinates=None, stream=None):
        """Stage a fixed-geometry, independent full-Page update subset.

        Experimental Adapter SPI. No publication occurs here. The caller
        owns this transaction and every additional BoundSource Snapshot
        until execution and any failure cleanup have completed. Repeated
        calls may stage different subsets before one explicit commit.

        Source zero is the immutable transaction base; sources supplied
        here start at index one. Reading earlier private staged output is
        not supported. The kernel must initialize every output element.
        """
        from ..planning.update_runtime import stage_bound_pages
        return stage_bound_pages(
            self, spec, policy, kernel, sources=sources, options=options,
            coordinates=coordinates, stream=stream,
        )

    def device_candidate(self, coordinate, *, stream=None):
        """Experimental R2a: write one entire logical Page on the device.

        The context returns a writable typed output view. Fully initialize it
        on the selected stream; never retain or use the view after exit.
        Successful exit stages the page, not a published version.
        """
        self._ensure_open()
        if self._completion is not None:
            raise ValueError("reserved updates require the protected window or CPU write path")
        if type(self) is not Transaction:
            raise NotImplementedError("Device candidates currently require an ordinary Transaction")
        from ..device.candidate import DeviceCandidate
        return DeviceCandidate(self, coordinate, stream=stream)

    @staticmethod
    def _copy_overlap(source, source_region, target, target_region):
        starts = tuple(
            max(a, b) for a, b in zip(source_region.starts, target_region.starts)
        )
        stops = tuple(
            min(a, b) for a, b in zip(source_region.stops, target_region.stops)
        )
        if any(start >= stop for start, stop in zip(starts, stops)):
            return
        source_slices = tuple(
            slice(start - base, stop - base)
            for start, stop, base in zip(starts, stops, source_region.starts)
        )
        target_slices = tuple(
            slice(start - base, stop - base)
            for start, stop, base in zip(starts, stops, target_region.starts)
        )
        target[target_slices] = source[source_slices]

    def _put_staged_page(self, coordinate, payload):
        if self._completion is not None:
            self._completion.validate_page(self, coordinate, payload)
        receipt = self._staged_pages.put(
            coordinate, payload,
            layout_epoch=self.descriptor.layout.layout_epoch,
        )
        if self.runtime.retain_backed_outputs and self.runtime.device_residency is not None:
            self._candidate_cleanup_errors.extend(
                self.runtime.device_residency._invalidate_backed_candidate(
                    self.transaction_id, coordinate, wait=True
                )
            )
        return receipt

    def _retain_backed_output(self, coordinate, buffer, receipt):
        """Transfer one fenced, fully staged producer allocation to the manager.

        The caller must retire every DeviceLease for the buffer before calling.
        A false result leaves the producer as the sole owner; a true result
        moves ownership to PageResidencyManager without allocating or copying.
        """
        manager = self.runtime.device_residency
        if not self.runtime.retain_backed_outputs or manager is None:
            return False
        from ..device.residency import _BackedCandidateKey

        coordinate = tuple(coordinate)
        key = _BackedCandidateKey(
            self.transaction_id, coordinate, receipt.revision
        )
        # Allocate transaction bookkeeping before the physical ownership move.
        # If the move succeeds, later rollback can always find the candidate.
        self._retained_candidate_keys[coordinate] = key
        try:
            hint = getattr(self, "_successor_hint", None)
            preferred = (hint is not None and hint.matches(self, self.descriptor)
                         and hint.prefers(coordinate))
            retained = manager._try_retain_backed(
                key, buffer, receipt=receipt, successor_preferred=preferred,
            )
        except BaseException:
            self._retained_candidate_keys.pop(coordinate, None)
            raise
        if not retained:
            self._retained_candidate_keys.pop(coordinate, None)
        return retained

    def _read_base_page(self, coordinate):
        key = PageKey(self.object_id, self.base_segment.segment_id, tuple(coordinate))
        page_version_id = self.base_segment.page_map.get(key)
        if page_version_id is None:
            return None, None

        page_version = self.runtime.page_version_store.get(page_version_id)
        if page_version.page_key != key:
            raise DataCorruption(f"PageMap key mismatch for {page_version_id}")
        with self.runtime._lease_page_version(
            page_version, owner="transaction-base-read"
        ) as lease:
            payload = lease.read()
        return page_version, payload

    def _get_mutable_page(self, coordinate, full_overwrite=False):
        coordinate = tuple(coordinate)
        valid_region = self.descriptor.page_valid_region(coordinate)
        if self._staged_pages.contains(coordinate):
            staged = self._staged_pages.get(coordinate)
            if tuple(staged.shape) != valid_region.shape:
                raise RuntimeError("staged page shape was not expanded with the descriptor")
            return staged

        if full_overwrite:
            # No old bytes are needed when the write covers the entire logical Page.
            payload = np.empty(valid_region.shape, dtype=np.dtype(self.descriptor.dtype))
        else:
            payload = np.zeros(valid_region.shape, dtype=np.dtype(self.descriptor.dtype))
            old_page_version, old_payload = self._read_base_page(coordinate)
            if old_page_version is not None:
                if old_page_version.dtype != self.base_descriptor.dtype:
                    raise DataCorruption("base PageVersion dtype does not match base descriptor")
                expected_old_region = self.base_descriptor.page_valid_region(coordinate)
                if old_page_version.valid_region != expected_old_region:
                    raise DataCorruption("base PageVersion geometry does not match base descriptor")
                self._copy_overlap(
                    old_payload, old_page_version.valid_region, payload, valid_region
                )

        return payload

    def write(self, region: Region, data):
        """Replace values in a dense logical region; C-style partial update."""
        self._ensure_open()
        if not isinstance(region, Region):
            raise TypeError("region must be a Region")
        if region.rank != self.descriptor.rank:
            raise ValueError("write Region rank does not match current matrix rank")
        region.validate_within(self.descriptor.shape)

        packed = isinstance(self._staged_pages, PackedStagingStore)
        dtype = np.dtype(self.descriptor.dtype)
        array = np.asarray(data) if packed else np.asarray(data, dtype=dtype)
        if tuple(array.shape) != region.shape:
            raise ValueError(
                f"write data shape {tuple(array.shape)} != Region shape {region.shape}"
            )
        if region.is_empty:
            return self

        fragments = PageResolver.iter_resolve(
            self.object_id, self.base_segment.segment_id, region, self.descriptor
        )
        for fragment in fragments:
            page_shape = self.descriptor.page_valid_region(
                fragment.page_key.coordinate
            ).shape
            covers_full_page = (
                all(start == 0 for start in fragment.page_local_region.starts)
                and fragment.page_local_region.shape == page_shape
            )
            source_slices = tuple(
                slice(start, stop)
                for start, stop in zip(
                    fragment.output_region.starts, fragment.output_region.stops
                )
            )
            if covers_full_page and packed:
                self._put_staged_page(fragment.page_key.coordinate, np.asarray(array[source_slices], dtype=dtype))
                continue
            page = self._get_mutable_page(
                fragment.page_key.coordinate, full_overwrite=covers_full_page
            )
            target_slices = tuple(
                slice(start, stop)
                for start, stop in zip(
                    fragment.page_local_region.starts,
                    fragment.page_local_region.stops,
                )
            )
            page[target_slices] = array[source_slices]
            self._put_staged_page(fragment.page_key.coordinate, page)
        return self


    def write_sparse(self, coordinates, values):
        """Scatter values to arbitrary rank-N coordinates (C-style sparse update).

        `coordinates` must have shape (nnz, rank) and integer dtype.
        Duplicate coordinates are rejected to keep update semantics explicit.
        """
        self._ensure_open()
        coords = np.asarray(coordinates)
        if coords.ndim != 2 or coords.shape[1] != self.descriptor.rank:
            raise ValueError(
                f"coordinates must have shape (nnz, {self.descriptor.rank})"
            )
        if not np.issubdtype(coords.dtype, np.integer):
            raise TypeError("sparse coordinates must have an integer dtype")
        coords = coords.astype(np.int64, copy=False)

        vals = np.asarray(values, dtype=np.dtype(self.descriptor.dtype))
        if vals.ndim != 1 or vals.shape[0] != coords.shape[0]:
            raise ValueError("values must be a one-dimensional array with nnz entries")
        if coords.shape[0] == 0:
            return self

        seen = set()
        for row in coords:
            coordinate = tuple(int(x) for x in row)
            if coordinate in seen:
                raise ValueError(f"duplicate sparse coordinate: {coordinate}")
            seen.add(coordinate)
            for axis, (index, dim) in enumerate(zip(coordinate, self.descriptor.shape)):
                if index < 0 or index >= dim:
                    raise IndexError(
                        f"sparse coordinate {coordinate} is out of bounds on axis {axis}"
                    )

        grouped = {}
        for coordinate, value in zip(coords, vals):
            page_coordinate = tuple(
                int(index) // page_dim
                for index, page_dim in zip(coordinate, self.descriptor.page_shape)
            )
            page_local = tuple(
                int(index) - page_coord * page_dim
                for index, page_coord, page_dim in zip(
                    coordinate, page_coordinate, self.descriptor.page_shape
                )
            )
            grouped.setdefault(page_coordinate, []).append((page_local, value))

        for page_coordinate, updates in grouped.items():
            page = self._get_mutable_page(page_coordinate)
            for page_local, value in updates:
                page[page_local] = value
            self._put_staged_page(page_coordinate, page)
        return self

    def overwrite(self, data):
        """Full overwrite for fixed-shape matrices (A-style update)."""
        self._ensure_open()
        array = np.asarray(data)
        if tuple(array.shape) != self.descriptor.shape:
            raise ValueError(
                "overwrite must preserve the current shape; use append() for growth"
            )
        return self.write(Region.full(self.descriptor.shape), array)

    def _expand_staged_pages(self, old_descriptor, new_descriptor):
        for coordinate in self._staged_pages.keys():
            old_region = old_descriptor.page_valid_region(coordinate)
            new_region = new_descriptor.page_valid_region(coordinate)
            if old_region == new_region:
                continue
            old_payload = self._staged_pages.get(coordinate)
            new_payload = np.zeros(
                new_region.shape, dtype=np.dtype(new_descriptor.dtype)
            )
            self._copy_overlap(old_payload, old_region, new_payload, new_region)
            self._put_staged_page(coordinate, new_payload)

    def append(self, axis: int, data):
        """Append along one axis; all other dimensions must remain unchanged."""
        self._ensure_open()
        rank = self.descriptor.rank
        if not isinstance(axis, int) or isinstance(axis, bool):
            raise TypeError("axis must be an integer")
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"axis {axis} is out of range for rank {rank}")

        array = np.asarray(data) if self.runtime.budget is not None else np.asarray(data, dtype=self.descriptor.dtype)
        if array.ndim != rank:
            raise ValueError("append data rank must match matrix rank")
        for dim, (old_dim, new_dim) in enumerate(zip(self.descriptor.shape, array.shape)):
            if dim != axis and old_dim != new_dim:
                raise ValueError(
                    "append data must match every non-appended dimension"
                )

        append_length = array.shape[axis]
        if append_length == 0:
            return self

        old_descriptor = self.descriptor
        new_shape = list(old_descriptor.shape)
        append_start = new_shape[axis]
        new_shape[axis] += append_length
        new_descriptor = MatrixDescriptor(
            dtype=old_descriptor.dtype,
            shape=tuple(new_shape),
            page_shape=old_descriptor.page_shape,
            layout=old_descriptor.layout,
        )
        self._check_shape_budget(new_descriptor)

        self._expand_staged_pages(old_descriptor, new_descriptor)
        self.descriptor = new_descriptor

        starts = [0] * rank
        stops = list(new_descriptor.shape)
        starts[axis] = append_start
        append_region = Region(tuple(starts), tuple(stops))
        self.write(append_region, array)
        return self

    def _check_shape_budget(self, descriptor):
        if self._completion is not None and descriptor != self.base_descriptor:
            raise ValueError("reserved update cannot change geometry")
        if self.runtime.budget is not None:
            from .managed import _page_bytes

            if 3 * _page_bytes(descriptor) > host_window(self.runtime):
                raise ResourceBudgetExceeded("new shape would exceed the Host Page assembly window")
            check_metadata_room(self.runtime, descriptor.page_count * 2 + 2)

    def resize(self, shape, *, fill_value=0):
        """Resize within the same rank, preserving the intersection with the old shape."""
        self._ensure_open()
        old = self.descriptor
        new = MatrixDescriptor(old.dtype, tuple(shape), old.page_shape, old.layout)
        if new == old:
            return self
        self._check_shape_budget(new)
        if np.ndim(fill_value) != 0:
            raise ValueError("fill_value must be a scalar")
        for info in PageResolver.enumerate_pages(self.object_id, self.base_segment.segment_id, new):
            coordinate = info.page_key.coordinate
            had_page = all(index < limit for index, limit in zip(coordinate, old.page_grid))
            previous = old.page_valid_region(coordinate) if had_page else None
            if previous == info.valid_region:
                continue
            payload = np.full(info.valid_region.shape, fill_value, dtype=new.dtype)
            if previous is not None:
                old_payload = self._get_mutable_page(coordinate)
                self._copy_overlap(old_payload, previous, payload, info.valid_region)
            self._put_staged_page(coordinate, payload)
        for coordinate in self._staged_pages.keys():
            if any(index >= limit for index, limit in zip(coordinate, new.page_grid)):
                self._staged_pages.discard(coordinate)
        self.descriptor = new
        return self

    def relayout(self, descriptor):
        """Re-page the matrix without changing its logical shape or dtype.

        ``layout_epoch`` must be exactly one higher than the current epoch.
        Every logical Page of the new grid is assembled from the base Snapshot
        one at a time, so peak Host usage stays at one new Page.
        """
        self._ensure_open()
        if self._completion is not None:
            raise ValueError("reserved update cannot change layout")
        if not isinstance(descriptor, MatrixDescriptor):
            raise TypeError("descriptor must be a MatrixDescriptor")
        old = self.descriptor
        if descriptor.shape != old.shape or descriptor.dtype != old.dtype:
            raise ValueError("relayout must preserve shape and dtype")
        if descriptor.layout.layout_epoch != old.layout.layout_epoch + 1:
            raise ValueError("relayout must increment layout_epoch by exactly one")
        if self._relayout_applied:
            raise ValueError("relayout may only be applied once per transaction")
        if self.runtime.budget is not None:
            page_bytes = (
                prod(
                    min(dim, page)
                    for dim, page in zip(descriptor.shape, descriptor.page_shape)
                )
                * descriptor.itemsize
            )
            if 3 * page_bytes > host_window(self.runtime):
                raise StreamingPlanError(
                    "relayout Page exceeds the pageable Host window"
                )
            check_metadata_room(self.runtime, descriptor.page_count * 2 + 2)

        for info in PageResolver.enumerate_pages(
            self.object_id, self.base_segment.segment_id, descriptor
        ):
            payload = self.handle.read(info.valid_region, snapshot=self.base_snapshot)
            self._put_staged_page(info.page_key.coordinate, payload)
        for coordinate in self._staged_pages.keys():
            if any(index >= limit for index, limit in zip(coordinate, descriptor.page_grid)):
                self._staged_pages.discard(coordinate)
        self.descriptor = descriptor
        self._relayout_applied = True
        return self

    def read(self, region: Region | None = None):
        """Read-your-writes view for the transaction's private working version."""
        self._ensure_open()
        requested = Region.full(self.descriptor.shape) if region is None else region
        if requested.rank != self.descriptor.rank:
            raise ValueError("read Region rank does not match current matrix rank")
        requested.validate_within(self.descriptor.shape)

        if self.runtime.budget is not None:
            from .managed import _page_bytes

            scratch = min(64 << 10, host_window(self.runtime) // 4)
            needed = 2 * requested.size * self.descriptor.itemsize + _page_bytes(self.descriptor) + scratch
            if needed > host_window(self.runtime):
                raise ResourceBudgetExceeded("transaction read exceeds the Host window; read smaller regions")
        result = np.zeros(requested.shape, dtype=np.dtype(self.descriptor.dtype))

        # Copy the portion that still exists in the base published version.
        base_overlap_starts = tuple(
            max(req_start, 0)
            for req_start in requested.starts
        )
        base_overlap_stops = tuple(
            min(req_stop, base_dim)
            for req_stop, base_dim in zip(requested.stops, self.base_descriptor.shape)
        )
        if all(start < stop for start, stop in zip(base_overlap_starts, base_overlap_stops)):
            base_region = Region(base_overlap_starts, base_overlap_stops)
            base_values = self.handle.read(base_region, snapshot=self.base_snapshot)
            out_starts = tuple(
                start - req_start
                for start, req_start in zip(base_overlap_starts, requested.starts)
            )
            out_stops = tuple(
                stop - req_start
                for stop, req_start in zip(base_overlap_stops, requested.starts)
            )
            out_slices = tuple(
                slice(start, stop) for start, stop in zip(out_starts, out_stops)
            )
            result[out_slices] = base_values

        # Overlay every staged page intersecting the requested Region.
        for coordinate in self._staged_pages.keys():
            page_payload = self._staged_pages.get(coordinate)
            page_region = self.descriptor.page_valid_region(coordinate)
            starts = tuple(
                max(a, b) for a, b in zip(page_region.starts, requested.starts)
            )
            stops = tuple(
                min(a, b) for a, b in zip(page_region.stops, requested.stops)
            )
            if any(start >= stop for start, stop in zip(starts, stops)):
                continue
            page_slices = tuple(
                slice(start - page_start, stop - page_start)
                for start, stop, page_start in zip(
                    starts, stops, page_region.starts
                )
            )
            out_slices = tuple(
                slice(start - req_start, stop - req_start)
                for start, stop, req_start in zip(
                    starts, stops, requested.starts
                )
            )
            result[out_slices] = page_payload[page_slices]
        return result

    def commit(self) -> CommitResult:
        started_ns = monotonic_ns()
        try:
            with self.runtime._metadata_lock:
                result = self._commit_locked()
        except BaseException as exc:
            self.runtime._record_resource_event(
                "commit",
                object_id=self.object_id,
                logical_version=str(self.base_manifest.generation),
                transaction_id=self.transaction_id,
                start_ns=started_ns,
                end_ns=monotonic_ns(),
                status="failed",
                reason=type(exc).__name__,
                metadata={"error": str(exc)},
            )
            raise
        self.runtime._record_resource_event(
            "commit",
            object_id=self.object_id,
            logical_version=str(result.generation),
            transaction_id=self.transaction_id,
            bytes=result.published_payload_bytes,
            start_ns=started_ns,
            end_ns=monotonic_ns(),
            status="committed" if result.committed else "noop",
            metadata={
                "changed_pages": result.changed_pages,
                "reused_pages": result.reused_pages,
                "candidate_payload_bytes_written": result.candidate_payload_bytes_written,
                "cleanup_error_count": len(result.cleanup_errors),
            },
        )
        return result

    def _prepare_versions(self) -> PreparedCommit:
        """Create unreferenced candidate metadata for this transaction."""
        self._ensure_open()
        new_generation = self.base_manifest.generation + 1
        new_segment_id = self.base_segment.segment_id
        page_entries = []
        created_page_versions = []
        segment_version_id = None
        manifest_id = None
        changed_pages = 0
        reused_pages = 0
        packed = isinstance(self._staged_pages, PackedStagingStore)
        published_payload_bytes = 0
        staged_keys = self._staged_pages.keys()
        incremental = (self.descriptor == self.base_descriptor
                       and len(self.base_segment.page_map) == self.descriptor.page_count)

        try:
            # A balanced tree has at most bit_length(N) nodes per path.
            # Charge a conservative bound before constructing any new nodes.
            n = self.descriptor.page_count
            nodes = min(n, len(staged_keys) * n.bit_length()) if incremental else n
            requested = nodes + len(staged_keys) + 2 + int(self.object_id in self.runtime._unpublished_roots)
            if self._completion is not None:
                self._completion.consume_publish(requested)
            check_metadata_room(self.runtime, requested)
            if packed:
                self._staged_pages.seal()
            if incremental:
                from .metadata import PageKey
                from .page_resolver import PageInfo
                pages = (PageInfo(PageKey(self.object_id, new_segment_id, q),
                                  self.descriptor.page_valid_region(q)) for q in staged_keys)
            else:
                pages = PageResolver.enumerate_pages(self.object_id, new_segment_id, self.descriptor)
            for page_info in pages:
                coordinate = page_info.page_key.coordinate
                if self._staged_pages.contains(coordinate):
                    staged = (self._staged_pages.extent(coordinate) if packed
                              else self._staged_pages.get(coordinate))
                    page_version = PageVersion(
                        page_version_id=f"page-version-{uuid4().hex}",
                        page_key=page_info.page_key,
                        content_generation=new_generation,
                        valid_region=page_info.valid_region,
                        dtype=self.descriptor.dtype,
                        content_checksum=staged.checksum if packed else content_checksum(staged),
                    )
                    self.runtime.lifecycle.register_page_version(
                        page_version.page_version_id, pending=True
                    )
                    created_page_versions.append(page_version)
                    self.runtime.page_version_store.put(page_version)
                    if packed:
                        self.runtime.disk_store.adopt_extent(page_version, staged)
                        published_payload_bytes += staged.length
                    else:
                        self.runtime.page_store.create_page(page_version, staged)
                    page_entries.append(
                        (page_info.page_key, page_version.page_version_id)
                    )
                    changed_pages += 1
                    continue

                if (self.descriptor.page_shape != self.base_descriptor.page_shape
                        or self.descriptor.layout != self.base_descriptor.layout):
                    raise RuntimeError("Relayout Page must have a staged payload")

                old_page_version_id = self.base_segment.page_map.get(page_info.page_key)
                if old_page_version_id is None:
                    raise RuntimeError(
                        f"new logical Page {coordinate} has no staged payload"
                    )
                old_page_version = self.runtime.page_version_store.get(
                    old_page_version_id
                )
                if (
                    old_page_version.valid_region != page_info.valid_region
                    or old_page_version.dtype != self.descriptor.dtype
                ):
                    raise RuntimeError(
                        f"Page {coordinate} changed geometry but was not staged"
                    )
                page_entries.append((page_info.page_key, old_page_version_id))
                reused_pages += 1

            if incremental:
                new_page_map = self.base_segment.page_map.replace_existing(dict(page_entries))
                reused_pages = len(new_page_map) - changed_pages
            else:
                new_page_map = PageMap(tuple(page_entries))
            new_segment = SegmentVersion(
                segment_version_id=f"segment-version-{uuid4().hex}",
                shape=self.descriptor.shape,
                layout_epoch=self.descriptor.layout.layout_epoch,
                page_map=new_page_map,
                segment_id=new_segment_id,
                descriptor=self.descriptor,
            )
            self.runtime.manifest_store.put_segment(new_segment)
            segment_version_id = new_segment.segment_version_id

            new_manifest = Manifest(
                manifest_id=f"manifest-{uuid4().hex}",
                object_id=self.object_id,
                generation=new_generation,
                parent_manifest_id=self.base_manifest.manifest_id,
                segment_version_id=segment_version_id,
            )
            self.runtime.manifest_store.put_manifest(new_manifest)
            manifest_id = new_manifest.manifest_id
        except Exception:
            self._discard_versions(created_page_versions, segment_version_id, manifest_id)
            raise

        return PreparedCommit(
            manifest=new_manifest,
            segment=new_segment,
            page_versions=tuple(created_page_versions),
            changed_pages=changed_pages,
            reused_pages=reused_pages,
            published_payload_bytes=published_payload_bytes,
            base_segment_version_id=(self.base_segment.segment_version_id if incremental else None),
        )

    def _discard_versions(self, page_versions, segment_version_id, manifest_id) -> None:
        if manifest_id is not None:
            self.runtime.manifest_store.delete_manifest(manifest_id)
        if segment_version_id is not None:
            self.runtime.manifest_store.delete_segment(segment_version_id)
        for page_version in reversed(page_versions):
            self.runtime.page_store.discard_page_version(page_version.page_version_id)
            self.runtime.page_version_store.delete(page_version.page_version_id)
            self.runtime.lifecycle.forget_unpublished(page_version.page_version_id)

    def _release_pending_best_effort(self, page_versions) -> None:
        """Crash path: cleanup must never mask the injected failure."""
        for page_version in page_versions:
            try:
                self.runtime.lifecycle.release_pending(page_version.page_version_id)
            except RuntimeError:
                # The pending flag was already released; nothing to undo.
                continue

    def _discard_prepared(self, prepared: PreparedCommit | None) -> None:
        if prepared is None:
            return
        self._discard_versions(
            prepared.page_versions, prepared.segment.segment_version_id,
            prepared.manifest.manifest_id,
        )

    def _commit_locked(self) -> CommitResult:
        self._ensure_open()
        if self._completion is not None:
            self._completion.validate_coverage(self)
        new_object = self.object_id in self.runtime._unpublished_roots
        if not new_object and not self._staged_pages and self.descriptor == self.base_descriptor:
            return CommitResult(
                manifest_id=self.base_manifest.manifest_id,
                generation=self.base_manifest.generation,
                changed_pages=0,
                reused_pages=len(self.base_segment.page_map),
                committed=False,
                cleanup_errors=self._finish_commit(),
            )

        prepared = None
        journal_committed = False
        try:
            prepared = self._prepare_versions()
            # Durable commit protocol, in this order:
            #   1. re-validate the baseline (still under the commit lock),
            #   2. fsync candidate data, then append page/segment/manifest/root
            #      records to the journal — the durable commit point,
            #   3. switch the visibility root in memory.
            # Validating first means a Transaction that lost a write race fails
            # before the journal records its Root: no recoverable trace, no
            # candidate Pages deleted underneath a Root that claims them.
            self.runtime._validate_commit_baseline(
                self.object_id, self.base_manifest.manifest_id, new_object=new_object,
            )
            self.runtime._record_durable_commit(prepared, self.object_id)
            journal_committed = self.runtime._durability is not None
            self.runtime._publish_prepared_root(
                self.object_id, self.base_manifest.manifest_id,
                prepared.manifest_id, new_object=new_object,
            )
        except BaseException as error:
            if journal_committed or self.runtime._durability_crashed():
                # Never discard backing data after the durable decision or an
                # ambiguous append. A reopen is required before another write.
                self._published = True
                if journal_committed:
                    self.runtime._durability.crashed = True
                    add_note = getattr(error, "add_note", None)
                    if add_note is not None:
                        add_note("Durable commit recorded; reopen before retrying")
                # A simulated crash leaves on-disk state exactly as it was.
                # Pending flags are process-local, so releasing them is safe.
                if prepared is not None:
                    self._release_pending_best_effort(prepared.page_versions)
                try:
                    self._close()
                except BaseException as cleanup:
                    add_note = getattr(error, "add_note", None)
                    if add_note is not None:
                        add_note(f"Transaction cleanup remains incomplete: {cleanup}")
                raise
            try:
                self._discard_prepared(prepared)
            finally:
                self._close()
            raise

        # The root switch is the commit point. Cleanup errors must not make
        # callers retry a write that has already published.
        self._published = True
        adoption_errors = []
        checkpoint_error = self.runtime._maybe_durable_checkpoint()
        if checkpoint_error is not None:
            adoption_errors.append(f"post-publication checkpoint: {checkpoint_error}")
        if self.runtime.retain_backed_outputs and self.runtime.device_residency is not None:
            try:
                adoption_errors.extend(self.runtime.device_residency._adopt_backed_candidates(
                    self.transaction_id,
                    prepared.page_versions,
                    layout_epoch=prepared.segment.layout_epoch,
                    stage_receipts={
                        coordinate: self._staged_pages.receipt(coordinate)
                        for coordinate in self._staged_pages.keys()
                        if hasattr(self._staged_pages, "receipt")
                    },
                ))
            except Exception as exc:
                adoption_errors.append(f"candidate adoption: {type(exc).__name__}: {exc}")
        return CommitResult(
            manifest_id=prepared.manifest_id,
            generation=prepared.manifest.generation,
            changed_pages=prepared.changed_pages,
            reused_pages=prepared.reused_pages,
            committed=True,
            candidate_payload_bytes_written=getattr(self._staged_pages, "payload_bytes_written", 0),
            published_payload_bytes=prepared.published_payload_bytes,
            cleanup_errors=self._finish_commit(
                [page.page_version_id for page in prepared.page_versions],
                initial_errors=adoption_errors,
            ),
        )

    def _finish_commit(self, page_version_ids=(), *, initial_errors=()) -> tuple[str, ...]:
        errors = list(self._candidate_cleanup_errors)
        errors.extend(initial_errors)
        for page_version_id in page_version_ids:
            try:
                self.runtime.lifecycle.release_pending(page_version_id)
            except Exception as exc:
                errors.append(f"release pending Page {page_version_id}: {type(exc).__name__}: {exc}")
        if self.runtime.device_residency is not None:
            try:
                self.runtime.device_residency._discard_transaction_candidates(
                    self.transaction_id, wait=True
                )
            except Exception as exc:
                errors.append(
                    f"discard transaction candidates: {type(exc).__name__}: {exc}"
                )
        try:
            self._close()
        except Exception as exc:
            errors.append(f"close transaction: {type(exc).__name__}: {exc}")
        return tuple(errors)

    def rollback(self):
        started_ns = monotonic_ns()
        was_published = self._published
        try:
            self._ensure_open(for_rollback=True)
            if self._device_pipeline is not None:
                self._device_pipeline.close()
                self._device_pipeline = None
            if self._device_candidate is not None:
                self._device_candidate.discard()
            if self._device_tile_cleanup is not None:
                self._device_tile_cleanup.close()
                self._device_tile_cleanup = None
            if not self._published:
                self._staged_pages.clear()
            if self.runtime.device_residency is not None:
                self.runtime.device_residency._discard_transaction_candidates(
                    self.transaction_id, wait=True
                )
            self._close()
        except BaseException as exc:
            if not was_published:
                self.runtime._record_resource_event(
                    "abort",
                    object_id=self.object_id,
                    logical_version=str(self.base_manifest.generation),
                    transaction_id=self.transaction_id,
                    start_ns=started_ns,
                    end_ns=monotonic_ns(),
                    status="failed",
                    reason=type(exc).__name__,
                    metadata={"error": str(exc)},
                )
            raise
        if not was_published:
            self.runtime._record_resource_event(
                "abort",
                object_id=self.object_id,
                logical_version=str(self.base_manifest.generation),
                transaction_id=self.transaction_id,
                start_ns=started_ns,
                end_ns=monotonic_ns(),
                status="aborted",
            )

    def _close(self):
        if self._closed:
            return
        # Cleanup steps are independent: a staging-directory failure must not
        # leave the base Snapshot pinned after the visibility root has committed.
        errors = []
        residency_clean = True
        if self.runtime.device_residency is not None:
            try:
                self.runtime.device_residency._discard_transaction_candidates(
                    self.transaction_id, wait=True
                )
            except BaseException as exc:
                residency_clean = False
                errors.append(exc)
        try:
            self._staged_pages.close()
        except BaseException as exc:
            errors.append(exc)
        try:
            self.base_snapshot.close()
        except BaseException as exc:
            errors.append(exc)
        staging_closed = bool(getattr(
            self._staged_pages, "closed", getattr(self._staged_pages, "_closed", False)
        ))
        if residency_clean and staging_closed and self.base_snapshot.closed:
            if self._completion is not None:
                self._completion.close()
                self._completion = None
            self._closed = True
        if errors:
            primary = errors[0]
            for extra in errors[1:]:
                add_note = getattr(primary, "add_note", None)
                if add_note is not None:
                    add_note(f"Additional transaction cleanup failure: {extra}")
            raise primary

    @property
    def staging_disk_bytes(self) -> int:
        return int(getattr(self._staged_pages, "disk_bytes", self._staged_pages.used_bytes))

    @property
    def staging_max_page_buffer_bytes(self) -> int:
        return self._staged_pages.max_materialized_page_bytes

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._closed:
            try:
                self.rollback()
            except BaseException as cleanup:
                if exc is None:
                    raise
                add_note = getattr(exc, "add_note", None)
                if add_note is not None:
                    add_note(f"Transaction rollback remains incomplete: {cleanup}")
        return False
