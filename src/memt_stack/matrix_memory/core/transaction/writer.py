# 事务写路径：区域覆盖、稀疏写、追加、resize 与 relayout 的私有暂存。

from __future__ import annotations

from math import prod

import numpy as np

from ..._internal import check_metadata_room, host_window
from ...errors import (
    DataCorruption,
    ResourceBudgetExceeded,
    StreamingPlanError,
)
from ...storage.staging import PackedStagingStore
from ..descriptor import MatrixDescriptor
from ..metadata import PageKey
from ..page_resolver import PageResolver
from ..region import Region


class WriterMixin:
    """Transaction 的私有工作版本写入操作。"""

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
        from ...device.residency import _BackedCandidateKey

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
            from ..managed import _page_bytes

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
            from ..managed import _page_bytes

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
