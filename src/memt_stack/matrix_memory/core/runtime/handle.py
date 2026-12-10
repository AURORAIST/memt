# MemoryHandle：矩阵对象的读取、快照、CPU/设备 Page 租约与事务入口。

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...device.residency import PageDeviceLease
from ...errors import (
    DataCorruption,
    GroupBoundObjectError,
    RuntimeClosed,
    SnapshotClosed,
    SnapshotObjectMismatch,
)
from ..descriptor import MatrixDescriptor
from ..metadata import PageKey
from ..page_resolver import PageResolver
from ..region import Region
from ..snapshot import Snapshot

if TYPE_CHECKING:
    from .runtime import Runtime


class MemoryHandle:
    def __init__(self, runtime: Runtime, object_id: str):
        self._runtime = runtime
        self.object_id = object_id
        self._closed = False

    def _ensure_open(self):
        self._runtime._ensure_open()
        if self._closed:
            raise RuntimeClosed("MemoryHandle is closed")

    def _validate_snapshot(self, snapshot):
        if not isinstance(snapshot, Snapshot):
            raise TypeError("snapshot must be a Snapshot created by this Runtime")
        if snapshot.closed:
            raise SnapshotClosed("Snapshot has been closed")
        if (snapshot.runtime_id != self._runtime.runtime_id
                or snapshot.object_id != self.object_id):
            raise SnapshotObjectMismatch("Snapshot does not belong to this MemoryObject")
        if not self._runtime.snapshot_manager.is_active(snapshot):
            raise SnapshotClosed("Snapshot is not registered as active in this Runtime")

    def descriptor(self, snapshot=None) -> MatrixDescriptor:
        self._ensure_open()
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            self._validate_snapshot(snap)
            manifest = self._runtime.manifest_store.get_manifest(snap.manifest_id)
            segment = self._runtime.manifest_store.get_segment(manifest.segment_version_id)
            return segment.require_descriptor()
        finally:
            if owns_snapshot:
                snap.close()

    def begin_transaction(self):
        self._ensure_open()
        if self.object_id not in self._runtime._unpublished_roots:
            record = self._runtime.object_store.get(self.object_id)
            if record.group_id is not None:
                raise GroupBoundObjectError(
                    f"object {self.object_id} belongs to group {record.group_id}; "
                    "use GroupHandle.transaction() instead"
                )
        from ..transaction import Transaction
        return Transaction(self._runtime, self)

    def snapshot(self):
        self._ensure_open()
        with self._runtime._metadata_lock:
            provisional = self._runtime._unpublished_roots.get(self.object_id)
            manifest_id = (provisional if provisional is not None
                           else self._runtime._resolve_manifest_id(self.object_id))
            manifest = self._runtime.manifest_store.get_manifest(
                manifest_id
            )
            return self._runtime.snapshot_manager.open(
                self.object_id, manifest.manifest_id, manifest.generation
            )

    def _resolve_page_version(self, coordinate, snapshot):
        if snapshot.closed:
            raise SnapshotClosed("Snapshot has been closed")
        self._validate_snapshot(snapshot)
        manifest = self._runtime.manifest_store.get_manifest(snapshot.manifest_id)
        segment = self._runtime.manifest_store.get_segment(manifest.segment_version_id)
        descriptor = segment.require_descriptor()
        coordinate = tuple(coordinate)
        if len(coordinate) != descriptor.rank:
            raise ValueError("Page coordinate rank does not match matrix rank")
        grid = descriptor.page_grid
        if any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= limit
            for index, limit in zip(coordinate, grid)
        ):
            raise IndexError(
                f"Page coordinate {coordinate} is outside page grid {grid}"
            )
        key = PageKey(self.object_id, segment.segment_id, coordinate)
        page_version_id = segment.page_map.require(key)
        page_version = self._runtime.page_version_store.get(page_version_id)
        if page_version.page_key != key:
            raise DataCorruption(f"PageMap key does not match PageVersion {page_version_id}")
        if page_version.dtype != descriptor.dtype:
            raise DataCorruption(
                f"PageVersion dtype {page_version.dtype} != descriptor dtype {descriptor.dtype}"
            )
        if page_version.valid_region != descriptor.page_valid_region(coordinate):
            raise DataCorruption(f"PageVersion valid region mismatch for {page_version_id}")
        return page_version

    def lease_page(self, coordinate, snapshot=None, owner="user"):
        """Acquire a CPU PageLease for one logical Page in a Snapshot."""
        self._ensure_open()
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return self._runtime._lease_page_version(page_version, owner)
        finally:
            if owns_snapshot:
                snap.close()

    def prefetch_device_page(self, coordinate, snapshot=None):
        """Synchronously materialize a PageVersion in the attached DevicePool."""
        self._ensure_open()
        manager = self._runtime.device_residency
        if manager is None:
            raise RuntimeError("no DevicePool is attached; call Runtime.attach_device_pool()")
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return manager.prefetch(page_version)
        finally:
            if owns_snapshot:
                snap.close()

    def lease_device_page(
        self, coordinate, snapshot=None, owner="device-kernel"
    ) -> PageDeviceLease:
        """Acquire a PageLease + DeviceLease for GPU use of one immutable Page."""
        self._ensure_open()
        manager = self._runtime.device_residency
        if manager is None:
            raise RuntimeError("no DevicePool is attached; call Runtime.attach_device_pool()")
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return manager.lease_page(page_version, owner=owner)
        finally:
            if owns_snapshot:
                snap.close()

    def lease_device_page_async(
        self, coordinate, snapshot=None, *, staging_pool, copy_stream, owner="device-prefetch"
    ) -> PageDeviceLease:
        """Acquire a PageDeviceLease while uploading its replica on a copy Stream."""
        self._ensure_open()
        manager = self._runtime.device_residency
        if manager is None:
            raise RuntimeError("no DevicePool is attached; call Runtime.attach_device_pool()")
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return manager.lease_page_async(
                    page_version,
                    staging_pool=staging_pool,
                    copy_stream=copy_stream,
                    owner=owner,
                )
        finally:
            if owns_snapshot:
                snap.close()

    def read_device_page(self, coordinate, snapshot=None) -> np.ndarray:
        """Synchronously read back a verified copy of a device-resident Page."""
        self._ensure_open()
        manager = self._runtime.device_residency
        if manager is None:
            raise RuntimeError("no DevicePool is attached; call Runtime.attach_device_pool()")
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return manager.readback(page_version)
        finally:
            if owns_snapshot:
                snap.close()

    def evict_device_page(self, coordinate, snapshot=None) -> bool:
        """Evict only the device cache replica; logical PageVersion data remains intact."""
        self._ensure_open()
        manager = self._runtime.device_residency
        if manager is None:
            raise RuntimeError("no DevicePool is attached; call Runtime.attach_device_pool()")
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            with self._runtime._metadata_lock:
                page_version = self._resolve_page_version(coordinate, snap)
                return manager.evict(page_version.page_version_id)
        finally:
            if owns_snapshot:
                snap.close()

    def iter_pages(self, region: Region | None = None, snapshot=None):
        """Yield (global Page intersection Region, payload) without assembling the matrix.

        The yielded payload is a caller-owned copy. If no Snapshot is supplied,
        this generator owns and closes one after exhaustion or explicit close.
        """
        self._ensure_open()
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            if snap.closed:
                raise SnapshotClosed("Snapshot has been closed")
            if snap.runtime_id != self._runtime.runtime_id:
                raise SnapshotObjectMismatch("Snapshot belongs to another Runtime")
            if snap.object_id != self.object_id:
                raise SnapshotObjectMismatch("Snapshot belongs to another MemoryObject")

            manifest = self._runtime.manifest_store.get_manifest(snap.manifest_id)
            if manifest.object_id != self.object_id:
                raise SnapshotObjectMismatch("Manifest belongs to another MemoryObject")
            segment = self._runtime.manifest_store.get_segment(
                manifest.segment_version_id
            )
            descriptor = segment.require_descriptor()
            requested = Region.full(descriptor.shape) if region is None else region
            if requested.rank != descriptor.rank:
                raise ValueError("read Region rank does not match MatrixDescriptor")
            requested.validate_within(descriptor.shape)

            fragments = PageResolver.iter_resolve(
                self.object_id, segment.segment_id, requested, descriptor
            )
            for fragment in fragments:
                page_version_id = segment.page_map.require(fragment.page_key)
                page_version = self._runtime.page_version_store.get(page_version_id)
                if page_version.page_key != fragment.page_key:
                    raise DataCorruption(
                        f"PageMap key does not match PageVersion {page_version_id}"
                    )
                if page_version.dtype != descriptor.dtype:
                    raise DataCorruption(
                        f"PageVersion dtype {page_version.dtype} != descriptor dtype {descriptor.dtype}"
                    )
                expected_valid_region = descriptor.page_valid_region(
                    fragment.page_key.coordinate
                )
                if page_version.valid_region != expected_valid_region:
                    raise DataCorruption(
                        f"PageVersion valid region mismatch for {page_version_id}"
                    )
                with self._runtime._lease_page_version(
                    page_version, owner="iter_pages"
                ) as lease:
                    page_payload = lease.read()
                    local = fragment.page_local_region
                    slices = tuple(
                        slice(start, stop)
                        for start, stop in zip(local.starts, local.stops)
                    )
                    payload = np.array(
                        page_payload[slices], copy=True, order="C"
                    )
                yield fragment.global_region, payload
        finally:
            if owns_snapshot:
                snap.close()

    def read(self, region: Region | None = None, snapshot=None) -> np.ndarray:
        self._ensure_open()
        owns_snapshot = snapshot is None
        snap = self.snapshot() if owns_snapshot else snapshot
        try:
            descriptor = self.descriptor(snapshot=snap)
            requested = Region.full(descriptor.shape) if region is None else region
            if requested.rank != descriptor.rank:
                raise ValueError("read Region rank does not match MatrixDescriptor")
            requested.validate_within(descriptor.shape)

            if self._runtime.budget is not None:
                from collections import OrderedDict

                from ...errors import ResourceBudgetExceeded
                from ..region_execution import read_into

                scratch = max(1, min(64 << 10, self._runtime._host_window // 4))
                if requested.size * descriptor.itemsize + scratch > self._runtime._host_window:
                    raise ResourceBudgetExceeded("read exceeds the Host window; use smaller regions or iter_pages()")
                output = np.empty(requested.shape, dtype=np.dtype(descriptor.dtype))
                read_into(
                    self, snap, descriptor, requested, output, OrderedDict(), scratch,
                    verification=self._runtime.page_store.verification,
                )
                return output
            output = np.empty(requested.shape, dtype=np.dtype(descriptor.dtype))
            for global_region, payload in self.iter_pages(requested, snapshot=snap):
                output_slices = tuple(
                    slice(start - request_start, stop - request_start)
                    for start, stop, request_start in zip(
                        global_region.starts, global_region.stops, requested.starts
                    )
                )
                output[output_slices] = payload
            return output
        finally:
            if owns_snapshot:
                snap.close()

    def close(self):
        self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
