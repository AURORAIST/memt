"""Snapshot-bound, lazy PageVersion footprints for VABP."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from math import prod
from typing import Iterator

import numpy as np

from ...adapters.contract import MemoryDescriptor
from ...core.metadata import PageKey
from ...errors import DataCorruption
from ..batch.task import BatchSpec


@dataclass(frozen=True)
class PageVersionFootprint:
    """The immutable identity and transfer size of one logical Page version."""

    runtime_id: str
    page_version_id: str
    object_id: str
    coordinate: tuple[int, ...]
    content_generation: int
    dtype: str
    shape: tuple[int, ...]
    nbytes: int

    @property
    def key(self) -> tuple[str, str]:
        return self.runtime_id, self.page_version_id


@dataclass(frozen=True)
class ObjectReadFootprint:
    """A lazy view over the existing immutable PageMap of one Snapshot."""

    runtime: object
    handle: object
    snapshot: object
    descriptor: object
    segment_id: str
    page_map: object

    @property
    def object_id(self) -> str:
        return self.handle.object_id

    def _page_footprint(self, key: PageKey, page_version_id: str):
        if self.snapshot.closed:
            raise RuntimeError("the Snapshot backing this footprint has been released")
        if key.object_id != self.object_id or key.segment_id != self.segment_id:
            raise DataCorruption("PageMap contains a key outside its bound object/segment")
        page_version = self.runtime.page_version_store.get(page_version_id)
        if page_version.page_key != key:
            raise DataCorruption(
                f"PageMap key does not match PageVersion {page_version_id}"
            )
        if page_version.dtype != self.descriptor.dtype:
            raise DataCorruption(
                f"PageVersion dtype {page_version.dtype} != descriptor dtype "
                f"{self.descriptor.dtype}"
            )
        expected_region = self.descriptor.page_valid_region(key.coordinate)
        if page_version.valid_region != expected_region:
            raise DataCorruption(
                f"PageVersion valid region mismatch for {page_version_id}"
            )
        shape = tuple(page_version.valid_region.shape)
        dtype = np.dtype(self.descriptor.dtype)
        return PageVersionFootprint(
            runtime_id=self.runtime.runtime_id,
            page_version_id=page_version.page_version_id,
            object_id=self.object_id,
            coordinate=tuple(key.coordinate),
            content_generation=page_version.content_generation,
            dtype=page_version.dtype,
            shape=shape,
            nbytes=int(prod(shape) * dtype.itemsize),
        )

    def page_at(self, coordinate) -> PageVersionFootprint:
        """Resolve one logical Page coordinate to its immutable PageVersion."""
        key = PageKey(self.object_id, self.segment_id, tuple(coordinate))
        page_version_id = self.page_map.get(key)
        if page_version_id is None:
            raise DataCorruption(f"PageMap has no entry for coordinate {tuple(coordinate)}")
        return self._page_footprint(key, page_version_id)

    def iter_pages(self) -> Iterator[PageVersionFootprint]:
        """Resolve PageVersion metadata on demand; do not copy the PageMap."""
        for key, page_version_id in self.page_map.entries:
            yield self._page_footprint(key, page_version_id)


@dataclass(frozen=True)
class TaskFootprint:
    """Read footprint for a task, bound to batch-admission Snapshots."""

    task_id: str
    read_mode: str
    object_reads: tuple[ObjectReadFootprint, ...] = ()
    deferred_object_ids: tuple[str, ...] = ()
    estimated_cold_bytes: int = 0

    @property
    def deferred(self) -> bool:
        return self.read_mode == "after_dependencies"

    def iter_pages(self) -> Iterator[PageVersionFootprint]:
        if self.deferred:
            raise RuntimeError(
                f"task {self.task_id!r} reads after dependencies; its PageVersions "
                "must be bound after predecessor commits"
            )
        seen = set()
        for object_read in self.object_reads:
            for page in object_read.iter_pages():
                if page.key not in seen:
                    seen.add(page.key)
                    yield page

    def iter_tile_pages(self, access_plan):
        """Yield the exact input PageVersions in GMMR AccessPlan Tile order."""
        if self.deferred:
            raise RuntimeError(
                f"task {self.task_id!r} has no PageVersion IDs until dependencies commit"
            )
        for tile in access_plan.iter_tiles(reverse=False):
            pages = []
            seen = set()
            for object_read in self.object_reads:
                page = object_read.page_at(tile.coordinate)
                if page.key not in seen:
                    seen.add(page.key)
                    pages.append(page)
            yield tile, tuple(pages)


class BatchBindings:
    """Own admission Snapshots for batch reads and their lazy PageVersion views.

    One Snapshot is captured per distinct source MemoryObject. It remains pinned
    until the last batch-snapshot task using that object has completed and called
    release_task(), or until close() on any failure path.
    """

    def __init__(self, runtime, batch: BatchSpec):
        if not isinstance(batch, BatchSpec):
            raise TypeError("batch must be a BatchSpec")
        self.runtime = runtime
        self.batch = batch
        self._snapshots: dict[str, object] = {}
        self._task_snapshots: dict[tuple[str, str], object] = {}
        self._task_objects: dict[str, tuple[str, ...]] = {}
        self._remaining_by_object: dict[str, int] = {}
        self._footprints: dict[str, TaskFootprint] = {}
        self._closed = False
        try:
            with runtime._metadata_lock:
                runtime._ensure_open()
                for task in batch.tasks:
                    for handle in task.sources:
                        self._validate_handle(handle)
                    if task.destination is not None:
                        self._validate_handle(task.destination)
                    if task.read_mode != "batch_snapshot":
                        self._task_objects[task.task_id] = ()
                        continue

                    object_ids = tuple(dict.fromkeys(
                        handle.object_id for handle in task.sources
                    ))
                    self._task_objects[task.task_id] = object_ids
                    for object_id in object_ids:
                        self._remaining_by_object[object_id] = (
                            self._remaining_by_object.get(object_id, 0) + 1
                        )
                    for handle in task.sources:
                        object_id = handle.object_id
                        snapshot = self._snapshots.get(object_id)
                        if snapshot is None:
                            snapshot = handle.snapshot()
                            self._snapshots[object_id] = snapshot
                        self._task_snapshots[(task.task_id, object_id)] = snapshot

                object_cache: dict[tuple[str, str], ObjectReadFootprint] = {}
                for task in batch.tasks:
                    if task.adapter_contract is not None and task.kind != "update":
                        # Update operators bind against the post-dependency
                        # destination/source descriptors at Runtime dispatch.
                        # Static adapter shape checks here would reject a valid
                        # predecessor resize or relayout before it can publish.
                        for handle in task.sources:
                            snapshot = (
                                None if task.read_mode == "after_dependencies"
                                else self._task_snapshots[(task.task_id, handle.object_id)]
                            )
                            self._validate_adapter_binding(task, handle, snapshot)
                        if task.destination is not None:
                            destination_snapshot = next(
                                (
                                    self._task_snapshots[(task.task_id, task.destination.object_id)]
                                    for handle in task.sources
                                    if handle.object_id == task.destination.object_id
                                    and task.read_mode == "batch_snapshot"
                                ),
                                None,
                            )
                            self._validate_adapter_binding(
                                task, task.destination, destination_snapshot,
                                destination=(task.kind != "update"),
                            )
                    if task.read_mode == "after_dependencies":
                        unique_handles = {}
                        for handle in task.sources:
                            unique_handles.setdefault(handle.object_id, handle)
                        cold_bytes = sum(
                            handle.descriptor().logical_nbytes
                            for handle in unique_handles.values()
                        )
                        self._footprints[task.task_id] = TaskFootprint(
                            task_id=task.task_id,
                            read_mode=task.read_mode,
                            deferred_object_ids=tuple(unique_handles),
                            estimated_cold_bytes=cold_bytes,
                        )
                        continue

                    reads = []
                    seen_objects = set()
                    for handle in task.sources:
                        object_id = handle.object_id
                        if object_id in seen_objects:
                            continue
                        seen_objects.add(object_id)
                        snapshot = self._task_snapshots[(task.task_id, object_id)]
                        cache_key = (object_id, snapshot.manifest_id)
                        read = object_cache.get(cache_key)
                        if read is None:
                            manifest = runtime.manifest_store.get_manifest(snapshot.manifest_id)
                            segment = runtime.manifest_store.get_segment(
                                manifest.segment_version_id
                            )
                            descriptor = segment.require_descriptor()
                            read = ObjectReadFootprint(
                                runtime=runtime,
                                handle=handle,
                                snapshot=snapshot,
                                descriptor=descriptor,
                                segment_id=segment.segment_id,
                                page_map=segment.page_map,
                            )
                            object_cache[cache_key] = read
                        reads.append(read)
                    self._footprints[task.task_id] = TaskFootprint(
                        task_id=task.task_id,
                        read_mode=task.read_mode,
                        object_reads=tuple(reads),
                    )
        except BaseException:
            self.close()
            raise

    def _validate_adapter_binding(
        self, task, handle, snapshot=None, *, destination=False,
    ):
        adapter_descriptor = task.adapter_contract.describe(handle)
        if not isinstance(adapter_descriptor, MemoryDescriptor):
            raise TypeError("adapter contract describe() must return MemoryDescriptor")
        actual = handle.descriptor(snapshot) if snapshot is not None else handle.descriptor()
        if adapter_descriptor.shape != actual.shape:
            raise ValueError(
                f"adapter {adapter_descriptor.name!r} shape {adapter_descriptor.shape} "
                f"does not match MemoryObject shape {actual.shape}"
            )
        if adapter_descriptor.dtype != actual.dtype:
            raise ValueError(
                f"adapter {adapter_descriptor.name!r} dtype {adapter_descriptor.dtype} "
                f"does not match MemoryObject dtype {actual.dtype}"
            )
        if actual.page_shape not in adapter_descriptor.page_shape_candidates:
            raise ValueError(
                f"adapter {adapter_descriptor.name!r} does not accept Page shape "
                f"{actual.page_shape}"
            )
        if destination and "overwrite" not in adapter_descriptor.update_modes:
            raise ValueError(
                f"adapter {adapter_descriptor.name!r} does not declare overwrite support"
            )

    def _validate_handle(self, handle):
        if getattr(handle, "_runtime", None) is not self.runtime:
            raise ValueError("all task handles must belong to the bound Runtime")
        handle._ensure_open()
        if not isinstance(getattr(handle, "object_id", None), str):
            raise TypeError("task handles must expose a string object_id")

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("BatchBindings is closed")

    @property
    def snapshots(self) -> tuple:
        self._ensure_open()
        return tuple(self._snapshots.values())

    def snapshot_for(self, task_id: str, handle):
        """Return the caller-owned admission Snapshot, or None for deferred reads."""
        self._ensure_open()
        task = self.batch.by_id().get(task_id)
        if task is None:
            raise KeyError(task_id)
        if task.read_mode == "after_dependencies":
            return None
        if handle._runtime is not self.runtime:
            raise ValueError("handle belongs to another Runtime")
        try:
            snapshot = self._task_snapshots[(task_id, handle.object_id)]
        except KeyError as exc:
            raise ValueError(
                f"task {task_id!r} has no admission Snapshot for object {handle.object_id}"
            ) from exc
        if snapshot.closed:
            raise RuntimeError(
                f"admission Snapshot for task {task_id!r} has already been released"
            )
        return snapshot

    def footprint_for(self, task_id: str) -> TaskFootprint:
        self._ensure_open()
        try:
            return self._footprints[task_id]
        except KeyError as exc:
            raise KeyError(f"unknown task_id {task_id!r}") from exc

    def release_task(self, task_id: str):
        """Release admission Snapshots whose final planned reader has completed."""
        self._ensure_open()
        if task_id not in self._task_objects:
            raise KeyError(f"unknown task_id {task_id!r}")
        for object_id in self._task_objects.pop(task_id):
            remaining = self._remaining_by_object[object_id] - 1
            if remaining > 0:
                self._remaining_by_object[object_id] = remaining
                continue
            self._remaining_by_object.pop(object_id, None)
            snapshot = self._snapshots.pop(object_id, None)
            if snapshot is not None:
                snapshot.close()
            for key in tuple(self._task_snapshots):
                if key[1] == object_id:
                    self._task_snapshots.pop(key, None)

    def close(self):
        if self._closed:
            return
        first_error = None
        for snapshot in reversed(tuple(self._snapshots.values())):
            try:
                snapshot.close()
            except Exception as exc:
                first_error = first_error or exc
        self._snapshots.clear()
        self._task_snapshots.clear()
        self._remaining_by_object.clear()
        self._task_objects.clear()
        self._closed = True
        if first_error is not None:
            raise first_error

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


class VersionAwareCostModel:
    """Estimate DevicePool uploads with PageVersion identity and an LRU model.

    With task admissions, the model walks each GMMR AccessPlan in execution
    order and simulates cache hits/evictions without mutating PageResidencyManager.
    Existing LRU order is observed through its read-only snapshot hook. Unknown
    in-flight/foreign allocations are treated as opaque occupancy, which may
    overestimate misses rather than invent hits.

    Without admissions, a compatibility estimator remains available for
    isolated footprint inspection.
    """

    def __init__(self, bindings: BatchBindings, *, admissions=None):
        if not isinstance(bindings, BatchBindings):
            raise TypeError("bindings must be BatchBindings")
        bindings._ensure_open()
        self.bindings = bindings
        self.runtime = bindings.runtime
        self.manager = self.runtime.device_residency
        self.admissions = admissions
        self.capacity_bytes = (
            0 if self.manager is None else self.manager.capacity_bytes
        )
        self._assumed_resident: set[tuple[str, str]] = set()
        self._occupied_bytes = (
            0 if self.manager is None else self.manager.stats().resident_bytes
        )

        self._lru = OrderedDict()
        self._resident_bytes = 0
        self._opaque_resident_bytes = 0
        self._opaque_pool_bytes = 0
        if self.manager is not None and admissions is not None:
            manager_stats = self.manager.stats()
            for page_version_id, byte_length in self.manager._lru_snapshot():
                key = (self.runtime.runtime_id, page_version_id)
                self._lru[key] = byte_length
                self._resident_bytes += byte_length
            self._opaque_resident_bytes = max(
                0, manager_stats.resident_bytes - self._resident_bytes
            )
            pool_allocated = self.runtime.device_pool.stats().allocated_bytes
            self._opaque_pool_bytes = max(
                0, pool_allocated - manager_stats.resident_bytes
            )

    def _is_resident(self, page: PageVersionFootprint) -> bool:
        if page.key in self._assumed_resident:
            return True
        if self.manager is None:
            return False
        return self.manager.get_replica(page.page_version_id) is not None

    def _task_capacity(self, access_plan) -> int:
        input_live = sum(access_plan.max_input_page_bytes)
        transient = max(0, access_plan.minimum_pool_bytes - input_live)
        pool_available = (
            access_plan.pool_capacity_bytes
            - transient
            - self._opaque_pool_bytes
        )
        return max(
            0,
            min(access_plan.residency_capacity_bytes, pool_available),
        )

    def _simulate_accesses(self, task, *, commit: bool) -> int:
        footprint = self.bindings.footprint_for(task.task_id)
        if footprint.deferred:
            return footprint.estimated_cold_bytes
        admission = self.admissions[task.task_id]
        access_plan = admission.access_plan
        capacity = self._task_capacity(access_plan)

        lru = self._lru if commit else self._lru.copy()
        resident_bytes = self._resident_bytes
        transfer_bytes = 0

        while self._opaque_resident_bytes + resident_bytes > capacity and lru:
            _, reclaimed = lru.popitem(last=False)
            resident_bytes -= reclaimed

        for _, pages in footprint.iter_tile_pages(access_plan):
            pinned = set()
            for page in pages:
                key = page.key
                if key in lru:
                    lru.move_to_end(key)
                    pinned.add(key)
                    continue

                transfer_bytes += page.nbytes
                if page.nbytes > capacity:
                    continue

                while (
                    self._opaque_resident_bytes + resident_bytes + page.nbytes
                    > capacity
                ):
                    victim = next(
                        (candidate for candidate in lru if candidate not in pinned),
                        None,
                    )
                    if victim is None:
                        break
                    reclaimed = lru.pop(victim)
                    resident_bytes -= reclaimed

                if (
                    self._opaque_resident_bytes + resident_bytes + page.nbytes
                    <= capacity
                ):
                    lru[key] = page.nbytes
                    resident_bytes += page.nbytes
                    pinned.add(key)

        if commit:
            self._lru = lru
            self._resident_bytes = resident_bytes
        return transfer_bytes

    def __call__(self, task, completed) -> int:
        footprint = self.bindings.footprint_for(task.task_id)
        if self.manager is None:
            return 0
        if footprint.deferred:
            return footprint.estimated_cold_bytes
        if self.admissions is not None:
            return self._simulate_accesses(task, commit=False)

        transfer_bytes = 0
        for page in footprint.iter_pages():
            if not self._is_resident(page):
                transfer_bytes += page.nbytes
        return transfer_bytes

    def commit(self, task) -> None:
        """Update the simulated residency state after the planner selects a task."""
        if self.manager is None:
            return
        footprint = self.bindings.footprint_for(task.task_id)
        if footprint.deferred:
            return
        if self.admissions is not None:
            self._simulate_accesses(task, commit=True)
            return

        for page in footprint.iter_pages():
            if self._is_resident(page):
                continue
            if (
                page.nbytes <= self.capacity_bytes
                and self._occupied_bytes + page.nbytes <= self.capacity_bytes
            ):
                self._assumed_resident.add(page.key)
                self._occupied_bytes += page.nbytes
