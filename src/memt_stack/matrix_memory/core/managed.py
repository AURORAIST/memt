"""Admission and default dispatch for the standalone Runtime API."""

from math import prod

import numpy as np

from .._internal import (
    build_map_plan,
    build_reduce_plan,
    check_metadata_room,
    check_storage_room,
    executor_uses_cuda,
    host_window,
    staged_store,
)
from ..errors import ResourceBudgetExceeded, StreamingPlanError
from ..execution.overlap import OverlappedStreamingExecutor
from ..execution.streaming import StreamingExecutor, SumReducer
from .descriptor import LayoutDescriptor, MatrixDescriptor
from .page_resolver import PageResolver
from .region import Region


def _slices(region):
    return tuple(slice(a, b) for a, b in zip(region.starts, region.stops))


def _page_bytes(descriptor):
    return prod(min(dim, page) for dim, page in zip(descriptor.shape, descriptor.page_shape)) * descriptor.itemsize


def _default_page_shape(shape, itemsize, budget, window):
    target = max(1, min(256 << 10, budget.device_bytes // 8, window // 4) // itemsize)
    pages = [1] * len(shape)
    for axis in range(len(shape) - 1, -1, -1):
        pages[axis] = min(max(1, shape[axis]), target)
        target = max(1, target // pages[axis])
    return tuple(pages)


def create_matrix(runtime, descriptor, initial_data, chunks, *, tenant_id=None):
    if isinstance(descriptor, MatrixDescriptor):
        array = None if initial_data is None else np.asarray(initial_data)
    else:
        if initial_data is not None or chunks is not None:
            raise TypeError("chunked imports require an explicit MatrixDescriptor")
        array = np.asarray(descriptor)
        pages = _default_page_shape(array.shape, array.itemsize, runtime.budget, host_window(runtime))
        descriptor = MatrixDescriptor(
            array.dtype.name, array.shape, pages,
            LayoutDescriptor("logical-c", tuple(range(array.ndim)), 0),
        )
    if np.dtype(descriptor.dtype).kind not in "biufc":
        raise TypeError("the managed runtime requires a primitive numeric dtype")
    if array is not None and array.shape != descriptor.shape:
        raise ValueError("initial data shape does not match MatrixDescriptor")
    if chunks is not None and array is not None:
        raise ValueError("supply either initial_data or chunks")
    if 3 * _page_bytes(descriptor) > host_window(runtime):
        raise ResourceBudgetExceeded("one logical Page does not fit the Host assembly window")
    check_metadata_room(runtime, 2 * descriptor.page_count + 5)
    check_storage_room(runtime, descriptor.logical_nbytes)

    handle = runtime.create_empty_matrix(descriptor, tenant_id=tenant_id)
    try:
        with handle.begin_transaction() as tx:
            if chunks is None:
                pages = PageResolver.enumerate_pages(handle.object_id, tx.base_segment.segment_id, descriptor)
                for info in pages:
                    region = info.valid_region
                    data = (np.zeros(region.shape, dtype=descriptor.dtype) if array is None
                            else np.asarray(array[_slices(region)], dtype=descriptor.dtype))
                    tx.write(region, data)
            else:
                for region, data in chunks:
                    if not isinstance(region, Region) or region.is_empty:
                        raise ValueError("each import chunk must cover a nonempty logical Page")
                    fragments = PageResolver.iter_resolve(
                        handle.object_id, tx.base_segment.segment_id, region, descriptor,
                    )
                    fragment = next(fragments)
                    coordinate = fragment.page_key.coordinate
                    if (region != descriptor.page_valid_region(coordinate)
                            or next(fragments, None) is not None):
                        raise ValueError("each import chunk must cover exactly one logical Page")
                    if staged_store(tx).contains(coordinate):
                        raise ValueError(f"duplicate import Page {coordinate}")
                    tx.write(region, data)
            tx.commit()
        return handle
    except BaseException:
        if handle.object_id in runtime._unpublished_roots:
            runtime.delete_matrix(handle)
        raise


def create_grouped_matrices(runtime, items):
    """Create several matrices and bind them into one group in a single commit.

    ``items`` is an iterable of ``(MatrixDescriptor, initial_data)`` pairs. The
    whole set is published atomically: every candidate Page is appended to one
    shared pack, the pack is sealed and fsynced once, and a single journal
    append names every Page, Segment, Manifest, the member roots and the group.
    A snapshot with N tensors therefore pays one data fsync and one metadata
    fsync instead of one per matrix plus one for ``begin_group``.

    The durability protocol mirrors :func:`create_matrix` and
    :meth:`Runtime.begin_group`: payloads are durable before the journal names
    them, and the visibility roots switch only after the journal append is
    durable. Returns ``(handles, group_id)``.
    """
    from uuid import uuid4

    from ..storage.metadata_store import GroupRecord, ObjectRecord
    from .metadata import Manifest, PageMap, PageVersion, SegmentVersion

    normalized = []
    for entry in items:
        descriptor, initial_data = entry
        if not isinstance(descriptor, MatrixDescriptor):
            raise TypeError("each item requires an explicit MatrixDescriptor")
        array = None if initial_data is None else np.asarray(initial_data)
        if np.dtype(descriptor.dtype).kind not in "biufc":
            raise TypeError("the managed runtime requires a primitive numeric dtype")
        if array is not None and array.shape != descriptor.shape:
            raise ValueError("initial data shape does not match MatrixDescriptor")
        if 3 * _page_bytes(descriptor) > host_window(runtime):
            raise ResourceBudgetExceeded(
                "one logical Page does not fit the Host assembly window"
            )
        normalized.append((descriptor, array))
    if not normalized:
        raise ValueError("create_grouped_matrices requires at least one matrix")

    total_logical = sum(descriptor.logical_nbytes for descriptor, _ in normalized)
    check_storage_room(runtime, total_logical)
    check_metadata_room(
        runtime, 2 * sum(descriptor.page_count for descriptor, _ in normalized) + 5 * len(normalized)
    )

    with runtime._execution_lock, runtime._metadata_lock:
        runtime._ensure_open()
        # 1. Empty unpublished shells; a failure here unwinds cleanly.
        handles = []
        shells = []  # (handle, object_id, segment_id, descriptor, array)
        try:
            for descriptor, array in normalized:
                handle = runtime.create_empty_matrix(descriptor)
                object_id = handle.object_id
                manifest_id = runtime._unpublished_roots[object_id]
                manifest = runtime.manifest_store.get_manifest(manifest_id)
                segment = runtime.manifest_store.get_segment(
                    manifest.segment_version_id
                )
                shells.append(
                    (handle, object_id, segment.segment_id, descriptor, array)
                )
                handles.append(handle)
        except BaseException:
            for handle in handles:
                _discard_shell(runtime, handle)
            raise

        # 2. Stream every candidate Page into one shared pack, then seal it.
        pack = runtime.disk_store.new_pack()
        page_versions = []  # (PageVersion, PackExtent) in append order
        page_entries = {}  # object_id -> list[(PageKey, page_version_id)]
        pending_page_ids = []
        try:
            for handle, object_id, segment_id, descriptor, array in shells:
                entries = []
                for info in PageResolver.enumerate_pages(
                    object_id, segment_id, descriptor
                ):
                    region = info.valid_region
                    slices = tuple(
                        slice(start, stop)
                        for start, stop in zip(region.starts, region.stops)
                    )
                    payload = (
                        np.zeros(region.shape, dtype=np.dtype(descriptor.dtype))
                        if array is None
                        else np.array(array[slices], copy=True, order="C")
                    )
                    extent = runtime.disk_store.append_to_pack(pack, payload)
                    page_version = PageVersion(
                        page_version_id=f"page-version-{uuid4().hex}",
                        page_key=info.page_key,
                        content_generation=0,
                        valid_region=region,
                        dtype=descriptor.dtype,
                        content_checksum=extent.checksum,
                    )
                    runtime.lifecycle.register_page_version(
                        page_version.page_version_id, pending=True
                    )
                    pending_page_ids.append(page_version.page_version_id)
                    runtime.page_version_store.put(page_version)
                    page_versions.append((page_version, extent))
                    entries.append((info.page_key, page_version.page_version_id))
                page_entries[object_id] = entries
            runtime.disk_store.seal_pack(pack)
            for page_version, extent in page_versions:
                runtime.disk_store.adopt_extent(page_version, extent)
        except BaseException:
            _rollback_candidates(
                runtime,
                pending_page_ids,
                shells,
                pack=pack,
            )
            raise

        # 3. Build the Segment + Manifest for every object and the group record.
        created_segments = []
        created_manifests = []
        roots = []
        members = {}
        group_id = None
        try:
            for handle, object_id, segment_id, descriptor, array in shells:
                segment_version = SegmentVersion(
                    segment_version_id=f"segment-version-{uuid4().hex}",
                    shape=descriptor.shape,
                    layout_epoch=descriptor.layout.layout_epoch,
                    page_map=PageMap(tuple(page_entries[object_id])),
                    segment_id=segment_id,
                    descriptor=descriptor,
                )
                runtime.manifest_store.put_segment(segment_version)
                created_segments.append(segment_version.segment_version_id)
                manifest = Manifest(
                    manifest_id=f"manifest-{uuid4().hex}",
                    object_id=object_id,
                    generation=1,
                    parent_manifest_id=runtime._unpublished_roots[object_id],
                    segment_version_id=segment_version.segment_version_id,
                )
                runtime.manifest_store.put_manifest(manifest)
                created_manifests.append(manifest.manifest_id)
                roots.append((object_id, manifest.manifest_id))
                members[object_id] = manifest.manifest_id
            group_id = f"group-{uuid4().hex}"
            group_record = GroupRecord(
                group_id=group_id,
                generation=0,
                parent_group_id=None,
                members=members,
            )
            runtime.group_store.put(group_record)
        except BaseException:
            _rollback_metadata(
                runtime, created_segments, created_manifests, group_id
            )
            _rollback_candidates(
                runtime, pending_page_ids, shells, pack=pack
            )
            raise

        # 4. One durable journal append covers every Page, root and the group.
        published = False
        durable_committed = False
        created_object_ids = []
        shell_manifest_ids = {
            object_id: runtime._unpublished_roots[object_id]
            for _handle, object_id, _segment_id, _descriptor, _array in shells
        }
        try:
            if runtime._durability is not None:
                runtime._durability.record(
                    runtime.disk_store,
                    pages=[pv for pv, _ in page_versions],
                    segments=[
                        runtime.manifest_store.get_segment(sid)
                        for sid in created_segments
                    ],
                    manifests=[
                        runtime.manifest_store.get_manifest(mid)
                        for mid in created_manifests
                    ],
                    roots=tuple(roots),
                    groups=(group_record,),
                )
                # record() returned only after the journal append and fsync.
                # From this point onward the candidate set is committed and
                # must never be reclaimed by an in-memory publication failure.
                durable_committed = True
            # 5. Switch the in-memory visibility roots, then bind the group.
            for object_id, manifest_id in roots:
                runtime.object_store.create(ObjectRecord(object_id, manifest_id))
                created_object_ids.append(object_id)
                runtime._unpublished_roots.pop(object_id, None)
            for object_id, _ in roots:
                runtime.object_store.bind_group(object_id, group_id)
            published = True
        except BaseException as exc:
            if durable_committed:
                # The durable Group/Root records are authoritative. Fail closed
                # and preserve every candidate so reopening can replay them.
                for page_version_id in pending_page_ids:
                    runtime.lifecycle.release_pending(page_version_id)
                raise runtime._fail_closed_after_journal(
                    "grouped matrix creation"
                ) from exc
            if runtime._durability is not None and runtime._durability.crashed:
                # The journal tail is unknown: keep the candidate data so a
                # reopen can recover what is actually durable.
                for page_version_id in pending_page_ids:
                    runtime.lifecycle.release_pending(page_version_id)
                raise
            if published:
                # Non-durable Runtime: roots already switched; do not undo them.
                raise
            # A non-durable publication can still fail after creating one or
            # more ObjectRecords. Remove those partial roots and restore the
            # unpublished shell roots before ordinary candidate rollback.
            for object_id in reversed(created_object_ids):
                runtime.object_store.delete(object_id)
                runtime._unpublished_roots[object_id] = shell_manifest_ids[object_id]
            _rollback_metadata(
                runtime, created_segments, created_manifests, group_id
            )
            _rollback_candidates(
                runtime,
                pending_page_ids,
                shells,
                pack=pack,
            )
            raise

        for page_version_id in pending_page_ids:
            runtime.lifecycle.release_pending(page_version_id)
        return handles, group_id


def _discard_shell(runtime, handle) -> None:
    """Remove an unpublished empty matrix shell created by create_empty_matrix."""
    object_id = handle.object_id
    manifest_id = runtime._unpublished_roots.pop(object_id, None)
    if manifest_id is not None:
        manifest = next(
            (
                item for item in runtime.manifest_store.all_manifests()
                if item.manifest_id == manifest_id
            ),
            None,
        )
        if manifest is not None:
            runtime.manifest_store.delete_manifest(manifest.manifest_id)
            runtime.manifest_store.delete_segment(manifest.segment_version_id)
    handle.close()


def _rollback_candidates(runtime, pending_page_ids, shells, *, pack):
    """Delete candidate Pages, extents and shells that never reached the journal.

    Every operation below is idempotent for an unpublished candidate. Cleanup
    failures are deliberately allowed to propagate: hiding one would make the
    caller believe rollback completed while resources may still be retained.
    """
    for page_version_id in reversed(pending_page_ids):
        runtime.page_store.discard_page_version(page_version_id)
        runtime.page_version_store.delete(page_version_id)
        runtime.lifecycle.forget_unpublished(page_version_id)
    if pack is not None:
        runtime.disk_store.abort_pack(pack)
    for handle, _object_id, _segment_id, _descriptor, _array in shells:
        _discard_shell(runtime, handle)


def _rollback_metadata(runtime, segment_ids, manifest_ids, group_id):
    """Drop Segment/Manifest/Group records built before the journal append."""
    for manifest_id in manifest_ids:
        runtime.manifest_store.delete_manifest(manifest_id)
    for segment_id in segment_ids:
        runtime.manifest_store.delete_segment(segment_id)
    if group_id is not None and any(
        item.group_id == group_id for item in runtime.group_store.all()
    ):
        runtime.group_store.delete(group_id)


def _descriptors(
    runtime, sources, destination, output, *,
    bound_snapshots=None, destination_snapshot=None,
):
    if not sources:
        raise ValueError("at least one source matrix is required")
    if any(source._runtime is not runtime for source in sources):
        raise ValueError("all source matrices must belong to the executor Runtime")
    if destination is not None and destination._runtime is not runtime:
        raise ValueError("destination must belong to the executor Runtime")
    with runtime._metadata_lock:
        if bound_snapshots is None:
            descriptors = tuple(source.descriptor() for source in sources)
            actual = None if destination is None else destination.descriptor()
        else:
            bound_snapshots = tuple(bound_snapshots)
            if len(bound_snapshots) != len(sources):
                raise ValueError("bound_snapshots must contain one Snapshot per source")
            descriptors = tuple(
                source.descriptor(snapshot)
                for source, snapshot in zip(sources, bound_snapshots)
            )
            actual = None
            if destination is not None:
                matching = [
                    snapshot
                    for source, snapshot in zip(sources, bound_snapshots)
                    if source.object_id == destination.object_id
                ]
                if destination_snapshot is None:
                    if not matching:
                        raise ValueError(
                            "bound map requires a destination_snapshot when destination "
                            "is not one of its sources"
                        )
                    destination_snapshot = matching[0]
                if matching and any(
                    snapshot.manifest_id != destination_snapshot.manifest_id
                    for snapshot in matching
                ):
                    raise StreamingPlanError(
                        "in-place destination must use the same Snapshot as its source"
                    )
                actual = destination.descriptor(destination_snapshot)
            elif destination_snapshot is not None:
                raise ValueError("destination_snapshot requires a destination")
        if destination is not None:
            if output is not None and output != actual:
                raise StreamingPlanError("output_descriptor must match the destination descriptor")
            output = actual
    output = descriptors[0] if output is None else output
    if any(item.shape != output.shape for item in descriptors):
        raise StreamingPlanError("map sources and output must have identical logical shapes")
    return descriptors, output


def _native_host_bytes(plan, *, cuda):
    read_window = 3 * max(plan.max_input_page_bytes, default=0)
    write_window = 2 * plan.max_output_page_bytes
    staging = _pinned_bytes(plan) if plan.pipeline_depth == 2 and not cuda and plan.tile_count else 0
    return read_window + write_window + staging


def _pinned_bytes(plan):
    return plan.pipeline_depth * (
        len(plan.input_descriptors) * max(1, *plan.max_input_page_bytes)
        + max(1, plan.max_output_page_bytes)
    )


def validate_native_budget(executor, plan):
    runtime = executor.runtime
    if runtime.budget is not None:
        cuda = executor_uses_cuda(executor)
        if plan.tile_count and plan.pipeline_depth == 2 and cuda:
            if _pinned_bytes(plan) > runtime.budget.pinned_bytes:
                raise StreamingPlanError("two slots exceed the pinned Host budget")
        if _native_host_bytes(plan, cuda=cuda) > host_window(runtime):
            raise StreamingPlanError("native Tiles exceed the pageable Host window")


def _native_plan(executor, descriptors, output, operation, depth):
    validate_native_budget(
        executor, build_map_plan(executor, descriptors, output, operation, pipeline_depth=depth),
    )


def execute_map(
    runtime, operation, sources, destination, output, execution, tile_shape, *,
    bound_snapshots=None, destination_snapshot=None,
):
    from .region_execution import map_regions

    if execution not in ("auto", "sequential", "overlapped"):
        raise ValueError("execution must be 'auto', 'sequential', or 'overlapped'")
    descriptors, output = _descriptors(
        runtime, sources, destination, output,
        bound_snapshots=bound_snapshots,
        destination_snapshot=destination_snapshot,
    )
    native_layout = all(item.page_shape == output.page_shape for item in descriptors)
    if runtime.budget is not None:
        check_storage_room(runtime, output.logical_nbytes)
        check_metadata_room(runtime, 2 * output.page_count + 5)
    if bound_snapshots is not None:
        if tile_shape is not None or not native_layout:
            raise StreamingPlanError(
                "VABP bound execution currently requires aligned complete Page Tiles"
            )
        # Batch-bound execution starts with the sequential executor. This keeps
        # task-level Snapshot ownership explicit; per-task H2D/compute overlap
        # can be enabled later without changing the batch dependency contract.
        with StreamingExecutor(runtime) as executor:
            _native_plan(executor, descriptors, output, operation, 1)
            return executor._transform_bound(
                sources,
                operation,
                source_snapshots=bound_snapshots,
                destination=destination,
                destination_snapshot=destination_snapshot,
                output_descriptor=output,
                reverse_scan=False,
            )

    if tile_shape is not None or not native_layout:
        if execution == "overlapped":
            raise StreamingPlanError("overlapped execution requires aligned complete Page Tiles")
        return map_regions(runtime, operation, sources, destination, output, tile_shape)

    cuda = runtime.device_pool is not None and runtime.device_pool.device.startswith("cuda")
    if execution == "overlapped" or (execution == "auto" and cuda):
        with OverlappedStreamingExecutor(runtime) as executor:
            try:
                _native_plan(executor, descriptors, output, operation, 2)
                # A zero-sized result needs no staging slots.
                if output.page_count:
                    return executor.transform(sources, operation, destination=destination, output_descriptor=output)
            except StreamingPlanError:
                if execution == "overlapped":
                    raise
    with StreamingExecutor(runtime) as executor:
        try:
            _native_plan(executor, descriptors, output, operation, 1)
        except StreamingPlanError:
            pass
        else:
            return executor.transform(sources, operation, destination=destination, output_descriptor=output)
    return map_regions(runtime, operation, sources, destination, output, tile_shape)


def execute_reduce(runtime, source, reducer, *, bound_snapshot=None):
    from .region_execution import reduce_regions

    reducer = SumReducer() if reducer is None else reducer
    if source._runtime is not runtime:
        raise ValueError("source must belong to the executor Runtime")
    descriptor = (
        source.descriptor()
        if bound_snapshot is None
        else source.descriptor(bound_snapshot)
    )
    with StreamingExecutor(runtime) as executor:
        try:
            build_reduce_plan(executor, descriptor, reducer)
            if runtime.budget is not None and 3 * _page_bytes(descriptor) > host_window(runtime):
                raise StreamingPlanError("native reduction Page exceeds the pageable Host window")
        except StreamingPlanError:
            if bound_snapshot is not None:
                raise
        else:
            if bound_snapshot is None:
                return executor.reduce(source, reducer)
            return executor._reduce_bound(source, reducer, snapshot=bound_snapshot)
    if bound_snapshot is not None:
        raise StreamingPlanError(
            "VABP bound reduction requires a native complete-Page plan"
        )
    if type(reducer) is not SumReducer:
        raise StreamingPlanError("a custom reducer requires complete Page Tiles")
    return reduce_regions(runtime, source, reducer)
