"""Bounded region execution for built-ins whose Tiles differ from logical Pages."""

from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import replace
from time import perf_counter

import numpy as np

from .._internal import build_map_plan, build_reduce_plan, host_window
from ..errors import DataCorruption, StreamingExecutionError, StreamingPlanError
from ..execution.streaming import (
    AddOperation,
    AffineOperation,
    StreamingExecutionReport,
    StreamingExecutor,
    StreamingReductionResult,
    StreamingResult,
    TileAccess,
)
from .page_resolver import PageResolver
from .region import Region


def _slices(region, origin=None):
    origin = origin if origin is not None else (0,) * region.rank
    return tuple(slice(start - base, stop - base)
                 for start, stop, base in zip(region.starts, region.stops, origin))


def _scratch_size(runtime):
    window = host_window(runtime)
    return 64 << 10 if window is None else max(1, min(64 << 10, window // 4))


def read_into(handle, snapshot, descriptor, region, output, verified, scratch_size,
              verification=None):
    runtime = handle._runtime
    manifest = runtime.manifest_store.get_manifest(snapshot.manifest_id)
    segment = runtime.manifest_store.get_segment(manifest.segment_version_id)
    for fragment in PageResolver.iter_resolve(handle.object_id, segment.segment_id, region, descriptor):
        with handle.lease_page(fragment.page_key.coordinate, snapshot=snapshot, owner="region-input") as lease:
            if lease.page_version.page_key != fragment.page_key:
                raise DataCorruption("bound PageVersion does not match the input region")
            runtime.disk_store.read_region_into(
                lease.page_version, fragment.page_local_region, output[_slices(fragment.output_region)],
                verified=verified, scratch_bytes=scratch_size,
                verification=verification,
            )


def _tile_regions(region, tile_shape):
    grid = tuple((dim + step - 1) // step for dim, step in zip(region.shape, tile_shape))
    for coordinate in np.ndindex(grid):
        starts = tuple(base + index * step for base, index, step in zip(region.starts, coordinate, tile_shape))
        stops = tuple(min(end, start + step) for end, start, step in zip(region.stops, starts, tile_shape))
        yield Region(starts, stops)


def _plan_shape(executor, descriptors, output, operator, requested):
    first = descriptors[0] if output is None else output
    pages = first.page_shape
    shape = list(pages if requested is None else requested)
    if len(shape) != first.rank or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError("tile_shape must contain a positive integer per logical dimension")
    if any(n > page for n, page in zip(shape, pages)) and any(n % page for n, page in zip(shape, pages)):
        raise StreamingPlanError("grouped Tiles must contain whole logical Pages along each axis")
    while True:
        inputs = tuple(replace(item, page_shape=tuple(shape)) for item in descriptors)
        try:
            if output is None:
                plan = build_reduce_plan(executor, inputs[0], operator)
            else:
                plan = build_map_plan(executor, inputs, replace(output, page_shape=tuple(shape)), operator)
            host = host_window(executor.runtime)
            if host is not None and plan.tile_count:
                input_bytes = max(plan.max_input_page_bytes)
                output_bytes = plan.max_output_page_bytes
                assembly = 0
                if output is not None and any(a < b for a, b in zip(shape, pages)):
                    assembly = int(np.prod([min(p, d) for p, d in zip(pages, output.shape)])) * output.itemsize
                if 3 * input_bytes + 3 * output_bytes + assembly + _scratch_size(executor.runtime) > host:
                    raise StreamingPlanError("region Tile and Page assembly exceed pageable Host window")
            return tuple(shape), plan
        except StreamingPlanError:
            if requested is not None or max(shape) == 1:
                raise
            axis = max(range(len(shape)), key=shape.__getitem__)
            shape[axis] = max(1, shape[axis] // 2)


class _RegionExecutor(StreamingExecutor):
    def __init__(self, runtime):
        super().__init__(runtime)
        self.verified = OrderedDict()
        self.verification = runtime.page_store.verification
        self.scratch = _scratch_size(runtime)
        self.peak_pool = self.pool.stats().allocated_bytes
        self.tiles = self.input_bytes = self.output_bytes = self.max_output = 0

    def run_tile(self, region, sources, snapshots, descriptors, workspace_bytes, operation, output):
        buffers = []
        leases = []
        inputs = []
        try:
            for handle, snapshot, descriptor in zip(sources, snapshots, descriptors):
                host = np.empty(region.shape, dtype=descriptor.dtype)
                read_into(handle, snapshot, descriptor, region, host, self.verified,
                          self.scratch, verification=self.verification)
                buffer = self._allocate_workspace(
                    host.nbytes, "region-input", alignment=host.dtype.alignment,
                )
                buffers.append(buffer)
                buffer.write(host)
                self.input_bytes += host.nbytes
                del host
                lease = buffer.lease()
                leases.append(lease)
                inputs.append(lease.view(descriptor.dtype, region.shape))
            view = None
            output_bytes = 0
            if output is not None:
                output_bytes = region.size * output.itemsize
                result_buffer = self._allocate_workspace(
                    output_bytes, "region-output", alignment=np.dtype(output.dtype).alignment,
                )
                buffers.append(result_buffer)
                lease = result_buffer.lease()
                leases.append(lease)
                view = lease.view(output.dtype, region.shape)
            workspace_buffer = self._allocate_workspace(workspace_bytes, "region-scratch")
            workspace = None
            if workspace_buffer is not None:
                buffers.append(workspace_buffer)
                lease = workspace_buffer.lease()
                leases.append(lease)
                workspace = self._view_workspace(lease, workspace_bytes)
            self.peak_pool = max(self.peak_pool, self.pool.stats().allocated_bytes)
            tile = TileAccess(
                region.starts, region, tuple(region.size * item.itemsize for item in descriptors), output_bytes,
            )
            with self._stream_context(), ExitStack() as uses:
                for lease in leases:
                    uses.enter_context(lease.use_on(self.stream))
                if output is None:
                    result = operation.consume_tile(inputs[0], workspace, tile, self.stream)
                elif operation.process_tile(inputs, view, workspace, tile, self.stream) is not None:
                    raise TypeError("process_tile must write into output and return None")
            self._close_device_leases(leases)
            self.tiles += 1
            if output is not None:
                self.max_output = max(self.max_output, output_bytes)
                self.output_bytes += output_bytes
                return np.frombuffer(result_buffer.read(), dtype=output.dtype).reshape(region.shape)
            return result
        except Exception as exc:
            raise StreamingExecutionError(f"region Tile at {region.starts} failed: {exc}") from exc
        finally:
            self._cleanup_tile(device_leases=leases, buffers=buffers)

    def report(self, started, operator, source_handles, page_shape, tile_shape, plan,
               output=None, commit=None, staging_bytes=0, commit_seconds=0.0):
        return StreamingExecutionReport(
            operation=getattr(operator, "name", type(operator).__name__),
            source_object_ids=tuple(handle.object_id for handle in source_handles),
            destination_object_id=None if output is None else output.object_id,
            tile_count=self.tiles, tiles_processed=self.tiles,
            input_bytes_processed=self.input_bytes, output_bytes_written=self.output_bytes,
            workspace_bytes_per_tile=plan.workspace_bytes, minimum_pool_bytes=plan.minimum_pool_bytes,
            pool_capacity_bytes=self.pool.capacity_bytes, peak_pool_allocated_bytes=self.peak_pool,
            peak_resident_page_bytes=self.manager.stats().resident_bytes,
            h2d_bytes=self.input_bytes, device_evictions=0,
            max_host_output_page_bytes=max(self.max_output, staging_bytes),
            max_staged_page_bytes=staging_bytes, elapsed_seconds=perf_counter() - started,
            staging_disk_bytes=staging_bytes,
            commit_generation=None if commit is None else commit.generation,
            committed=commit is not None and commit.committed,
            backend=self.pool._backend.name, d2h_bytes=self.output_bytes,
            cleanup_errors=() if commit is None else commit.cleanup_errors,
            logical_page_shape=page_shape, execution_tile_shape=tile_shape,
            candidate_payload_bytes_written=0 if commit is None else commit.candidate_payload_bytes_written,
            published_payload_bytes=0 if commit is None else commit.published_payload_bytes,
            commit_seconds=commit_seconds,
        )


def map_regions(runtime, operation, sources, destination, output_descriptor, tile_shape):
    if type(operation) not in (AffineOperation, AddOperation):
        raise StreamingPlanError("non-Page Tiles are supported for the built-in affine and add operators")
    if len(sources) != (1 if type(operation) is AffineOperation else 2):
        raise StreamingPlanError("incorrect number of map inputs")
    started = perf_counter()
    output = destination
    completed = False
    try:
        with _RegionExecutor(runtime) as executor, ExitStack() as snapshots_stack:
            with runtime._metadata_lock:
                snapshots = executor._capture_input_snapshots(sources, snapshots_stack)
                descriptors = tuple(src.descriptor(snap) for src, snap in zip(sources, snapshots))
                if any(item.shape != output_descriptor.shape for item in descriptors):
                    raise StreamingPlanError("map inputs changed shape during admission")
                shape, plan = _plan_shape(executor, descriptors, output_descriptor, operation, tile_shape)
                if output is None:
                    output = runtime.create_empty_matrix(output_descriptor)
                tx = snapshots_stack.enter_context(output.begin_transaction())
                if tx.descriptor != output_descriptor:
                    raise StreamingPlanError("destination descriptor changed during admission")
            def compute(region):
                return executor.run_tile(region, sources, snapshots, descriptors,
                                         plan.workspace_bytes, operation, output_descriptor)

            if any(a < b for a, b in zip(shape, output_descriptor.page_shape)):
                for info in PageResolver.enumerate_pages(output.object_id, tx.base_segment.segment_id,
                                                         output_descriptor):
                    page = info.valid_region
                    if all(size <= step for size, step in zip(page.shape, shape)):
                        tx.write(page, compute(page))
                    else:
                        assembled = np.empty(page.shape, dtype=output_descriptor.dtype)
                        for region in _tile_regions(page, shape):
                            assembled[_slices(region, page.starts)] = compute(region)
                        tx.write(page, assembled)
            else:
                for region in _tile_regions(Region.full(output_descriptor.shape), shape):
                    tx.write(region, compute(region))
            commit_started = perf_counter()
            commit = tx.commit()
            commit_seconds = perf_counter() - commit_started
            completed = True
            return StreamingResult(output, executor.report(
                started, operation, sources, output_descriptor.page_shape, shape, plan,
                output, commit, tx.staging_max_page_buffer_bytes, commit_seconds,
            ))
    finally:
        if output is not None and destination is None and not completed:
            runtime.delete_matrix(output)


def reduce_regions(runtime, source, reducer):
    started = perf_counter()
    with _RegionExecutor(runtime) as executor, source.snapshot() as snapshot:
        descriptor = source.descriptor(snapshot)
        shape, plan = _plan_shape(executor, (descriptor,), None, reducer, None)
        value = reducer.initial()
        for region in _tile_regions(Region.full(descriptor.shape), shape):
            partial = executor.run_tile(region, (source,), (snapshot,), (descriptor,),
                                        plan.workspace_bytes, reducer, None)
            value = reducer.combine(value, partial)
        return StreamingReductionResult(reducer.finalize(value), executor.report(
            started, reducer, (source,), descriptor.page_shape, shape, plan,
        ))
