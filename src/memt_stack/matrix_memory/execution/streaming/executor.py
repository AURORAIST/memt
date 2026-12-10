# 流式执行器：单流、受限工作集的 Tile 级 map/reduce 编排与事务提交。

from __future__ import annotations

from contextlib import ExitStack, nullcontext
from math import prod
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from ...core.descriptor import MatrixDescriptor
from ...core.region import Region
from ...errors import StreamingExecutionError, StreamingPlanError, TransactionConflict
from .operations import SumReducer, _validate_host_partial
from .plan import AccessPlan, DependencyInput, StreamingOperation
from .results import (
    StreamingExecutionReport,
    StreamingReductionResult,
    StreamingResult,
)


class StreamingExecutor:
    """Single-stream, bounded-working-set matrix execution engine.

    Each tile is processed in this order: acquire immutable input Page replicas,
    allocate output/scratch buffers from the same DevicePool, run the callback on
    one stream, wait for completion, copy the output tile to bounded Host staging,
    and release temporary device allocations before advancing to the next tile.
    The destination Transaction publishes all output Pages atomically at the end.
    """

    def __init__(self, runtime, *, stream=None):
        if runtime.device_residency is None or runtime.device_pool is None:
            raise RuntimeError("StreamingExecutor requires a Runtime with an attached DevicePool")
        self.runtime = runtime
        self.manager = runtime.device_residency
        self.pool = runtime.device_pool
        self._torch = None
        self._owns_stream = False
        if self.pool.device.startswith("cuda"):
            try:
                import torch
            except ImportError as exc:  # pragma: no cover - CUDA environment only
                raise RuntimeError("CUDA streaming requires PyTorch") from exc
            if not torch.cuda.is_available():  # pragma: no cover - CUDA environment only
                raise RuntimeError("CUDA DevicePool is attached but CUDA is unavailable")
            self._torch = torch
            if stream is None:
                stream = torch.cuda.Stream(device=self.pool.device)
                self._owns_stream = True
            stream_device = getattr(stream, "device", self.pool.device)
            if torch.device(stream_device) != torch.device(self.pool.device):
                raise ValueError("stream device does not match the attached DevicePool")
        self.stream = stream

    def _stream_context(self):
        if self._torch is None:
            return nullcontext()
        return self._torch.cuda.stream(self.stream)

    @staticmethod
    def _workspace_size(operation) -> int:
        value = getattr(operation, "workspace_bytes", 0)
        if callable(value):
            value = value()
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise StreamingPlanError("operation.workspace_bytes must be a non-negative integer")
        return value

    def _build_map_plan(self, descriptors, output_descriptor, operation, *, pipeline_depth=1):
        workspace = self._workspace_size(operation)
        planned_workspace = getattr(operation, "_map_workspace_bytes", None)
        if planned_workspace is not None:
            cuda_alignment = self.pool.alignment if self._torch is not None else None
            workspace = max(workspace, planned_workspace(
                descriptors, output_descriptor, cuda_alignment=cuda_alignment,
            ))
        return AccessPlan.for_map(
            descriptors,
            output_descriptor,
            workspace_bytes=workspace,
            pool_capacity_bytes=self.pool.capacity_bytes,
            residency_capacity_bytes=self.manager.capacity_bytes,
            alignment=self.pool.alignment,
            pipeline_depth=pipeline_depth,
        )

    def _capture_input_snapshots(self, source_handles, stack):
        snapshots = {}
        with self.runtime._metadata_lock:
            for handle in source_handles:
                handle._ensure_open()
                if handle.object_id not in snapshots:
                    snapshots[handle.object_id] = stack.enter_context(handle.snapshot())
        return tuple(snapshots[handle.object_id] for handle in source_handles)

    def _bind_map(
        self, sources, destination, output_descriptor, stack, *,
        bound_snapshots=None, destination_snapshot=None,
    ):
        if bound_snapshots is None:
            handles = sources if destination is None else (*sources, destination)
            snapshots = self._capture_input_snapshots(handles, stack)
            inputs = snapshots[:len(sources)]
            target = None if destination is None else snapshots[-1]
        else:
            inputs = tuple(bound_snapshots)
            if len(inputs) != len(sources):
                raise ValueError("bound_snapshots must contain one Snapshot per source")
            for handle, snapshot in zip(sources, inputs):
                handle.descriptor(snapshot)  # validates Runtime, object identity and lifetime

            target = None
            if destination is not None:
                matching = [
                    snapshot
                    for handle, snapshot in zip(sources, inputs)
                    if handle.object_id == destination.object_id
                ]
                if matching and any(
                    snapshot.manifest_id != matching[0].manifest_id
                    for snapshot in matching[1:]
                ):
                    raise StreamingPlanError(
                        "aliased source handles must use the same bound Manifest"
                    )
                if destination_snapshot is not None:
                    target = destination_snapshot
                    destination.descriptor(target)
                    if matching and target.manifest_id != matching[0].manifest_id:
                        raise StreamingPlanError(
                            "an in-place destination must use the same Snapshot as its source"
                        )
                elif matching:
                    target = matching[0]
                else:
                    target = stack.enter_context(destination.snapshot())

        descriptors = tuple(
            handle.descriptor(snapshot) for handle, snapshot in zip(sources, inputs)
        )
        if destination is not None:
            target_descriptor = destination.descriptor(target)
            if output_descriptor is not None and output_descriptor != target_descriptor:
                raise StreamingPlanError("output_descriptor must match the destination descriptor")
            output_descriptor = target_descriptor
        elif output_descriptor is None:
            output_descriptor = descriptors[0]
        return inputs, descriptors, target, output_descriptor

    def _build_reduce_plan(self, descriptor, reducer):
        workspace = self._workspace_size(reducer)
        planned_workspace = getattr(reducer, "_reduce_workspace_bytes", None)
        if planned_workspace is not None:
            cuda_alignment = self.pool.alignment if self._torch is not None else None
            workspace = max(workspace, planned_workspace(descriptor, cuda_alignment=cuda_alignment))
        return AccessPlan.for_reduce(
            descriptor,
            workspace_bytes=workspace,
            pool_capacity_bytes=self.pool.capacity_bytes,
            residency_capacity_bytes=self.manager.capacity_bytes,
            alignment=self.pool.alignment,
        )

    def _allocate_workspace(self, size, owner, *, alignment=None):
        if size <= 0:
            return None
        return self.manager.allocate_workspace_buffer(size, owner=owner, alignment=alignment)

    def _view_workspace(self, lease, size):
        if lease is None:
            return None
        return lease.view("uint8", (size,))

    @staticmethod
    def _close_page_leases(leases):
        first_error = None
        for lease in reversed(leases):
            if lease is not None and not lease.closed:
                try:
                    lease.close(wait=True)
                except Exception as exc:
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error

    @staticmethod
    def _close_device_leases(leases):
        first_error = None
        for lease in reversed(leases):
            if lease is not None and not lease.closed:
                try:
                    lease.close(wait=True)
                except Exception as exc:
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error

    @staticmethod
    def _close_buffers(buffers):
        first_error = None
        for buffer in reversed(buffers):
            if buffer is not None and not buffer.closed:
                try:
                    buffer.close()
                except Exception as exc:
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error

    def _cleanup_tile(self, page_leases=(), device_leases=(), buffers=()):
        """Attempt every cleanup action; never skip safe releases after one error."""
        first_error = None
        for cleanup in (
            lambda: self._close_page_leases(page_leases),
            lambda: self._close_device_leases(device_leases),
            lambda: self._close_buffers(buffers),
            lambda: self.manager.reap(wait=True),
        ):
            try:
                cleanup()
            except Exception as exc:
                first_error = first_error or exc
        if first_error is not None:
            raise first_error

    def _tile_metrics(self):
        pool_stats = self.pool.stats()
        residency_stats = self.manager.stats()
        return pool_stats.allocated_bytes, residency_stats.resident_bytes

    # -- dependency operators --------------------------------------------- #

    def _dependency_contract(self, operation):
        dependencies = getattr(operation, "dependencies", None)
        if not callable(dependencies):
            return None, None
        mode = getattr(operation, "dependency_mode", None)
        mode = mode() if callable(mode) else "snapshot-input"
        if mode not in ("snapshot-input", "previous-output"):
            raise StreamingPlanError(f"unsupported dependency_mode {mode!r}")
        return dependencies, mode

    @staticmethod
    def _region_shape(region):
        return tuple(stop - start for start, stop in zip(region.starts, region.stops))

    @classmethod
    def _clip_region(cls, region, shape):
        starts = tuple(max(0, start) for start in region.starts)
        stops = tuple(
            max(start, min(dim, stop))
            for start, stop, dim in zip(starts, region.stops, shape)
        )
        return Region(starts, stops)

    @staticmethod
    def _region_touches_tile(region, tile, descriptor):
        for start, stop, page, coordinate in zip(
            region.starts, region.stops, descriptor.page_shape, tile.coordinate
        ):
            if start >= stop:
                return False
            if not (start // page <= coordinate <= (stop - 1) // page):
                return False
        return True

    def _validate_dependencies(self, plan, operation, descriptors, mode, dependencies):
        """Reject an infeasible dependency closure before any output exists."""
        descriptor = descriptors[0]
        if mode == "previous-output" and plan.pipeline_depth < 2:
            raise StreamingPlanError(
                "previous-output dependencies require the two-slot pipeline"
            )
        previous = None
        for tile in plan.iter_tiles():
            regions = tuple(dependencies(tile))
            for region in regions:
                if not hasattr(region, "starts") or len(region.starts) != descriptor.rank:
                    raise StreamingPlanError(
                        "dependency Regions must match the input rank"
                    )
            closure = sum(
                int(prod(self._region_shape(region)) * descriptor.itemsize)
                for region in regions
            )
            tile_bytes = (
                sum(tile.input_bytes) + tile.output_bytes + plan.workspace_bytes
            )
            if closure + tile_bytes > plan.residency_capacity_bytes:
                raise StreamingPlanError(
                    f"Tile {tile.coordinate} dependency closure requires {closure} "
                    f"extra bytes and does not fit the PageResidency budget"
                )
            if mode == "previous-output":
                if previous is None:
                    raise StreamingPlanError(
                        "previous-output dependency has no preceding Tile"
                    )
                for region in regions:
                    if not self._region_touches_tile(region, previous, descriptor):
                        raise StreamingPlanError(
                            "previous-output dependency falls outside the two-slot "
                            "window or forms a cycle"
                        )
            previous = tile

    def _read_dependencies(
        self, dependencies, tile, source_handles, snapshots, descriptors
    ):
        regions = tuple(dependencies(tile))
        collected = []
        for handle, snapshot, descriptor in zip(
            source_handles, snapshots, descriptors
        ):
            items = []
            for region in regions:
                content = self._clip_region(region, descriptor.shape)
                values = (
                    None if content.is_empty
                    else handle.read(content, snapshot=snapshot)
                )
                items.append(DependencyInput(region, content, values))
            collected.append(tuple(items))
        return tuple(collected)

    def _run_dependent_tile(
        self, operation, dependencies, tile, source_handles, descriptors,
        input_views, output_view, workspace_view, snapshots=None,
    ):
        handler = getattr(operation, "process_tile_with_dependencies", None)
        if not callable(handler):
            raise TypeError(
                "operations that declare dependencies must implement "
                "process_tile_with_dependencies"
            )
        dependency_inputs = self._read_dependencies(
            dependencies, tile, source_handles, snapshots, descriptors
        )
        return handler(
            input_views, output_view, workspace_view, tile, self.stream,
            dependency_inputs,
        )

    def transform(
        self,
        sources: Any | Sequence[Any],
        operation: StreamingOperation,
        *,
        destination=None,
        output_descriptor: MatrixDescriptor | None = None,
    ) -> StreamingResult:
        """Apply a page-local operation to one or more matrices.

        If ``destination`` is omitted, an empty output matrix is created and
        populated transactionally. If a destination is supplied, it is updated
        in-place at the logical-object level using COW and one atomic Manifest
        publication. Inputs are read from fixed Snapshots, so source and
        destination may be the same MemoryHandle.
        """
        return self._transform_impl(
            sources, operation, destination=destination,
            output_descriptor=output_descriptor,
        )

    def _transform_bound(
        self,
        sources: Any | Sequence[Any],
        operation: StreamingOperation,
        *,
        source_snapshots,
        destination=None,
        destination_snapshot=None,
        output_descriptor: MatrixDescriptor | None = None,
        reverse_scan: bool = False,
    ) -> StreamingResult:
        """Internal path for caller-owned Snapshots; the executor never closes them."""
        return self._transform_impl(
            sources, operation, destination=destination,
            output_descriptor=output_descriptor,
            bound_snapshots=source_snapshots,
            destination_snapshot=destination_snapshot,
            reverse_scan=reverse_scan,
        )

    def _transform_impl(
        self,
        sources: Any | Sequence[Any],
        operation: StreamingOperation,
        *,
        destination=None,
        output_descriptor: MatrixDescriptor | None = None,
        bound_snapshots=None,
        destination_snapshot=None,
        reverse_scan=None,
    ) -> StreamingResult:
        if hasattr(sources, "object_id"):
            source_handles = (sources,)
        else:
            source_handles = tuple(sources)
        if not source_handles:
            raise ValueError("at least one source matrix is required")
        if any(handle._runtime is not self.runtime for handle in source_handles):
            raise ValueError("all source matrices must belong to the executor Runtime")
        if destination is not None and destination._runtime is not self.runtime:
            raise ValueError("destination must belong to the executor Runtime")
        if not callable(getattr(operation, "process_tile", None)) and not callable(
            getattr(operation, "process_tile_with_dependencies", None)
        ):
            raise TypeError(
                "operation must implement process_tile(inputs, output, workspace, "
                "tile, stream) or process_tile_with_dependencies(...)"
            )

        from contextlib import ExitStack

        started = perf_counter()
        output_handle = destination
        created_output = False
        transaction = None
        committed = False
        try:
            with ExitStack() as stack:
                snapshots, input_descriptors, target, output_descriptor = self._bind_map(
                    source_handles, destination, output_descriptor, stack,
                    bound_snapshots=bound_snapshots,
                    destination_snapshot=destination_snapshot,
                )

                plan = self._build_map_plan(input_descriptors, output_descriptor, operation)
                if self.runtime.budget is not None:
                    from ...core.managed import validate_native_budget

                    validate_native_budget(self, plan)
                dependencies, dependency_mode = self._dependency_contract(operation)
                if dependencies is not None:
                    self._validate_dependencies(
                        plan, operation, input_descriptors, dependency_mode, dependencies,
                    )
                if destination is None:
                    output_handle = self.runtime.create_empty_matrix(output_descriptor)
                    created_output = True
                transaction = output_handle.begin_transaction()
                if target is not None and transaction.base_snapshot.manifest_id != target.manifest_id:
                    raise TransactionConflict("destination changed before the output transaction opened")
                if transaction.descriptor != output_descriptor:
                    raise StreamingPlanError(
                        "destination descriptor changed while the streaming transaction was opening"
                    )

                start_residency = self.manager.stats()
                peak_pool_allocated = self.pool.stats().allocated_bytes
                peak_resident = start_residency.resident_bytes
                input_bytes_processed = 0
                output_bytes_written = 0
                max_host_output = 0
                tiles_processed = 0

                # Only dependency-free maps may reorder Tiles: halo and
                # previous-output operators depend on the declared order.
                if dependencies is None:
                    scan_key = tuple(handle.object_id for handle in source_handles)
                    reverse = (
                        self.runtime._next_scan_reverse(scan_key)
                        if reverse_scan is None else bool(reverse_scan)
                    )
                else:
                    reverse = False

                for tile in plan.iter_tiles(reverse=reverse):
                    page_leases = []
                    device_leases = []
                    buffers = []
                    try:
                        for handle, snapshot in zip(source_handles, snapshots):
                            page_lease = handle.lease_device_page(
                                tile.coordinate,
                                snapshot=snapshot,
                                owner=f"streaming-input:{tile.coordinate}",
                            )
                            page_leases.append(page_lease)
                        output_buffer = self._allocate_workspace(
                            tile.output_bytes, f"streaming-output:{tile.coordinate}",
                            alignment=np.dtype(output_descriptor.dtype).alignment,
                        )
                        buffers.append(output_buffer)
                        output_lease = output_buffer.lease(owner=f"streaming-output:{tile.coordinate}")
                        device_leases.append(output_lease)
                        workspace_buffer = self._allocate_workspace(
                            plan.workspace_bytes, f"streaming-scratch:{tile.coordinate}"
                        )
                        if workspace_buffer is not None:
                            buffers.append(workspace_buffer)
                            workspace_lease = workspace_buffer.lease(
                                owner=f"streaming-scratch:{tile.coordinate}"
                            )
                            device_leases.append(workspace_lease)
                        else:
                            workspace_lease = None

                        input_views = [lease.view() for lease in page_leases]
                        output_view = output_lease.view(
                            output_descriptor.dtype, tile.region.shape
                        )
                        workspace_view = self._view_workspace(
                            workspace_lease, plan.workspace_bytes
                        )
                        with self._stream_context():
                            with ExitStack() as uses:
                                for lease in page_leases:
                                    uses.enter_context(lease.use_on(self.stream))
                                uses.enter_context(output_lease.use_on(self.stream))
                                if workspace_lease is not None:
                                    uses.enter_context(workspace_lease.use_on(self.stream))
                                tile_dependencies = (
                                    () if dependencies is None else tuple(dependencies(tile))
                                )
                                if not tile_dependencies:
                                    returns = operation.process_tile(
                                        input_views, output_view, workspace_view,
                                        tile, self.stream,
                                    )
                                else:
                                    returns = self._run_dependent_tile(
                                        operation, dependencies, tile, source_handles,
                                        input_descriptors, input_views, output_view,
                                        workspace_view, snapshots=snapshots,
                                    )
                                returned = returns
                                if returned is not None:
                                    raise TypeError(
                                        "process_tile must write into output and return None"
                                    )

                        # The single-stream execution is intentionally synchronous
                        # at each tile boundary. This makes buffer reuse and the
                        # transaction's Host staging lifetime straightforward.
                        self._close_page_leases(page_leases)
                        self._close_device_leases(device_leases)

                        raw = output_buffer.read()
                        output_array = np.frombuffer(
                            raw, dtype=np.dtype(output_descriptor.dtype)
                        ).copy().reshape(tile.region.shape)
                        max_host_output = max(max_host_output, int(output_array.nbytes))
                        transaction.write(tile.region, output_array)
                        input_bytes_processed += sum(tile.input_bytes)
                        output_bytes_written += tile.output_bytes
                        tiles_processed += 1
                        pool_allocated, resident = self._tile_metrics()
                        peak_pool_allocated = max(peak_pool_allocated, pool_allocated)
                        peak_resident = max(peak_resident, resident)
                    except Exception as exc:
                        raise StreamingExecutionError(
                            f"streaming map failed at Page coordinate {tile.coordinate}: {exc}"
                        ) from exc
                    finally:
                        # Close requests are idempotent. If event completion fails,
                        # the underlying DevicePool retains the allocation safely.
                        self._cleanup_tile(page_leases, device_leases, buffers)

                end_residency = self.manager.stats()
                operation_name = getattr(operation, "name", type(operation).__name__)
                commit_started = perf_counter()
                commit_result = transaction.commit()
                commit_seconds = perf_counter() - commit_started
                committed = True
                report = StreamingExecutionReport(
                    operation=operation_name,
                    source_object_ids=tuple(handle.object_id for handle in source_handles),
                    destination_object_id=output_handle.object_id,
                    tile_count=plan.tile_count,
                    tiles_processed=tiles_processed,
                    input_bytes_processed=input_bytes_processed,
                    output_bytes_written=output_bytes_written,
                    workspace_bytes_per_tile=plan.workspace_bytes,
                    minimum_pool_bytes=plan.minimum_pool_bytes,
                    pool_capacity_bytes=self.pool.capacity_bytes,
                    peak_pool_allocated_bytes=peak_pool_allocated,
                    peak_resident_page_bytes=peak_resident,
                    h2d_bytes=max(0, end_residency.upload_bytes - start_residency.upload_bytes),
                    device_evictions=max(0, end_residency.eviction_count - start_residency.eviction_count),
                    max_host_output_page_bytes=max_host_output,
                    max_staged_page_bytes=transaction.staging_max_page_buffer_bytes,
                    staging_disk_bytes=transaction.staging_disk_bytes,
                    elapsed_seconds=perf_counter() - started,
                    commit_generation=commit_result.generation,
                    committed=commit_result.committed,
                    backend=str(getattr(self.pool._backend, "name", type(self.pool._backend).__name__)),
                    cleanup_errors=commit_result.cleanup_errors,
                    logical_page_shape=output_descriptor.page_shape,
                    execution_tile_shape=output_descriptor.page_shape,
                    candidate_payload_bytes_written=commit_result.candidate_payload_bytes_written,
                    published_payload_bytes=commit_result.published_payload_bytes,
                    commit_seconds=commit_seconds,
                    overlap_enabled=False,
                    pipeline_depth=1,
                    d2h_bytes=output_bytes_written,
                )
            return StreamingResult(output_handle, report)
        except Exception:
            if transaction is not None and not transaction._closed:
                transaction.rollback()
            if created_output and output_handle is not None and not committed:
                self.runtime.delete_matrix(output_handle)
            raise

    def reduce(self, source, reducer=None) -> StreamingReductionResult:
        """Run a streaming reduction over a full matrix without assembling it."""
        return self._reduce_impl(source, reducer, snapshot=None)

    def _reduce_bound(self, source, reducer=None, *, snapshot) -> StreamingReductionResult:
        """Internal reduction path for a caller-owned Snapshot."""
        return self._reduce_impl(source, reducer, snapshot=snapshot)

    def _reduce_impl(self, source, reducer=None, *, snapshot=None) -> StreamingReductionResult:
        reducer = SumReducer() if reducer is None else reducer
        if source._runtime is not self.runtime:
            raise ValueError("source must belong to the executor Runtime")
        if not callable(getattr(reducer, "consume_tile", None)):
            raise TypeError("reducer must implement consume_tile(page, workspace, tile, stream)")
        started = perf_counter()
        with ExitStack() as stack:
            if snapshot is None:
                snapshot = stack.enter_context(source.snapshot())
            else:
                source.descriptor(snapshot=snapshot)  # validate caller-owned Snapshot
            descriptor = source.descriptor(snapshot=snapshot)
            plan = self._build_reduce_plan(descriptor, reducer)
            if self.runtime.budget is not None:
                from ...core.managed import validate_native_budget

                validate_native_budget(self, plan)
            accumulator = reducer.initial() if callable(getattr(reducer, "initial", None)) else None
            start_residency = self.manager.stats()
            peak_pool_allocated = self.pool.stats().allocated_bytes
            peak_resident = start_residency.resident_bytes
            input_bytes_processed = 0
            tiles_processed = 0
            # Reductions stay in forward Page order: reducers such as SumReducer
            # accumulate in float64 by Page order, so a serpentine scan would
            # change the result.
            for tile in plan.iter_tiles():
                lease = None
                workspace_buffer = None
                workspace_lease = None
                try:
                    lease = source.lease_device_page(
                        tile.coordinate, snapshot=snapshot,
                        owner=f"streaming-reduce:{tile.coordinate}",
                    )
                    if plan.workspace_bytes:
                        workspace_buffer = self._allocate_workspace(
                            plan.workspace_bytes, f"streaming-reduce-scratch:{tile.coordinate}"
                        )
                        workspace_lease = workspace_buffer.lease(
                            owner=f"streaming-reduce-scratch:{tile.coordinate}"
                        )
                    view = lease.view()
                    workspace_view = self._view_workspace(workspace_lease, plan.workspace_bytes)
                    with self._stream_context():
                        with ExitStack() as uses:
                            uses.enter_context(lease.use_on(self.stream))
                            if workspace_lease is not None:
                                uses.enter_context(workspace_lease.use_on(self.stream))
                            partial = reducer.consume_tile(view, workspace_view, tile, self.stream)
                            _validate_host_partial(partial, view, workspace_view)
                    lease.close(wait=True)
                    if workspace_lease is not None:
                        workspace_lease.close(wait=True)
                    if callable(getattr(reducer, "combine", None)):
                        accumulator = reducer.combine(accumulator, partial)
                    else:
                        accumulator = partial
                    input_bytes_processed += tile.input_bytes[0]
                    tiles_processed += 1
                    pool_allocated, resident = self._tile_metrics()
                    peak_pool_allocated = max(peak_pool_allocated, pool_allocated)
                    peak_resident = max(peak_resident, resident)
                except Exception as exc:
                    raise StreamingExecutionError(
                        f"streaming reduction failed at Page coordinate {tile.coordinate}: {exc}"
                    ) from exc
                finally:
                    self._cleanup_tile(
                        (lease,) if lease is not None else (),
                        (workspace_lease,) if workspace_lease is not None else (),
                        (workspace_buffer,) if workspace_buffer is not None else (),
                    )
            value = reducer.finalize(accumulator) if callable(getattr(reducer, "finalize", None)) else accumulator
            end_residency = self.manager.stats()
            report = StreamingExecutionReport(
                operation=getattr(reducer, "name", type(reducer).__name__),
                source_object_ids=(source.object_id,),
                destination_object_id=None,
                tile_count=plan.tile_count,
                tiles_processed=tiles_processed,
                input_bytes_processed=input_bytes_processed,
                output_bytes_written=0,
                workspace_bytes_per_tile=plan.workspace_bytes,
                minimum_pool_bytes=plan.minimum_pool_bytes,
                pool_capacity_bytes=self.pool.capacity_bytes,
                peak_pool_allocated_bytes=peak_pool_allocated,
                peak_resident_page_bytes=peak_resident,
                h2d_bytes=max(0, end_residency.upload_bytes - start_residency.upload_bytes),
                device_evictions=max(0, end_residency.eviction_count - start_residency.eviction_count),
                max_host_output_page_bytes=0,
                max_staged_page_bytes=0,
                elapsed_seconds=perf_counter() - started,
                commit_generation=None,
                committed=False,
                backend=str(getattr(self.pool._backend, "name", type(self.pool._backend).__name__)),
                logical_page_shape=descriptor.page_shape,
                execution_tile_shape=descriptor.page_shape,
            )
            return StreamingReductionResult(value, report)

    def close(self):
        """Synchronize an internally-created stream; caller-owned streams stay owned by caller."""
        if self._owns_stream and self.stream is not None:
            self.stream.synchronize()
            self._owns_stream = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
