from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np

from ..device.pinned_staging import PinnedHostStagingPool
from ..errors import TransactionConflict
from .streaming import (
    StreamingExecutionError,
    StreamingExecutionReport,
    StreamingExecutor,
    StreamingPlanError,
    StreamingResult,
)


@dataclass
class _PendingTile:
    tile: Any
    output_buffer: Any
    output_lease: Any
    output_dtype: str
    output_shape: tuple[int, ...]
    output_nbytes: int
    staging_lease: Any = None
    completion_event: Any = None


class OverlappedStreamingExecutor(StreamingExecutor):
    """Bounded two-slot H2D -> compute -> D2H pipeline.

    CUDA mode uses three independent streams:
      * H2D stream: upload the next immutable Page;
      * compute stream: execute the current tile;
      * D2H stream: read back the previous tile's output.

    The pipeline keeps at most two tile contexts in flight. Pinned staging slots
    and DevicePool allocations are fixed/bounded. CPU mode executes the same
    ownership and scheduling protocol synchronously for deterministic tests; it
    does not claim physical transfer/compute overlap.
    """

    def __init__(self, runtime, *, pipeline_depth: int = 2):
        if pipeline_depth != 2:
            raise ValueError("v1.0 currently supports a fixed pipeline_depth=2")
        self.pipeline_depth = pipeline_depth
        self._is_cuda = bool(
            runtime.device_pool is not None
            and runtime.device_pool.device.startswith("cuda")
        )
        self._owns_pipeline_streams = False
        self._cleanup_errors: list[str] = []
        self.h2d_stream = None
        self.d2h_stream = None
        compute_stream = None
        if self._is_cuda:
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("overlapped CUDA streaming requires PyTorch") from exc
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA DevicePool is attached but CUDA is unavailable")
            self._torch = torch
            device = runtime.device_pool.device
            self.h2d_stream = torch.cuda.Stream(device=device)
            compute_stream = torch.cuda.Stream(device=device)
            self.d2h_stream = torch.cuda.Stream(device=device)
            self._owns_pipeline_streams = True
        else:
            self._torch = None
        super().__init__(runtime, stream=compute_stream)

    def _record_cleanup_error(self, stage: str, exc: BaseException) -> None:
        self._cleanup_errors.append(f"{stage}: {type(exc).__name__}: {exc}")

    def _launch_tile(
        self,
        tile,
        source_handles,
        snapshots,
        operation,
        output_descriptor,
        workspace_bytes,
        h2d_staging,
    ):
        page_leases = []
        device_leases = []
        buffers = []
        try:
            for handle, snapshot in zip(source_handles, snapshots):
                page_lease = handle.lease_device_page_async(
                    tile.coordinate,
                    snapshot=snapshot,
                    staging_pool=h2d_staging,
                    copy_stream=self.h2d_stream,
                    owner=f"overlap-input:{tile.coordinate}",
                )
                page_leases.append(page_lease)

            output_buffer = self._allocate_workspace(
                tile.output_bytes, f"overlap-output:{tile.coordinate}",
                alignment=np.dtype(output_descriptor.dtype).alignment,
            )
            buffers.append(output_buffer)
            output_lease = output_buffer.lease(
                owner=f"overlap-output:{tile.coordinate}"
            )
            device_leases.append(output_lease)

            workspace_buffer = self._allocate_workspace(
                workspace_bytes,
                f"overlap-workspace:{tile.coordinate}",
            )
            if workspace_buffer is not None:
                buffers.append(workspace_buffer)
                workspace_lease = workspace_buffer.lease(
                    owner=f"overlap-workspace:{tile.coordinate}"
                )
                device_leases.append(workspace_lease)
            else:
                workspace_lease = None

            input_views = [lease.view() for lease in page_leases]
            output_view = output_lease.view(
                output_descriptor.dtype, tile.region.shape
            )
            workspace_view = self._view_workspace(
                workspace_lease, workspace_bytes
            )

            # The compute stream waits on each input's H2D completion Event.
            for lease in page_leases:
                lease.wait_ready_on(self.stream)

            with self._stream_context():
                with ExitStack() as uses:
                    for lease in page_leases:
                        uses.enter_context(lease.use_on(self.stream))
                    uses.enter_context(output_lease.use_on(self.stream))
                    if workspace_lease is not None:
                        uses.enter_context(workspace_lease.use_on(self.stream))
                    returned = operation.process_tile(
                        input_views, output_view, workspace_view, tile, self.stream
                    )
                    if returned is not None:
                        raise TypeError(
                            "process_tile must write into output and return None"
                        )

            # Inputs and scratch can retire after compute. Keep the output
            # lease open so the caller can enqueue the next H2D before D2H.
            for lease in reversed(page_leases):
                lease.close(wait=False)
            for lease in reversed(device_leases[1:]):
                lease.close(wait=False)
            for buffer in reversed(buffers[1:]):
                buffer.close()
            self.manager.reap(wait=False)

            return _PendingTile(
                tile=tile,
                output_buffer=output_buffer,
                output_lease=output_lease,
                output_dtype=output_descriptor.dtype,
                output_shape=tile.region.shape,
                output_nbytes=tile.output_bytes,
            )
        except Exception:
            # If work may have been queued, wait for its tracked Events before
            # releasing local resources. A failed cleanup leaves the pool's
            # allocation reserved rather than risking use-after-free.
            for lease in reversed(page_leases):
                if not lease.closed:
                    try:
                        lease.close(wait=True)
                    except Exception as cleanup_exc:
                        self._record_cleanup_error("input-lease-close", cleanup_exc)
            for lease in reversed(device_leases):
                if not lease.closed:
                    try:
                        lease.close(wait=True)
                    except Exception as cleanup_exc:
                        self._record_cleanup_error("device-lease-close", cleanup_exc)
            for buffer in reversed(buffers):
                if not buffer.closed:
                    try:
                        buffer.close()
                    except Exception as cleanup_exc:
                        self._record_cleanup_error("device-buffer-close", cleanup_exc)
            try:
                self.manager.reap(wait=True)
            except Exception as cleanup_exc:
                self._record_cleanup_error("residency-reap", cleanup_exc)
            raise

    def _queue_readback(self, pending: _PendingTile, d2h_staging):
        pending.staging_lease = d2h_staging.acquire()
        output_lease = pending.output_lease
        output_lease.retain_until_complete(pending.staging_lease)
        output_lease.wait_on(self.d2h_stream)
        pending.completion_event = output_lease.copy_to_host_async(
            pending.staging_lease.host_buffer, pending.output_nbytes, self.d2h_stream,
        )
        output_lease.close(wait=False)
        pending.output_buffer.close()

    def _release_failed_readbacks(self, pending):
        first_error = None
        for item in pending:
            try:
                if not item.output_lease.closed:
                    item.output_lease.close(wait=True)
            except Exception as exc:
                first_error = first_error or exc
            finally:
                try:
                    item.output_buffer.close()
                except Exception as exc:
                    first_error = first_error or exc

        try:
            self.manager.reap(wait=True)
        except Exception as exc:
            first_error = first_error or exc

        for item in pending:
            if item.staging_lease is None or item.staging_lease.closed:
                continue
            try:
                # A failed event record may leave DMA in flight with no event.
                # In that case only successful lease recovery proves safety.
                if (not self.pool.has_lease(item.output_lease.lease_id)
                        or (item.completion_event is not None and item.completion_event.query())):
                    item.staging_lease.close()
            except Exception as exc:
                first_error = first_error or exc
        return first_error

    def _finalize_tile(self, pending: _PendingTile, transaction):
        pending.completion_event.synchronize()
        try:
            output_array = pending.staging_lease._numpy_view(
                pending.output_dtype,
                pending.output_shape,
                pending.output_nbytes,
            )
            transaction.write(pending.tile.region, output_array)
        finally:
            # The D2H Event is complete, so this pinned slot is now reusable
            # even if transaction staging rejects the returned tile.
            pending.staging_lease.close()
        self.manager.reap(wait=False)
        return int(output_array.nbytes)

    def transform(
        self,
        sources,
        operation,
        *,
        destination=None,
        output_descriptor=None,
    ) -> StreamingResult:
        """Run a page-local map/update using a bounded two-slot overlap pipeline."""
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
        if not callable(getattr(operation, "process_tile", None)):
            raise TypeError("operation must implement process_tile(inputs, output, workspace, tile, stream)")

        started = perf_counter()
        self._cleanup_errors = []
        output_handle = destination
        created_output = False
        transaction = None
        committed = False
        pending = []
        h2d_staging = None
        d2h_staging = None
        try:
            with ExitStack() as stack:
                snapshots, input_descriptors, target, output_descriptor = self._bind_map(
                    source_handles, destination, output_descriptor, stack,
                )

                plan = self._build_map_plan(
                    input_descriptors, output_descriptor, operation,
                    pipeline_depth=self.pipeline_depth,
                )
                if self.runtime.budget is not None:
                    from ..core.managed import validate_native_budget

                    validate_native_budget(self, plan)

                max_input_page = max(plan.max_input_page_bytes, default=1)
                max_output_page = max(1, plan.max_output_page_bytes)
                h2d_staging = PinnedHostStagingPool(
                    max(1, max_input_page),
                    slots=self.pipeline_depth * len(source_handles),
                    pin_memory=self._is_cuda,
                    device=self.pool.device,
                )
                d2h_staging = PinnedHostStagingPool(
                    max_output_page,
                    slots=self.pipeline_depth,
                    pin_memory=self._is_cuda,
                    device=self.pool.device,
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

                def finalize_oldest():
                    nonlocal output_bytes_written, max_host_output, tiles_processed
                    item = pending[0]
                    nbytes = self._finalize_tile(item, transaction)
                    pending.pop(0)
                    output_bytes_written += nbytes
                    max_host_output = max(max_host_output, nbytes)
                    tiles_processed += 1

                # Only dependency-free maps may reorder Tiles: halo and
                # previous-output operators depend on the declared order.
                dependencies, _dependency_mode = self._dependency_contract(operation)
                if dependencies is None:
                    scan_key = tuple(handle.object_id for handle in source_handles)
                    reverse = self.runtime._next_scan_reverse(scan_key)
                else:
                    reverse = False

                for tile in plan.iter_tiles(reverse=reverse):
                    if len(pending) >= self.pipeline_depth:
                        finalize_oldest()

                    item = self._launch_tile(
                        tile,
                        source_handles,
                        snapshots,
                        operation,
                        output_descriptor,
                        plan.workspace_bytes,
                        h2d_staging,
                    )
                    pending.append(item)
                    if len(pending) == self.pipeline_depth:
                        # On a shared copy engine, an earlier D2H that waits on
                        # compute can block an otherwise independent next H2D.
                        self._queue_readback(pending[0], d2h_staging)
                    input_bytes_processed += sum(tile.input_bytes)
                    pool_allocated = self.pool.stats().allocated_bytes
                    resident = self.manager.stats().resident_bytes
                    peak_pool_allocated = max(peak_pool_allocated, pool_allocated)
                    peak_resident = max(peak_resident, resident)

                while pending:
                    if pending[0].completion_event is None:
                        self._queue_readback(pending[0], d2h_staging)
                    finalize_oldest()

                self.manager.reap(wait=True)
                end_residency = self.manager.stats()
                staging_capacity = h2d_staging.capacity_bytes + d2h_staging.capacity_bytes
                staging_peak = (
                    h2d_staging.peak_active_bytes + d2h_staging.peak_active_bytes
                )
                pinned_capacity = staging_capacity if self._is_cuda else 0
                pinned_peak = staging_peak if self._is_cuda else 0
                operation_name = getattr(operation, "name", type(operation).__name__)
                pool_peak = max(peak_pool_allocated, self.pool.stats().peak_allocated_bytes)
                h2d_staging.close()
                d2h_staging.close()
                h2d_staging = d2h_staging = None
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
                    peak_pool_allocated_bytes=pool_peak,
                    peak_resident_page_bytes=peak_resident,
                    h2d_bytes=max(0, end_residency.upload_bytes - start_residency.upload_bytes),
                    device_evictions=max(
                        0, end_residency.eviction_count - start_residency.eviction_count
                    ),
                    max_host_output_page_bytes=max_host_output,
                    max_staged_page_bytes=transaction.staging_max_page_buffer_bytes,
                    staging_disk_bytes=transaction.staging_disk_bytes,
                    elapsed_seconds=perf_counter() - started,
                    commit_generation=commit_result.generation,
                    committed=commit_result.committed,
                    backend=str(getattr(self.pool._backend, "name", type(self.pool._backend).__name__)),
                    overlap_enabled=self._is_cuda,
                    pipeline_depth=self.pipeline_depth,
                    d2h_bytes=output_bytes_written,
                    pinned_staging_capacity_bytes=pinned_capacity,
                    pinned_staging_peak_bytes=pinned_peak,
                    host_staging_capacity_bytes=staging_capacity,
                    host_staging_peak_bytes=staging_peak,
                    cleanup_errors=commit_result.cleanup_errors + tuple(self._cleanup_errors),
                    logical_page_shape=output_descriptor.page_shape,
                    execution_tile_shape=output_descriptor.page_shape,
                    candidate_payload_bytes_written=commit_result.candidate_payload_bytes_written,
                    published_payload_bytes=commit_result.published_payload_bytes,
                    commit_seconds=commit_seconds,
                )
            return StreamingResult(output_handle, report)
        except Exception as exc:
            cleanup_error = self._release_failed_readbacks(pending)
            if transaction is not None and not transaction._closed:
                transaction.rollback()
            pending.clear()
            if created_output and output_handle is not None and not committed:
                self.runtime.delete_matrix(output_handle)
            if cleanup_error is not None:
                raise StreamingExecutionError(
                    f"overlapped streaming failed ({exc}); cleanup also failed ({cleanup_error})"
                ) from exc
            raise
        finally:
            if h2d_staging is not None:
                try:
                    self.manager.reap(wait=True)
                    h2d_staging.close()
                except Exception as cleanup_exc:
                    # Retain the underlying pinned slots if an upload Event cannot
                    # be proven complete; never recycle memory still used by DMA.
                    self._record_cleanup_error("h2d-staging-close", cleanup_exc)
            if d2h_staging is not None:
                try:
                    d2h_staging.close()
                except Exception as cleanup_exc:
                    self._record_cleanup_error("d2h-staging-close", cleanup_exc)

    def reduce(self, source, reducer=None):
        """Keep arbitrary reductions on the proven v0.9 path in this release.

        A reducer may have global dependencies or return host scalars that
        synchronize the device. A later adapter contract will make reduction
        partials explicitly asynchronous. Map/update is the v1.0 overlapped path.
        """
        return super().reduce(source, reducer)

    def close(self):
        if self._owns_pipeline_streams:
            # Synchronize all work before releasing stream objects or staging.
            self.h2d_stream.synchronize()
            self.stream.synchronize()
            self.d2h_stream.synchronize()
            self.manager.reap(wait=True)
            self._owns_pipeline_streams = False
        else:
            super().close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
