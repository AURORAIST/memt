"""Bound-transaction, two-slot asynchronous semantic Page execution.

No publication here. Each invocation drains its own bounded window before
returning, so model-layer operands can remain on the caller's compute stream.
Uses the existing allocator, asynchronous residency, events and pinned pools.
"""

from collections import deque
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field, replace

import numpy as np

from .._internal import check_storage_room, host_window
from ..device.pinned_staging import PinnedHostStagingPool
from ..errors import ResourceBudgetExceeded, StreamingPlanError
from .compute_scope import ScratchLifetimePlan
from .page_output_executor import TileInputs, _validate
from .ready_window import DeferredReadyWindow


@dataclass(frozen=True)
class PipelineAdmission:
    tile_count: int
    depth: int
    pool_bytes: int
    residency_bytes: int
    input_slot_bytes: int
    input_slots: int
    output_slot_bytes: int
    staging_bytes: int
    scratch_arena_bytes: int = 0
    scratch_alignment: int = 1
    backpressure_drains: int = 0
    deferred_scan_candidates: int = 0
    deferred_queue_peak: int = 0


def _tiles(plan, coordinates):
    if coordinates is None:
        yield from plan.iter_tiles()
    else:
        for coordinate in coordinates:
            yield plan.tile(coordinate)


def _coordinates(coordinates):
    if coordinates is None:
        return None
    result = tuple(tuple(c) for c in coordinates)
    if len(set(result)) != len(result):
        raise ValueError("Duplicate output coordinate in pipeline")
    return result


def _admit(plan, coordinates, scratch=None):
    """Conservative fresh-pool upper estimate; not a reservation.

    Count alignment padding for every allocation, and do not assume
    cross-tile sharing even if two tiles read the same immutable version.
    """
    rt = plan.runtime
    alignment = rt.device_pool.alignment
    scratch_layout = None
    if scratch is not None:
        specs = tuple(getattr(scratch, "specs", ()))
        lifetimes = tuple(getattr(scratch, "lifetimes", ()))
        if not specs:
            raise TypeError("scratch must declare non-empty specs and lifetimes")
        if (not rt.device_pool.device.startswith("cuda")
                and any(spec.dtype == "bfloat16" for spec in specs)):
            raise ValueError("BF16 scratch requires the CUDA backend")
        scratch_layout = ScratchLifetimePlan.build(specs, lifetimes, alignment=alignment)
    count = max_tile = max_resident = max_inputs = max_input = max_output = 0
    for tile in _tiles(plan, coordinates):
        count += 1
        pairs = [(p.byte_length, np.dtype(p.dtype).alignment) for p in tile.input_pages]
        pairs += [(tile.output_bytes, np.dtype(plan.output.dtype).alignment),
                  (tile.workspace_bytes, 1)]
        if scratch_layout is not None:
            pairs.append((scratch_layout.arena_bytes, scratch_layout.alignment))
        padded = sum(size + max(alignment, a) - 1 for size, a in pairs if size)
        max_tile = max(max_tile, padded)
        max_resident = max(max_resident, tile.input_bytes)
        max_inputs = max(max_inputs, len(tile.input_pages))
        max_input = max(max_input, max((p.byte_length for p in tile.input_pages), default=0))
        max_output = max(max_output, tile.output_bytes)
    depth = min(2, count)
    # CPU test uploads are synchronous and need no input staging.
    cuda = rt.device_pool.device.startswith("cuda")
    input_slots = depth * max_inputs if cuda else 0
    staging = input_slots * max_input + depth * max_output
    result = PipelineAdmission(
        count, depth, depth * max_tile, depth * max_resident,
        max_input, input_slots, max_output, staging,
        0 if scratch_layout is None else scratch_layout.arena_bytes,
        1 if scratch_layout is None else scratch_layout.alignment,
    )
    if result.pool_bytes > rt.device_pool.capacity_bytes:
        raise StreamingPlanError("Two-slot Page pipeline exceeds DevicePool capacity")
    if result.residency_bytes > rt.device_residency.capacity_bytes:
        raise StreamingPlanError("Two-slot Page pipeline exceeds residency capacity")
    if cuda and staging > rt.budget.pinned_bytes:
        raise StreamingPlanError("Two-slot Page pipeline exceeds pinned Host budget")
    window = host_window(rt)
    # At most one source read/assembly and one output staging operation
    # on the control thread; reserve conservatively for both.
    pageable = 3 * max_input + 4 * max_output + min(64 << 10, window // 4)
    if pageable + (0 if cuda else staging) > window and count:
        raise StreamingPlanError("Two-slot Page pipeline exceeds pageable Host window")
    return result


def admit_page_output_pipeline(plan, *, coordinates=None, scratch=None):
    """Read-only advisory admission, before model-side operand allocation."""
    return _admit(plan, _coordinates(coordinates), scratch=scratch)


@dataclass
class _Flight:
    tile: object
    inputs: list = field(default_factory=list)
    buffers: list = field(default_factory=list)
    leases: list = field(default_factory=list)
    output: object = None
    output_buffer: object = None
    staging: object = None
    event: object = None
    scratch_scope: object = None
    metadata_entries: int = 0


class _PipelineScratchScope:
    """One Tile's ScratchLifetimePlan backed by its own event-protected lease."""

    def __init__(self, lease, specs, layout, stream, torch, device):
        self._lease = lease
        self._specs = {spec.name: spec for spec in specs}
        self._placements = {placement.name: placement for placement in layout.placements}
        self._phase = 0
        self._active = True
        self._stream = stream
        self._torch = torch
        self._device = device

    def _check_stream(self):
        if self._torch is not None and self._torch.cuda.current_stream(self._device) != self._stream:
            raise RuntimeError("Pipeline scratch lifetime requires its owning compute stream")

    def advance(self, phase):
        if not self._active:
            raise RuntimeError("Pipeline scratch scope is not active")
        self._check_stream()
        if type(phase) is not int or phase < self._phase:
            raise ValueError("Scratch phases must advance monotonically")
        self._phase = phase

    def view(self, name):
        if not self._active:
            raise RuntimeError("Pipeline scratch scope is not active")
        self._check_stream()
        spec = self._specs[name]
        placement = self._placements[name]
        if not placement.first <= self._phase <= placement.last:
            raise RuntimeError(f"Scratch {name} is not live in phase {self._phase}")
        return self._lease.view(spec.dtype, spec.shape, relative_offset=placement.offset)

    def close(self):
        # The enclosing DeviceLease.use_on(compute) records the completion
        # Event. Allocation release is deferred until that Event is complete.
        self._active = False


class _Pipeline:
    def __init__(self, tx, plan, admission, stream, *, scratch=None):
        self.tx, self.plan, self.admission = tx, plan, admission
        self.runtime = tx.runtime
        self.manager = self.runtime.device_residency
        self.pool = self.runtime.device_pool
        self.pending = deque()
        self.h2d_pool = self.d2h_pool = None
        self.h2d = self.d2h = self.compute = None
        self.active = False
        self.torch = None
        self.requested_stream = stream
        self.scratch = scratch
        self.scratch_specs = () if scratch is None else tuple(scratch.specs)
        self.scratch_layout = (None if scratch is None else ScratchLifetimePlan.build(
            self.scratch_specs, tuple(scratch.lifetimes), alignment=self.pool.alignment))

    def open(self):
        a = self.admission
        if self.pool.device.startswith("cuda"):
            import torch
            self.torch = torch
            device = torch.device(self.pool.device)
            self.compute = (torch.cuda.current_stream(device)
                            if self.requested_stream is None else self.requested_stream)
            if torch.device(self.compute.device) != device:
                raise ValueError("Compute stream belongs to another device")
            self.h2d = torch.cuda.Stream(device=device)
            self.d2h = torch.cuda.Stream(device=device)
        elif self.requested_stream is not None:
            raise ValueError("CPU pipeline does not take a CUDA stream")
        if a.input_slots:
            self.h2d_pool = PinnedHostStagingPool(
                a.input_slot_bytes, slots=a.input_slots,
                pin_memory=True, device=self.pool.device)
        if a.depth:
            self.d2h_pool = PinnedHostStagingPool(
                a.output_slot_bytes, slots=a.depth,
                pin_memory=self.torch is not None, device=self.pool.device)

    def _allocate(self, item, size, alignment, owner):
        buffer = self.manager.allocate_workspace_buffer(size, owner=owner, alignment=alignment)
        item.buffers.append(buffer)
        lease = buffer.lease(owner=owner)
        item.leases.append(lease)
        return lease

    def launch(self, tile, kernel, *, planning_lease=None):
        # Install ownership before the first allocation. Even a partially
        # submitted tile stays reachable if exception cleanup cannot fence it.
        item = _Flight(tile)
        charge = len(tile.reads) + 2 * len(tile.input_pages) + len(tile.fragments)
        # The Flight owns its metadata until all device uses are fenced.
        # Drain older work if the optional overlap cannot fit this budget.
        if planning_lease is not None:
            charge = planning_lease.take(self.runtime)
        else:
            while not self.runtime._try_reserve_planning_entries(charge):
                if not self.pending:
                    raise ResourceBudgetExceeded("Pipeline Flight metadata budget exhausted")
                self.finalize_oldest()
        item.metadata_entries = charge
        try:
            self.pending.append(item)
        except BaseException:
            self.runtime._release_planning_entries(charge)
            raise
        for page in tile.input_pages:
            binding = self.plan.sources[page.source]
            lease = binding.handle.lease_device_page_async(
                page.coordinate, snapshot=binding.snapshot,
                staging_pool=self.h2d_pool, copy_stream=self.h2d,
                owner="page-pipeline-input")
            item.inputs.append(lease)
            if lease.page_version_id != page.page_version_id:
                raise RuntimeError("Input version changed since plan")
        item.output = self._allocate(item, tile.output_bytes,
                                    np.dtype(self.plan.output.dtype).alignment,
                                    "page-pipeline-output")
        # Keep the actual owner handle explicit; the Flight also owns input,
        # workspace and optional scratch buffers in the same resource lists.
        item.output_buffer = item.buffers[-1]
        scratch_lease = None
        if tile.workspace_bytes:
            scratch_lease = self._allocate(item, tile.workspace_bytes, 1, "page-pipeline-workspace")
        arena_lease = None
        if self.scratch_layout is not None and self.scratch_layout.arena_bytes:
            arena_lease = self._allocate(
                item, self.scratch_layout.arena_bytes, self.scratch_layout.alignment,
                "page-pipeline-scratch-arena")
            item.scratch_scope = _PipelineScratchScope(
                arena_lease, self.scratch_specs, self.scratch_layout,
                self.compute, self.torch, self.pool.device)
        for lease in item.inputs:
            lease.wait_ready_on(self.compute)
        context = (nullcontext() if self.torch is None
                   else self.torch.cuda.stream(self.compute))
        with context, ExitStack() as uses:
            for lease in item.inputs:
                uses.enter_context(lease.use_on(self.compute))
            uses.enter_context(item.output.use_on(self.compute))
            if scratch_lease is not None:
                uses.enter_context(scratch_lease.use_on(self.compute))
            if arena_lease is not None:
                uses.enter_context(arena_lease.use_on(self.compute))
            inputs = TileInputs(tuple(lease.view() for lease in item.inputs), tile)
            out = item.output.view(self.plan.output.dtype, tile.output.shape)
            scratch = (None if scratch_lease is None else
                       scratch_lease.view("uint8", (tile.workspace_bytes,)))
            try:
                if item.scratch_scope is None:
                    returned = kernel(inputs, out, scratch, tile, self.compute)
                else:
                    returned = kernel(inputs, out, scratch, tile, self.compute, item.scratch_scope)
                if returned is not None:
                    raise TypeError("Page kernel must write output and return None")
            finally:
                if item.scratch_scope is not None:
                    item.scratch_scope.close()

    def queue_readback(self, item):
        item.staging = self.d2h_pool.acquire()
        item.output.retain_until_complete(item.staging)
        item.output.wait_on(self.d2h)
        item.event = item.output.copy_to_host_async(
            item.staging.host_buffer, item.tile.output_bytes, self.d2h)

    def _release(self, item):
        # Call only after the item's completion has been fenced, or all
        # pipeline streams synchronized on failure. Do not wait on unrelated
        # later tiles during normal retirement.
        if item.scratch_scope is not None:
            item.scratch_scope.close()
        for lease in reversed(item.inputs):
            lease.close(wait=False)
        for lease in reversed(item.leases):
            lease.close(wait=False)
        for buffer in reversed(item.buffers):
            buffer.close()
        self.manager.reap(wait=False)
        if item.staging is not None:
            item.staging.close()
        # On a cleanup failure keep the charge on this reachable Flight.
        if item.metadata_entries:
            self.runtime._release_planning_entries(item.metadata_entries)
            item.metadata_entries = 0

    def finalize_oldest(self):
        item = self.pending[0]
        self.queue_readback(item)
        item.event.synchronize()
        check_storage_room(self.runtime, item.tile.output_bytes)
        payload = item.staging._numpy_view(
            self.plan.output.dtype, item.tile.output.shape, item.tile.output_bytes)
        # The complete physical Page is staged synchronously before the
        # pinned buffer may be recycled. No old-page read/merge.
        receipt = self.tx._put_staged_page(item.tile.coordinate, payload)
        del payload

        if self.runtime.retain_backed_outputs:
            # D2H completion alone is insufficient: retire the output's
            # Compute and D2H DeviceLease events before moving its allocation.
            output_lease = item.output
            output_buffer = item.output_buffer
            output_lease.close(wait=True)
            if self.pool.has_lease(output_lease.lease_id):
                raise RuntimeError("Pipeline output Lease retirement is unconfirmed")
            item.leases.remove(output_lease)
            item.output = None
            if self.tx._retain_backed_output(
                item.tile.coordinate, output_buffer, receipt
            ):
                # The manager owns the moved handle. Remove every producer
                # reference before generic Flight cleanup can close it.
                item.buffers.remove(output_buffer)
            item.output_buffer = None

        self._release(item)
        self.pending.popleft()

    def close(self):
        if self.active:
            raise RuntimeError("Cannot roll back inside an active Page pipeline")
        # On failure, fence even if an event could not be recorded. Retain
        # owners on the Transaction until this entire cleanup succeeds.
        for stream in (self.h2d, self.compute, self.d2h):
            if stream is not None:
                stream.synchronize()
        while self.pending:
            self._release(self.pending[0])
            self.pending.popleft()
        self.manager.reap(wait=True)
        if self.h2d_pool is not None:
            self.h2d_pool.close()
            self.h2d_pool = None
        if self.d2h_pool is not None:
            self.d2h_pool.close()
            self.d2h_pool = None


def execute_page_output_pipeline(tx, plan, kernel, *, coordinates=None, stream=None,
                                  selector=None, ready_window=8, scratch=None, candidate_source=None):
    """Stage a full plan or selected Pages with at most two in flight.

    ``selector`` optionally chooses one Page coordinate from a bounded tuple
    of ready PageTilePlans before each launch. When ``coordinates`` is given,
    it restricts the legal set and the selector reorders only within that set.
    The selector runs after prior launches, so its read-only resource observation
    includes in-flight leases
    and output/workspace allocations. It must not allocate, pin, or submit work.
    Callbacks remain serial submissions on the compute stream. The call drains
    before returning; a failure poisons the entire transaction.

    When ``scratch`` is supplied, each in-flight Tile receives a distinct
    ScratchLifetimePlan arena as a sixth kernel argument. Its DeviceLease records
    the compute-stream Event; no stream synchronization is needed to retire it.
    """
    _validate(tx, plan)
    if not callable(kernel):
        raise TypeError("kernel must be callable")
    # Coordinates define the legal output set; the selector may reorder
    # only within that declared subset.
    if candidate_source is not None and (not callable(candidate_source) or selector is not None or coordinates is not None):
        raise ValueError("candidate_source requires a full plan without selector or coordinate subset")
    if selector is not None and not callable(selector):
        raise TypeError("selector must be callable")
    if type(ready_window) is not int or ready_window <= 0:
        raise ValueError("ready_window must be a positive integer")
    rt = tx.runtime
    # Reuse the Runtime execution gate; external controllers must also
    # serialize direct Runtime/Transaction/device-pool access.
    with rt._execution_lock:
        _validate(tx, plan)
        try:
            coords = _coordinates(coordinates)
            admission = _admit(plan, coords, scratch=scratch)
            if not admission.tile_count:
                return admission
            pipeline = _Pipeline(tx, plan, admission, stream, scratch=scratch)
            tx._device_pipeline = pipeline
            pipeline.active = True
            pipeline.open()
            if candidate_source is not None:
                from contextlib import closing

                backpressure_drains = 0

                def drain():
                    nonlocal backpressure_drains
                    if not pipeline.pending:
                        return False
                    pipeline.finalize_oldest()
                    backpressure_drains += 1
                    return True

                launched = 0
                with closing(candidate_source(drain)) as candidates:
                    for candidate in candidates:
                        # Internal candidate sources may pass an already bound
                        # physical plan, avoiding duplicate dependency resolution.
                        from .page_output_plan import PageTilePlan
                        planning_lease = None
                        if (isinstance(candidate, tuple) and len(candidate) == 2
                                and isinstance(candidate[0], PageTilePlan)):
                            tile, planning_lease = candidate
                        else:
                            tile = (candidate if isinstance(candidate, PageTilePlan)
                                    else plan.tile(candidate))
                        pipeline.launch(tile, kernel, planning_lease=planning_lease)
                        launched += 1
                        if len(pipeline.pending) >= admission.depth:
                            pipeline.finalize_oldest()
                if launched != admission.tile_count:
                    raise RuntimeError("Pipeline candidate count mismatch")
                admission = replace(admission, backpressure_drains=backpressure_drains)
            elif selector is None:
                for tile in _tiles(plan, coords):
                    pipeline.launch(tile, kernel)
                    if len(pipeline.pending) >= admission.depth:
                        pipeline.finalize_oldest()
            else:
                cursor = DeferredReadyWindow(
                    plan, _tiles(plan, coords), window=ready_window,
                    reserve=rt._try_reserve_planning_entries,
                    release=rt._release_planning_entries,
                )
                try:
                    backpressure_drains = 0
                    deferred_scan_candidates = 0
                    while cursor.ready:
                        try:
                            selected_coordinate = selector(tuple(cursor.ready))
                            selected = cursor.pop_selected(selected_coordinate)
                        except ResourceBudgetExceeded as blocked_error:
                            # A previously launched Tile may be the only reason
                            # the current window is blocked. Drain it first and
                            # re-observe the same bounded window.
                            if pipeline.pending:
                                pipeline.finalize_oldest()
                                backpressure_drains += 1
                                continue
                            # With no in-flight work left, scan deferred and future
                            # coordinates in bounded chunks. The queue stores only
                            # coordinates and remains restricted to the declared
                            # coordinate subset.
                            selected, scanned = cursor.scan_after_blocked(
                                selector, blocked_error
                            )
                            deferred_scan_candidates += scanned

                        pipeline.launch(selected, kernel)
                        cursor.refill()
                        if len(pipeline.pending) >= admission.depth:
                            pipeline.finalize_oldest()
                    admission = replace(
                        admission,
                        backpressure_drains=backpressure_drains,
                        deferred_scan_candidates=deferred_scan_candidates,
                        deferred_queue_peak=cursor.deferred_peak,
                    )
                finally:
                    cursor.close()
            while pipeline.pending:
                pipeline.finalize_oldest()
            pipeline.active = False
            pipeline.close()
            tx._device_pipeline = None
            return admission
        except BaseException as error:
            tx._device_candidate_failed = True
            pipeline = tx._device_pipeline
            if pipeline is not None:
                pipeline.active = False
                try:
                    pipeline.close()
                except BaseException as cleanup:
                    add_note = getattr(error, "add_note", None)
                    if add_note is not None:
                        add_note(f"Page pipeline cleanup remains owned: {cleanup}")
                else:
                    tx._device_pipeline = None
            raise
