"""Live PageVersion-aware selection for serial and two-slot Page execution.

This is a bounded ready-window scheduler for an existing bound transaction,
not a new allocator. Only policies whose output Pages are independent and
whose callback is order-independent may opt into Tile reordering.
"""

from dataclasses import dataclass
from time import perf_counter

from ...errors import ResourceBudgetExceeded
from ...execution.compute_scope import DeviceComputeScope, ScratchLifetimePlan
from ...execution.page_output_executor import _validate, execute_page_tile
from ...execution.ready_window import DeferredReadyWindow
from ..batch.tile_scratch import TileScratchAdmission, _page_upper, preflight_tile_scratch
from ..batch.vabp import choose_ready
from ..live.resource_availability import observe_resources


@dataclass(frozen=True)
class LivePageReport:
    completed_tiles: int
    candidate_count: int
    max_ready_tiles: int
    estimated_missing_input_bytes: int
    observed_upload_bytes: int
    observed_upload_count: int
    observed_evictions: int
    selection_seconds: float
    scratch_admission: TileScratchAdmission | None = None
    resource_blocked_candidates: int = 0
    pipeline_depth: int = 1
    cuda_pipeline: bool = False
    pipeline_pool_bytes: int = 0
    pipeline_staging_bytes: int = 0
    backpressure_drains: int = 0
    deferred_scan_candidates: int = 0
    deferred_queue_peak: int = 0


def execute_live_page_plan(tx, plan, kernel, *, ready_window=8, stream=None, scratch=None):
    """Stage independent output Pages with a bounded, live ready window.

    No output publication. Caller owns snapshots and transaction; callback
    order must be unobservable except for its independent destination Page.
    No layer/head reordering of adapters with fixed scratch phases.
    With TileScratch, kernel receives an extra final argument: the active
    DeviceComputeScope. Its phases and borrowed views are local to each Tile.
    When the full active window is blocked, the scheduler scans deferred and
    future coordinates in bounded chunks; only coordinates are retained.
    """
    _validate(tx, plan)
    if type(ready_window) is not int or ready_window <= 0:
        raise ValueError("ready_window must be a positive integer")
    if not callable(kernel):
        raise TypeError("kernel must be callable")
    rt = tx.runtime
    manager = rt.device_residency
    with rt._execution_lock:
        _validate(tx, plan)
        try:
            # Full feasibility check before staging any output. The real
            # DevicePool still enforces its capacity on every allocation.
            plan.preflight()
            scratch_admission = None if scratch is None else preflight_tile_scratch(plan, scratch)
            scratch_layout = None if scratch is None else ScratchLifetimePlan.build(
                scratch.specs, scratch.lifetimes, alignment=rt.device_pool.alignment)
            before = manager.stats()
            cursor = DeferredReadyWindow(plan, plan.iter_tiles(), window=ready_window)
            completed = candidates = maximum = predicted = 0
            seconds = 0.0
            blocked_count = deferred_scan_candidates = 0

            def select(candidates_window):
                nonlocal candidates, maximum, predicted, seconds, blocked_count
                started = perf_counter()
                try:
                    manager.reap()
                    observation = observe_resources(manager)
                    eligible = []
                    blocked = []
                    for index, tile in enumerate(candidates_window):
                        reason = observation.obstruction(
                            tile, plan.output.dtype, scratch_layout
                        )
                        if reason is None:
                            eligible.append((index, tile))
                        else:
                            blocked.append((tile.coordinate, reason))
                    candidates += len(candidates_window)
                    maximum = max(maximum, len(candidates_window))
                    blocked_count += len(blocked)
                    if not eligible:
                        raise ResourceBudgetExceeded(
                            "All ready Tiles blocked under current ownership: "
                            f"{blocked}"
                        )

                    def cost(item):
                        seen = set()
                        total = 0
                        for page in item[1].input_pages:
                            version = page.page_version_id
                            if version not in seen:
                                seen.add(version)
                                if version not in observation.available_versions:
                                    total += page.byte_length
                        return total

                    selected, missing = choose_ready(
                        eligible, cost=cost, tie_break=lambda item: item[0]
                    )
                    predicted += missing
                    return selected[1].coordinate
                finally:
                    seconds += perf_counter() - started

            while cursor.ready:
                try:
                    selected_coordinate = select(tuple(cursor.ready))
                    tile = cursor.pop_selected(selected_coordinate)
                except ResourceBudgetExceeded as blocked_error:
                    tile, scanned = cursor.scan_after_blocked(select, blocked_error)
                    deferred_scan_candidates += scanned

                if scratch is None:
                    execute_page_tile(tx, plan, tile.coordinate, kernel, stream=stream)
                else:
                    # Each Tile owns a fresh scope; phases never span Tiles.
                    # Scope fences and releases the arena before the next choice.
                    with DeviceComputeScope(rt, scratch.specs, lifetimes=scratch.lifetimes,
                                            page_working_bytes=_page_upper(tile, plan),
                                            stream=stream) as scope:
                        def scoped_kernel(inputs, output, workspace, tile, stream):
                            return kernel(inputs, output, workspace, tile, stream, scope)
                        execute_page_tile(tx, plan, tile.coordinate, scoped_kernel, stream=scope.stream)
                completed += 1
                cursor.refill()
            after = manager.stats()
            return LivePageReport(
                completed, candidates, maximum, predicted,
                after.upload_bytes - before.upload_bytes,
                after.upload_count - before.upload_count,
                after.eviction_count - before.eviction_count,
                seconds, scratch_admission, blocked_count,
                deferred_scan_candidates=deferred_scan_candidates,
                deferred_queue_peak=cursor.deferred_peak,
            )
        except BaseException:
            tx._device_candidate_failed = True
            raise



def execute_live_page_pipeline(tx, plan, kernel, *, coordinates=None, ready_window=8,
                                scratch=None, scratch_admission=None):
    """Run live VABP selection inside the bounded two-slot Page pipeline.

    The wrapper owns the Runtime execution lock across admission, before/after
    metrics, selection and execution. The underlying pipeline re-enters the
    same RLock while retaining ownership of streams, leases and Events.
    """
    _validate(tx, plan)
    with tx.runtime._execution_lock:
        return _execute_live_page_pipeline_locked(
            tx, plan, kernel, coordinates=coordinates, ready_window=ready_window,
            scratch=scratch, scratch_admission=scratch_admission,
        )


def _execute_live_page_pipeline_locked(tx, plan, kernel, *, coordinates=None,
                                       ready_window=8, scratch=None,
                                       scratch_admission=None):
    """Run live VABP selection inside R2's bounded two-slot Page pipeline.

    Optional coordinates restrict the legal output set (for example, one
    MemT Layer's Head Pages). VABP chooses only within that subset and its
    bounded ready window. The existing Page pipeline owns H2D/compute/D2H
    streams, pinned staging, DeviceLease Events, output staging and failure
    cleanup. Each observation is captured after previous launches, so
    in-flight allocations and UPLOADING PageVersions participate.
    """
    from ...execution.page_output_pipeline import _coordinates, execute_page_output_pipeline

    _validate(tx, plan)
    coords = _coordinates(coordinates)
    if type(ready_window) is not int or ready_window <= 0:
        raise ValueError("ready_window must be a positive integer")
    if not callable(kernel):
        raise TypeError("kernel must be callable")
    rt = tx.runtime
    manager = rt.device_residency
    scratch_layout = None if scratch is None else ScratchLifetimePlan.build(
        scratch.specs, scratch.lifetimes, alignment=rt.device_pool.alignment)
    if scratch is not None:
        if scratch_admission is None:
            scratch_admission = preflight_tile_scratch(plan, scratch, coordinates=coords)
        elif ((None if scratch_admission.coordinates is None else frozenset(scratch_admission.coordinates))
              != (None if coords is None else frozenset(coords))):
            raise ValueError("TileScratch admission does not match the declared Page coordinate set")
    elif scratch_admission is not None:
        raise ValueError("scratch_admission requires a matching TileScratch declaration")

    before = manager.stats()
    state = {"completed": 0, "candidates": 0, "maximum": 0,
             "predicted": 0, "seconds": 0.0, "blocked": 0}

    def select(ready):
        started = perf_counter()
        try:
            # Nonblocking reap makes completed uploads visible without waiting
            # for the other in-flight Tile's compute or D2H completion.
            manager.reap(wait=False)
            observation = observe_resources(manager)
            eligible = []
            blocked = []
            for index, tile in enumerate(ready):
                reason = observation.obstruction(tile, plan.output.dtype, scratch_layout)
                if reason is None:
                    eligible.append((index, tile))
                else:
                    blocked.append((tile.coordinate, reason))
            state["candidates"] += len(ready)
            state["maximum"] = max(state["maximum"], len(ready))
            state["blocked"] += len(blocked)
            if not eligible:
                raise ResourceBudgetExceeded(
                    f"All ready pipeline Tiles blocked under current in-flight ownership: {blocked}"
                )

            def missing(item):
                seen = set()
                total = 0
                for page in item[1].input_pages:
                    version = page.page_version_id
                    if version not in seen:
                        seen.add(version)
                        if version not in observation.available_versions:
                            total += page.byte_length
                return total

            selected, cost = choose_ready(
                eligible, cost=missing, tie_break=lambda item: item[0]
            )
            state["predicted"] += cost
            state["completed"] += 1
            return selected[1].coordinate
        finally:
            state["seconds"] += perf_counter() - started

    try:
        admission = execute_page_output_pipeline(
            tx, plan, kernel, coordinates=coords, selector=select,
            ready_window=ready_window, scratch=scratch)
        after = manager.stats()
        return LivePageReport(
            state["completed"], state["candidates"], state["maximum"], state["predicted"],
            after.upload_bytes - before.upload_bytes,
            after.upload_count - before.upload_count,
            after.eviction_count - before.eviction_count,
            state["seconds"], scratch_admission, state["blocked"],
            admission.depth, rt.device_pool.device.startswith("cuda"),
            admission.pool_bytes, admission.staging_bytes,
            admission.backpressure_drains, admission.deferred_scan_candidates,
            admission.deferred_queue_peak,
        )
    except BaseException:
        tx._device_candidate_failed = True
        raise
