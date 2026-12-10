"""Bounded cross-transaction page execution using existing ProtectedWindow.

Stage only: each transaction retains its independent publication boundary.
One in-flight page per lane; no threads or second resource scheduler.
"""
from contextlib import ExitStack, closing
from dataclasses import dataclass
from time import monotonic_ns, perf_counter

import numpy as np

from memt_stack.matrix_memory._internal import host_window
from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
from memt_stack.matrix_memory.planning.batch.completion import (
    _ProtectedExecution,
    _ProtectedPlanning,
)
from memt_stack.matrix_memory.planning.batch.page_graph_arena import (
    page_graph_batch_enabled,
    page_graph_transport_enabled,
)
from memt_stack.matrix_memory.planning.update.update_runtime import _planning_declaration
from memt_stack.matrix_memory.planning.update.update_scheduler import iter_update_candidates

from .native_group import NativeGroupLane, prepare_native_group


@dataclass(frozen=True)
class NativeGroupUpdate:
    authority: object
    transaction: object
    admission: object
    kernel: object
    # Source Snapshot bound by the Operation; defaults to the transaction base.
    source_snapshot: object = None
    # Optional per-lane CUDA Graph arena used by the kernel body.
    arena: object = None


@dataclass(frozen=True)
class NativeGroupReport:
    pages: tuple
    max_pending: int
    async_dma: bool
    receipts: tuple
    resident_hits: tuple = ()
    retained_outputs: tuple = ()
    schedule: str = "fifo"
    estimated_transfer_bytes: tuple = ()
    actual_transfer_bytes: tuple = ()
    scheduler_seconds: float = 0.0
    ready_window: int = 8
    fallback_reason: str | None = None
    graph_captures: int = 0
    graph_replays: int = 0
    graph_fallback_reason: str | None = None


def stage_native_group(group, updates, *, async_dma=True, schedule="vabp", ready_window=8):
    """Preflight both fixed-geometry subsets, stage in round-robin waves.

    CUDA uses one compute stream and one input/output staging pool per lane.
    CPU uses the same event/order contract without claiming device overlap.
    Insufficient staging is a pre-launch refusal, not an implicit retry.
    """
    updates = tuple(updates)
    if schedule not in ("fifo", "vabp", "ve-vabp"):
        raise ValueError("invalid native group schedule")
    if type(ready_window) is not int or ready_window <= 0:
        raise ValueError("ready_window must be a positive integer")
    if not updates or tuple(u.authority.operation for u in updates) != group.operations:
        raise ValueError("updates must match the selected group")
    rt = updates[0].transaction.runtime
    cuda = rt.device_pool.device.startswith("cuda")
    use_dma = cuda and async_dma
    arena_slots = [u.arena for u in updates if u.arena is not None]
    graph_before = [(s.captures, s.replays) for s in arena_slots]
    if any(u.transaction.runtime is not rt or u.authority.group is not group for u in updates):
        raise ValueError("native group requires one runtime")
    with rt._execution_lock, ExitStack() as stack:
        lanes, planners, counts = [], [], [0] * len(updates)
        planning_credit_requests = []
        estimated_transfer = [0] * len(updates)
        actual_transfer = [0] * len(updates)
        scheduler_seconds = 0.0
        try:
            for u in updates:
                tx, admission = u.transaction, u.admission
                admission.bound.validate_transaction(tx)
                spec = admission.bound.geometry.spec
                if (spec.target != tx.base_descriptor or spec.sparse or spec.fill_new
                        or not spec._full_page_writes or tx._completion is None
                        or admission.coordinates is None
                        or tx._device_tile_cleanup is not None):
                    raise ValueError("group staging requires reserved fixed full-page subsets")
                coords = tuple(admission.coordinates)
                tx._completion.validate_subset(tx, coords)
                stack.enter_context(_planning_declaration(rt, spec, coords))
                summary = admission.preflight()
                if summary.tile_count != len(coords) or not coords:
                    raise ValueError("group plan coverage mismatch")
                tile_entries = per_plan = max_inputs = max_input = 0
                # Track only already-resident identities, bounded by the
                # physical ledger, rather than retaining every cold Page ID.
                resident_ids = (set(u.authority.residency._resident)
                                if u.authority.residency is not None else set())
                input_versions = set()
                alignment = max(rt.device_pool.alignment, np.dtype(spec.target.dtype).alignment)
                for transition, plan in admission.iter_page_plans():
                    tile = plan.tile(transition.coordinate)
                    entries = len(tile.reads) + 2 * len(tile.input_pages) + len(tile.fragments)
                    tile_entries = max(tile_entries, entries)
                    per_plan = max(per_plan, 1 + entries + len(transition.writes)
                                   + len(transition.preserve) + len(transition.initialize)
                                   + len(transition.source_fragments))
                    max_inputs = max(max_inputs, len(tile.input_pages))
                    for page in tile.input_pages:
                        if page.page_version_id in resident_ids:
                            input_versions.add(page.page_version_id)
                        max_input = max(max_input, page.byte_length)
                        alignment = max(alignment, np.dtype(page.dtype).alignment)
                        if 4 * page.byte_length > host_window(rt):
                            raise ResourceBudgetExceeded("group input exceeds pageable Host window")
                u.authority.input_versions = frozenset(input_versions)
                planning_credit_requests.append(2 * len(input_versions) + 2 * ready_window + 1)
                extra = max(0, per_plan - tx._completion.tile_entries)
                if extra:
                    if not rt._try_reserve_planning_entries(extra):
                        raise ResourceBudgetExceeded("group planning budget exhausted")
                    stack.callback(rt._release_planning_entries, extra)
                stream = None
                if cuda:
                    import torch
                    stream = torch.cuda.Stream(device=rt.device_pool.device)
                    # Projection/source tensors may have been produced on the caller stream.
                    stream.wait_stream(torch.cuda.current_stream(device=rt.device_pool.device))
                graph_pages = getattr(u.kernel, "graph_pages", None)
                if graph_pages is not None and (
                        rt.retain_backed_outputs or not cuda
                        or not page_graph_transport_enabled()):
                    graph_pages = None
                transfer = (None if graph_pages is not None
                            else (_ProtectedExecution(rt) if use_dma else None))
                lane_snapshot = (tx.base_snapshot if u.source_snapshot is None
                                 else u.source_snapshot)
                lanes.append(NativeGroupLane(u.authority, tx, lane_snapshot, coords,
                                            summary.minimum_pool_bytes, alignment, transfer,
                                            (max_input, max_inputs, summary.max_output_bytes),
                                            stream, graph_pages))
                planners.append(_ProtectedPlanning(tile_entries, 0))
            effective_schedule = schedule
            fallback_reason = None
            if schedule == "ve-vabp":
                requested_credits = sum(planning_credit_requests)
                if rt._try_reserve_planning_entries(requested_credits):
                    stack.callback(rt._release_planning_entries, requested_credits)
                    for planner, credits in zip(planners, planning_credit_requests, strict=True):
                        planner.credits = credits
                else:
                    effective_schedule = "vabp"
                    fallback_reason = "VE-VABP metadata budget unavailable; fell back to VABP"
            peak = 0
            graph_streams = []
            with prepare_native_group(group, lanes):
                for lane in lanes:
                    streams = []
                    for slot_id, window in enumerate(lane.authority.windows):
                        window.graph_slot_id = slot_id
                        window.graph_stream = None
                        if lane.graph_pages is None:
                            continue
                        if slot_id == 0:
                            target = lane.stream
                        else:
                            target = torch.cuda.Stream(device=rt.device_pool.device)
                            target.wait_stream(
                                torch.cuda.current_stream(device=rt.device_pool.device)
                            )
                        window.graph_stream = target
                        streams.append(target)
                    if streams:
                        graph_streams.append(streams)
                group.start()
                with ExitStack() as candidates_stack:
                    authorized_versions = tuple(
                        frozenset(lane.authority.windows[0].authorized_input_versions)
                        for lane in lanes
                    )
                    cursors = [
                        candidates_stack.enter_context(closing(iter_update_candidates(
                            u.admission, schedule=effective_schedule, ready_window=ready_window,
                            protected=planner, available_versions=authorized_versions[i],
                        ))) for i, (u, planner) in enumerate(zip(updates, planners, strict=True))
                    ]
                    # staged: inputs already copied (H2D issued), kernel pending.
                    # inflight: kernel enqueued, readback not yet finished.
                    staged = [[] for _ in updates]
                    inflight = [[] for _ in updates]
                    exhausted = [False] * len(updates)

                    def finish_oldest(i):
                        u, lane = updates[i], lanes[i]
                        window = inflight[i].pop(0)
                        window.finish(u.transaction, transfer=lane.transfer)
                        actual_transfer[i] += u.authority.after_tile(window)

                    def free_window(i):
                        used = {window for window, _ in staged[i]} | set(inflight[i])
                        for window in updates[i].authority.windows:
                            if window not in used:
                                return window
                        return None

                    def batch_activate(i, pairs):
                        """One graph replay for several already-prefetched pages."""
                        u, lane = updates[i], lanes[i]
                        tx = u.transaction
                        runtime = tx.runtime
                        device = runtime.device_pool.device
                        entries, windows = [], []
                        started = monotonic_ns()
                        try:
                            for window, candidate in pairs:
                                tile_id = ",".join(
                                    str(q) for q in candidate.physical.coordinate)
                                entries.append((
                                    window._graph_slot_id, window._graph_index,
                                    window._graph_host, window._graph_source,
                                    window._graph_launch, tile_id,
                                ))
                                windows.append(window)
                            stream = windows[0].graph_stream or lane.stream
                            import torch

                            with torch.cuda.stream(stream):
                                pendings = windows[0]._graph_arena.submit_batch(
                                    [entry[:5] for entry in entries])
                        except BaseException as exc:
                            for entry in entries:
                                runtime._record_resource_event(
                                    "kernel", object_id=tx.object_id,
                                    logical_version=str(tx.base_manifest.generation),
                                    transaction_id=tx.transaction_id, tile_id=entry[5],
                                    start_ns=started, end_ns=monotonic_ns(),
                                    status="failed", reason=type(exc).__name__,
                                    metadata={
                                        "operation": "batch_page_graph",
                                        "device": device,
                                        "timing_scope": "host_enqueue",
                                    },
                                )
                            raise
                        for window, pending, entry in zip(
                                windows, pendings, entries, strict=True):
                            window._graph_pending = pending
                            runtime._record_resource_event(
                                "kernel", object_id=tx.object_id,
                                logical_version=str(tx.base_manifest.generation),
                                transaction_id=tx.transaction_id, tile_id=entry[5],
                                start_ns=started, end_ns=monotonic_ns(),
                                status="submitted",
                                metadata={
                                    "operation": "batch_page_graph",
                                    "device": device,
                                    "timing_scope": "host_enqueue",
                                },
                            )

                    def advance(i):
                        nonlocal scheduler_seconds
                        u, lane = updates[i], lanes[i]
                        prefetched_now = False
                        if not exhausted[i]:
                            window = free_window(i)
                            if window is None and inflight[i]:
                                finish_oldest(i)
                                window = free_window(i)
                            if window is not None:
                                started = perf_counter()
                                candidate = next(cursors[i], None)
                                scheduler_seconds += perf_counter() - started
                                if candidate is None:
                                    exhausted[i] = True
                                else:
                                    seen_versions = set()
                                    for page in candidate.physical.input_pages:
                                        if (page.page_version_id not in authorized_versions[i]
                                                and page.page_version_id not in seen_versions):
                                            estimated_transfer[i] += page.byte_length
                                            seen_versions.add(page.page_version_id)
                                    u.authority.before_tile(candidate.physical, window)
                                    entry = (
                                        lane.graph_pages.get(tuple(candidate.physical.coordinate))
                                        if lane.graph_pages is not None else None
                                    )
                                    if entry is not None:
                                        index, launch = entry
                                        window.graph_prefetch(
                                            u.transaction, candidate.plan, candidate.physical,
                                            u.arena, index, launch,
                                        )
                                    else:
                                        # Issue this Page's H2D before any kernel so
                                        # it overlaps the previously prefetched one.
                                        window.prefetch(u.transaction, candidate.plan,
                                                        candidate.physical, lane.transfer)
                                    staged[i].append((window, candidate))
                                    counts[i] += 1
                                    prefetched_now = True
                        # 批量提交：同 lane 的两个已预取页用一次 graph replay 发出。
                        batched = False
                        if (staged[i] and len(staged[i]) >= 2
                                and page_graph_batch_enabled()
                                and staged[i][0][0]._graph_arena is not None
                                and staged[i][1][0]._graph_arena
                                is staged[i][0][0]._graph_arena):
                            pair = [staged[i][0], staged[i][1]]
                            del staged[i][:2]
                            batch_activate(i, pair)
                            inflight[i].extend(window for window, _ in pair)
                            batched = True
                        # Launch an older prefetched Page only after the newest
                        # input copy is queued; this is the overlap window.
                        if (not batched and staged[i]
                                and (len(staged[i]) >= 2 or not prefetched_now)):
                            window, candidate = staged[i].pop(0)
                            tx = u.transaction
                            runtime = tx.runtime
                            device = runtime.device_pool.device
                            tile_id = ",".join(str(q) for q in candidate.physical.coordinate)
                            started_ns = monotonic_ns()
                            try:
                                window.activate(tx, u.kernel, candidate.transition,
                                                lane.stream, transfer=lane.transfer)
                            except BaseException as exc:
                                runtime._record_resource_event(
                                    "kernel", object_id=tx.object_id,
                                    logical_version=str(tx.base_manifest.generation),
                                    transaction_id=tx.transaction_id, tile_id=tile_id,
                                    start_ns=started_ns, end_ns=monotonic_ns(),
                                    status="failed", reason=type(exc).__name__,
                                    metadata={
                                        "operation": getattr(
                                            u.kernel, "__name__", type(u.kernel).__name__),
                                        "device": device,
                                        "timing_scope": (
                                            "host_enqueue" if device.startswith("cuda")
                                            else "host_execution"),
                                    },
                                )
                                raise
                            runtime._record_resource_event(
                                "kernel", object_id=tx.object_id,
                                logical_version=str(tx.base_manifest.generation),
                                transaction_id=tx.transaction_id, tile_id=tile_id,
                                start_ns=started_ns, end_ns=monotonic_ns(),
                                status=("submitted" if device.startswith("cuda")
                                        else "completed"),
                                metadata={
                                    "operation": getattr(
                                        u.kernel, "__name__", type(u.kernel).__name__),
                                    "device": device,
                                    "timing_scope": (
                                        "host_enqueue" if device.startswith("cuda")
                                        else "host_execution"),
                                },
                            )
                            inflight[i].append(window)
                        if exhausted[i] and not staged[i] and inflight[i]:
                            finish_oldest(i)

                    while any(not exhausted[i] or staged[i] or inflight[i]
                              for i in range(len(updates))):
                        for i in range(len(updates)):
                            advance(i)
                        peak = max(peak, sum(len(staged[i]) + len(inflight[i])
                                             for i in range(len(updates))))
                for u, lane, count, planner in zip(updates, lanes, counts, planners, strict=True):
                    if (planner.used or count != len(lane.coordinates)
                            or not all(u.transaction._staged_pages.contains(q) for q in lane.coordinates)):
                        raise RuntimeError("native group staging incomplete")
                for streams in graph_streams:
                    for target in streams:
                        target.synchronize()
                for u in updates:
                    u.authority.finish()
                    u.authority.retire()
            captures = sum(s.captures - b[0]
                           for s, b in zip(arena_slots, graph_before, strict=True))
            replays = sum(s.replays - b[1]
                          for s, b in zip(arena_slots, graph_before, strict=True))
            graph_reason = next(
                (s.fallback_reason for s in arena_slots if s.fallback_reason), None
            )
            return NativeGroupReport(
                tuple(counts), peak, use_dma, tuple(u.authority.receipt for u in updates),
                tuple(sum(w.hits for w in u.authority.windows) for u in updates),
                tuple(sum(w.adoptable for w in u.authority.windows) for u in updates),
                effective_schedule, tuple(estimated_transfer), tuple(actual_transfer),
                scheduler_seconds, ready_window, fallback_reason,
                captures, replays, graph_reason,
            )
        except BaseException:
            for u in updates:
                u.transaction._device_candidate_failed = True
            # Preflight errors occur before the preparation context exists.
            if (group.coordinator._group is group
                    and not group.coordinator.physical.frozen
                    and all(lane.state == "selected" for lane in group._lanes.values())):
                group.abandon()
            raise
