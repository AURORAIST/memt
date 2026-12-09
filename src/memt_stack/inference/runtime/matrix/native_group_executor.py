"""Bounded cross-transaction page execution using existing ProtectedWindow.

Stage only: each transaction retains its independent publication boundary.
One in-flight page per lane; no threads or second resource scheduler.
"""
from contextlib import ExitStack, closing
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from memt_stack.matrix_memory._internal import host_window
from memt_stack.matrix_memory.errors import ResourceBudgetExceeded
from memt_stack.matrix_memory.planning.completion import _ProtectedExecution, _ProtectedPlanning
from memt_stack.matrix_memory.planning.update_runtime import _planning_declaration
from memt_stack.matrix_memory.planning.update_scheduler import iter_update_candidates

from .native_group import NativeGroupLane, prepare_native_group


@dataclass(frozen=True)
class NativeGroupUpdate:
    authority: object
    transaction: object
    admission: object
    kernel: object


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
                transfer = _ProtectedExecution(rt) if use_dma else None
                lanes.append(NativeGroupLane(u.authority, tx, tx.base_snapshot, coords,
                                            summary.minimum_pool_bytes, alignment, transfer,
                                            (max_input, max_inputs, summary.max_output_bytes), stream))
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
            with prepare_native_group(group, lanes):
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
                    active = set(range(len(updates)))
                    while active:
                        pending = []
                        for i in sorted(active):
                            started = perf_counter()
                            candidate = next(cursors[i], None)
                            scheduler_seconds += perf_counter() - started
                            if candidate is None:
                                active.remove(i)
                                continue
                            u, lane = updates[i], lanes[i]
                            seen_versions = set()
                            for page in candidate.physical.input_pages:
                                if page.page_version_id not in authorized_versions[i] and page.page_version_id not in seen_versions:
                                    estimated_transfer[i] += page.byte_length
                                    seen_versions.add(page.page_version_id)
                            window = u.authority.windows[0]
                            u.authority.before_tile(candidate.physical, window)
                            window.launch(u.transaction, candidate.plan, candidate.physical,
                                          u.kernel, candidate.transition, lane.stream,
                                          transfer=lane.transfer)
                            pending.append(i)
                            counts[i] += 1
                        peak = max(peak, len(pending))
                        for i in pending:
                            u, lane = updates[i], lanes[i]
                            window = u.authority.windows[0]
                            window.finish(u.transaction, transfer=lane.transfer)
                            actual_transfer[i] += u.authority.after_tile(window)
                for u, lane, count, planner in zip(updates, lanes, counts, planners, strict=True):
                    if (planner.used or count != len(lane.coordinates)
                            or not all(u.transaction._staged_pages.contains(q) for q in lane.coordinates)):
                        raise RuntimeError("native group staging incomplete")
                for u in updates:
                    u.authority.finish()
                    u.authority.retire()
            return NativeGroupReport(
                tuple(counts), peak, use_dma, tuple(u.authority.receipt for u in updates),
                tuple(sum(w.hits for w in u.authority.windows) for u in updates),
                tuple(sum(w.adoptable for w in u.authority.windows) for u in updates),
                effective_schedule, tuple(estimated_transfer), tuple(actual_transfer),
                scheduler_seconds, ready_window, fallback_reason,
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
