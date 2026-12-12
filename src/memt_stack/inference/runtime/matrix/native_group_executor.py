"""Bounded cross-transaction page execution using existing ProtectedWindow.

Stage only: each transaction retains its independent publication boundary.
One in-flight page per lane; no threads or second resource scheduler.
"""
import os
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
    page_graph_cross_lane_enabled,
    page_graph_transport_enabled,
    page_graph_window_slots,
    page_prefetch_enabled,
    record_page_graph_fallback,
)
from memt_stack.matrix_memory.planning.update.update_runtime import _planning_declaration
from memt_stack.matrix_memory.planning.update.update_scheduler import iter_update_candidates

from .native_execution_slot import (
    NativeExecutionSlot,
    NativeSlotEvent,
    NativeSlotFenceReceipt,
    NativeSlotState,
    record_slot_event,
)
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
    # 供 MemoryRuntime 读取的窗口深度；单 lane 深队列也经此报告。
    depth: int = 1
    # 本组是否真正用一次 replay 提交了多条 lane 的页。
    cross_lane: bool = False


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
    slot_before = {id(slot): (slot.captures, slot.replays) for slot in arena_slots}
    # 批量 replay 落在 Runtime 共享缓存上，逐槽计数器不再覆盖它。
    batch_caches = {}
    for slot in arena_slots:
        cache = getattr(slot, "batch_cache", None)
        if cache is not None:
            batch_caches[id(cache)] = cache
    cache_before = {key: (cache.captures, cache.replays)
                    for key, cache in batch_caches.items()}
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
            # 图批量按需加深窗口，让一层页连续提交而不中途 collect。
            slots = page_graph_window_slots()
            for lane in lanes:
                if lane.graph_pages is not None and slots > lane.authority.pipeline_depth:
                    lane.authority.window_slots = slots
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
                    lane_finished = [False] * len(updates)
                    # Explicit slot records mirror the existing staged/inflight
                    # queues; scheduling order and resource ownership stay unchanged.
                    slot_by_window = {}
                    for lane_id, lane in enumerate(lanes):
                        for slot_id, window in enumerate(lane.authority.windows):
                            slot_by_window[id(window)] = NativeExecutionSlot(
                                slot_id=slot_id, lane_id=lane_id, window_id=id(window),
                            )

                    def slot_for(lane_id, window):
                        slot = slot_by_window[id(window)]
                        if slot.lane_id != lane_id:
                            raise RuntimeError("native slot lane ownership mismatch")
                        return slot

                    def remember_h2d(lane_id, window):
                        slot = slot_for(lane_id, window)
                        try:
                            pending = getattr(window, "_pipe_event", None)
                            if pending is not None:
                                slot.events["h2d"] = NativeSlotEvent(
                                    phase="h2d", event=pending,
                                    stream_id=id(
                                        window._pipe_h2d_stream or lanes[lane_id].stream),
                                )
                            else:
                                transfer = lanes[lane_id].transfer
                                if transfer is not None and window._graph_arena is None:
                                    record_slot_event(slot, "h2d", transfer.h2d)
                        except BaseException as exc:
                            slot.transition(
                                NativeSlotState.UNKNOWN, error=type(exc).__name__,
                            )
                            raise

                    def remember_compute_and_d2h(lane_id, window, stream):
                        slot = slot_for(lane_id, window)
                        if window._graph_arena is not None:
                            compute_done = getattr(window, "_pipe_compute_event", None)
                            d2h_done = getattr(window, "_pipe_done", None)
                            if compute_done is not None:
                                slot.events["compute"] = NativeSlotEvent(
                                    phase="compute", event=compute_done,
                                    stream_id=id(window._pipe_compute_stream or stream),
                                )
                            if d2h_done is not None:
                                slot.events["d2h"] = NativeSlotEvent(
                                    phase="d2h", event=d2h_done,
                                    stream_id=id(window._pipe_d2h_stream or stream),
                                )
                            pending = getattr(window, "_graph_pending", None)
                            if pending is not None and len(pending) > 1:
                                if pending[0] in ("event", "batch"):
                                    slot.events["graph_completion"] = NativeSlotEvent(
                                        phase="graph_completion", event=pending[1],
                                        stream_id=id(stream),
                                    )
                            return
                        record_slot_event(slot, "compute", stream)
                        transfer = lanes[lane_id].transfer
                        d2h_stream = transfer.d2h if transfer is not None else stream
                        record_slot_event(slot, "d2h", d2h_stream)

                    def make_fence_receipt(slot):
                        ordered = tuple(
                            slot.events[name]
                            for name in ("h2d", "compute", "d2h", "graph_completion")
                            if name in slot.events
                        )
                        return NativeSlotFenceReceipt(
                            lane_id=slot.lane_id, slot_id=slot.slot_id,
                            tile_id=slot.tile_id, events=ordered,
                        )
                    # 整层深队列：窗口数 > 2 的图 lane 先把该层所有页预取，
                    # 再用一次多流 graph replay 提交整批，最后统一回收。
                    # 小窗口（≤2）保持原逐对提交语义。
                    deep = [
                        lane.graph_pages is not None and page_graph_batch_enabled()
                        and not page_prefetch_enabled()
                        and len(lane.authority.windows) > 2
                        for lane in lanes
                    ]
                    # 深队列按“半个窗口”批量提交：第一批 replay 与其余窗口
                    # 的下一批预取重叠，避免等整层 8 页都到齐才提交。
                    batch_targets = [
                        max(2, len(lane.authority.windows) // 2) if deep[i] else 2
                        for i, lane in enumerate(lanes)
                    ]
                    # 跨 lane 合批：只在所有 lane 都满足深队列时开启，且只共享
                    # 一次 replay；每个 lane 的篮子/reads/窗口缓冲仍独立。
                    cross_lane = False
                    cross_used = False
                    if page_graph_cross_lane_enabled():
                        if len(lanes) < 2:
                            cross_reason = "single lane"
                        elif any(lane.graph_pages is None for lane in lanes):
                            cross_reason = "graph pages unavailable"
                        elif not all(deep):
                            cross_reason = "lane is not deep"
                        else:
                            cross_reason = None
                            cross_lane = True
                        if cross_reason is not None:
                            record_page_graph_fallback(
                                rt, "page_graph_cross_lane_fallback", cross_reason)

                    def cross_lane_geometry(window):
                        key = window._graph_arena.key
                        return (key.runtime_id, key.device_index, key.rows, key.cols,
                                key.tokens, key.heads, key.head_cols, key.fused)

                    # 只观测的主机阶段计时（默认关闭）：把每页 CPU 开销拆成
                    # 预取（候选规划+冷页读取+入队）、提交与回收三段。
                    profile = ({"prefetch": 0.0, "submit": 0.0, "finish": 0.0}
                               if os.environ.get("MEMT_PAGE_GRAPH_PROFILE") == "1"
                               else None)

                    def finish_oldest(i):
                        u, lane = updates[i], lanes[i]
                        window = inflight[i].pop(0)
                        slot = slot_for(i, window)
                        started = perf_counter() if profile is not None else 0.0
                        receipt = make_fence_receipt(slot)
                        try:
                            receipt.synchronize()
                            window.finish(u.transaction, transfer=lane.transfer)
                            actual_transfer[i] += u.authority.after_tile(window)
                        except BaseException as exc:
                            slot.transition(NativeSlotState.UNKNOWN, error=type(exc).__name__)
                            raise
                        slot.transition(NativeSlotState.COMPUTE_READY)
                        slot.transition(
                            NativeSlotState.FENCED, fence_receipt=receipt,
                        )
                        slot.transition(NativeSlotState.RECLAIMED)
                        if profile is not None:
                            profile["finish"] += perf_counter() - started

                    def finish_all(i):
                        while inflight[i]:
                            finish_oldest(i)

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
                        lane_id = None
                        started = monotonic_ns()
                        host_started = perf_counter() if profile is not None else 0.0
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
                            lane_id = windows[0]._graph_arena.key.lane
                            stream = windows[0].graph_stream or lane.stream
                            import torch

                            with torch.cuda.stream(stream):
                                pendings = windows[0]._graph_arena.submit_batch(
                                    [entry[:5] for entry in entries])
                            for window, pending in zip(windows, pendings, strict=True):
                                window._graph_pending = pending
                                slot = slot_for(i, window)
                                slot.transition(NativeSlotState.INPUT_READY)
                                slot.transition(NativeSlotState.COMPUTE_PENDING, stream=stream)
                                remember_compute_and_d2h(i, window, stream)
                        except BaseException as exc:
                            for window in windows:
                                slot = slot_by_window.get(id(window))
                                if slot is not None and slot.state in (
                                        NativeSlotState.INPUT_PENDING,
                                        NativeSlotState.INPUT_READY,
                                        NativeSlotState.COMPUTE_PENDING):
                                    slot.transition(NativeSlotState.UNKNOWN, error=type(exc).__name__)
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
                                        "lanes": 1,
                                        "lane_set": [lane_id],
                                        "pages": len(entries),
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
                                    "lanes": 1,
                                    "lane_set": [lane_id],
                                    "pages": len(entries),
                                },
                            )
                        if profile is not None:
                            profile["submit"] += perf_counter() - host_started

                    def cross_lane_flush(force=False):
                        """一次 replay 提交多条 lane 已预取的页。

                        触发条件：任一 lane 达到半步目标，或某 lane 已耗尽/
                        无空闲窗口（避免页滞留）。几何不一致时退回逐 lane
                        提交并记录可归因的回退原因。
                        """
                        nonlocal cross_lane, cross_used
                        if not cross_lane:
                            return False
                        items = [(i, window, candidate)
                                 for i in range(len(updates))
                                 for window, candidate in staged[i]]
                        if not items:
                            return False
                        if not force:
                            ready = any(staged[i] and len(staged[i]) >= batch_targets[i]
                                        for i in range(len(updates)))
                            starved = any(
                                staged[i] and (exhausted[i] or free_window(i) is None)
                                for i in range(len(updates))
                            )
                            if not (ready or starved):
                                return False
                        # 规范排序保证同一批页的捕获/回放顺序稳定。
                        items.sort(key=lambda item: (
                            item[0], item[1]._graph_slot_id,
                            -1 if item[1]._graph_index is None else item[1]._graph_index,
                        ))
                        if len({cross_lane_geometry(window)
                                for _, window, _ in items}) != 1:
                            record_page_graph_fallback(
                                rt, "page_graph_cross_lane_fallback",
                                "lane geometry mismatch")
                            # 保守回退：逐 lane 提交，语义与开关关闭时一致。
                            cross_lane = False
                            for i in sorted({item[0] for item in items}):
                                if staged[i]:
                                    pairs = list(staged[i])
                                    staged[i].clear()
                                    batch_activate(i, pairs)
                                    inflight[i].extend(w for w, _ in pairs)
                            return True
                        entries = []
                        for i, window, candidate in items:
                            tile_id = ",".join(str(q) for q in candidate.physical.coordinate)
                            entries.append((
                                window._graph_arena, window._graph_slot_id,
                                window._graph_index, window._graph_host,
                                window._graph_source, window._graph_launch,
                                tile_id, i,
                            ))
                        lane_ids = sorted({entry[0].key.lane for entry in entries})
                        origin = items[0][1].graph_stream or lanes[items[0][0]].stream
                        device = rt.device_pool.device
                        started = monotonic_ns()
                        host_started = perf_counter() if profile is not None else 0.0
                        import torch

                        try:
                            with torch.cuda.stream(origin):
                                pendings = items[0][1]._graph_arena.batch_cache.submit_batch(
                                    [entry[:6] for entry in entries])
                            for (lane_id, window, _), pending in zip(
                                    items, pendings, strict=True):
                                window._graph_pending = pending
                                slot = slot_for(lane_id, window)
                                slot.transition(NativeSlotState.INPUT_READY)
                                slot.transition(NativeSlotState.COMPUTE_PENDING, stream=origin)
                                remember_compute_and_d2h(lane_id, window, origin)
                        except BaseException as exc:
                            for _, window, _ in items:
                                slot = slot_by_window.get(id(window))
                                if slot is not None and slot.state in (
                                        NativeSlotState.INPUT_PENDING,
                                        NativeSlotState.INPUT_READY,
                                        NativeSlotState.COMPUTE_PENDING):
                                    slot.transition(NativeSlotState.UNKNOWN, error=type(exc).__name__)
                            for entry in entries:
                                tx = updates[entry[7]].transaction
                                rt._record_resource_event(
                                    "kernel", object_id=tx.object_id,
                                    logical_version=str(tx.base_manifest.generation),
                                    transaction_id=tx.transaction_id, tile_id=entry[6],
                                    start_ns=started, end_ns=monotonic_ns(),
                                    status="failed", reason=type(exc).__name__,
                                    metadata={
                                        "operation": "batch_page_graph",
                                        "device": device,
                                        "timing_scope": "host_enqueue",
                                        "lanes": len(lane_ids),
                                        "lane_set": lane_ids,
                                        "pages": len(entries),
                                    },
                                )
                            raise
                        for i in range(len(updates)):
                            staged[i].clear()
                        for (i, window, _), pending, entry in zip(
                                items, pendings, entries, strict=True):
                            window._graph_pending = pending
                            tx = updates[i].transaction
                            rt._record_resource_event(
                                "kernel", object_id=tx.object_id,
                                logical_version=str(tx.base_manifest.generation),
                                transaction_id=tx.transaction_id, tile_id=entry[6],
                                start_ns=started, end_ns=monotonic_ns(),
                                status="submitted",
                                metadata={
                                    "operation": "batch_page_graph",
                                    "device": device,
                                    "timing_scope": "host_enqueue",
                                    "lanes": len(lane_ids),
                                    "lane_set": lane_ids,
                                    "pages": len(entries),
                                },
                            )
                            inflight[i].append(window)
                        cross_used = True
                        if profile is not None:
                            profile["submit"] += perf_counter() - host_started
                        return True

                    def advance(i):
                        nonlocal scheduler_seconds
                        u, lane = updates[i], lanes[i]
                        prefetched_now = False
                        if not exhausted[i]:
                            window = free_window(i)
                            if window is None and inflight[i]:
                                # 深队列一次回收整批（共享同一完成事件），
                                # 让下一批 8 页能再次整批提交。
                                if deep[i]:
                                    finish_all(i)
                                else:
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
                                    slot = slot_for(i, window)
                                    slot.transition(
                                        NativeSlotState.PREPARING,
                                        tile_id=",".join(str(q) for q in candidate.physical.coordinate),
                                        input_versions=tuple(
                                            page.page_version_id
                                            for page in candidate.physical.input_pages
                                        ),
                                        stream=lane.stream,
                                    )
                                    u.authority.before_tile(candidate.physical, window)
                                    host_started = (perf_counter() if profile is not None
                                                    else 0.0)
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
                                    slot.transition(NativeSlotState.INPUT_PENDING)
                                    remember_h2d(i, window)
                                    staged[i].append((window, candidate))
                                    counts[i] += 1
                                    prefetched_now = True
                                    if profile is not None:
                                        profile["prefetch"] += perf_counter() - host_started
                        # 批量提交：深队列在达到半步目标时先发一批，剩余窗口
                        # 继续预取下一批；小窗口下两个已预取页合并提交。
                        batchable = bool(staged[i]) and all(
                            window._graph_arena is not None for window, _ in staged[i]
                        ) and all(
                            window._graph_arena is staged[i][0][0]._graph_arena
                            for window, _ in staged[i]
                        )
                        batched = False
                        if (batchable and len(staged[i]) >= 2 and not cross_lane
                                and page_graph_batch_enabled()
                                and not page_prefetch_enabled()
                                and (len(staged[i]) >= batch_targets[i]
                                     or (deep[i]
                                         and (exhausted[i] or free_window(i) is None)))):
                            pairs = list(staged[i])
                            staged[i].clear()
                            batch_activate(i, pairs)
                            inflight[i].extend(window for window, _ in pairs)
                            batched = True
                        # Launch an older prefetched Page only after the newest
                        # input copy is queued; this is the overlap window.
                        # 深队列在能继续预取时不做逐页提交，等整批到齐。
                        if (not batched and staged[i]
                                and ((not deep[i]
                                      and (len(staged[i]) >= 2 or not prefetched_now))
                                     or (deep[i] and not batchable))):
                            window, candidate = staged[i].pop(0)
                            tx = u.transaction
                            runtime = tx.runtime
                            device = runtime.device_pool.device
                            tile_id = ",".join(str(q) for q in candidate.physical.coordinate)
                            started_ns = monotonic_ns()
                            host_started = (perf_counter() if profile is not None
                                            else 0.0)
                            slot = slot_for(i, window)
                            try:
                                window.activate(tx, u.kernel, candidate.transition,
                                                lane.stream, transfer=lane.transfer)
                                slot.transition(NativeSlotState.INPUT_READY)
                                slot.transition(
                                    NativeSlotState.COMPUTE_PENDING,
                                    stream=window.graph_stream or lane.stream,
                                )
                                remember_compute_and_d2h(
                                    i, window, window.graph_stream or lane.stream,
                                )
                            except BaseException as exc:
                                slot.transition(NativeSlotState.UNKNOWN, error=type(exc).__name__)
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
                            if profile is not None:
                                profile["submit"] += perf_counter() - host_started
                            inflight[i].append(window)
                        if exhausted[i] and not staged[i] and inflight[i]:
                            if deep[i]:
                                finish_all(i)
                            else:
                                finish_oldest(i)

                    while any(not exhausted[i] or staged[i] or inflight[i]
                              for i in range(len(updates))):
                        for i in range(len(updates)):
                            advance(i)
                        # 跨 lane 合批：每轮末尾检查一次，把多条 lane 已预取
                        # 的页合并成一次 replay。
                        cross_lane_flush()
                        # Settle each lane as soon as its own slots are fenced.
                        # Peer lanes retain independent grants/readers/resources.
                        for i, (u, lane) in enumerate(zip(updates, lanes, strict=True)):
                            if (not lane_finished[i] and exhausted[i]
                                    and not staged[i] and not inflight[i]):
                                if any(
                                    slot.lane_id == i
                                    and slot.state is not NativeSlotState.RECLAIMED
                                    for slot in slot_by_window.values()
                                ):
                                    raise RuntimeError("native lane has unreclaimed execution slots")
                                u.authority.finish()
                                u.authority.retire()
                                lane_finished[i] = True
                        peak = max(peak, sum(len(staged[i]) + len(inflight[i])
                                             for i in range(len(updates))))
                for u, lane, count, planner in zip(updates, lanes, counts, planners, strict=True):
                    if (planner.used or count != len(lane.coordinates)
                            or not all(u.transaction._staged_pages.contains(q) for q in lane.coordinates)):
                        raise RuntimeError("native group staging incomplete")
                if not all(lane_finished):
                    raise RuntimeError("native group lane did not independently settle")
                if any(slot.state is not NativeSlotState.RECLAIMED
                       for slot in slot_by_window.values()):
                    raise RuntimeError("native group has unreclaimed execution slots")
            captures = sum(slot.captures - slot_before[id(slot)][0]
                           for slot in arena_slots)
            replays = sum(slot.replays - slot_before[id(slot)][1]
                          for slot in arena_slots)
            for key, cache in batch_caches.items():
                captures += cache.captures - cache_before[key][0]
                replays += cache.replays - cache_before[key][1]
            graph_reason = next(
                (s.fallback_reason for s in arena_slots if s.fallback_reason), None
            )
            if graph_reason is None:
                graph_reason = next(
                    (cache.fallback_reason for cache in batch_caches.values()
                     if cache.fallback_reason), None
                )
            report = NativeGroupReport(
                tuple(counts), peak, use_dma, tuple(u.authority.receipt for u in updates),
                tuple(sum(w.hits for w in u.authority.windows) for u in updates),
                tuple(sum(w.adoptable for w in u.authority.windows) for u in updates),
                effective_schedule, tuple(estimated_transfer), tuple(actual_transfer),
                scheduler_seconds, ready_window, fallback_reason,
                captures, replays, graph_reason,
                depth=min(len(lane.authority.windows) for lane in lanes),
                cross_lane=cross_used,
            )
            # 记录调度开销与逻辑/实际搬运，供 U5 成本归因；只观测。
            report_ns = monotonic_ns()
            rt._record_resource_event(
                "metadata",
                start_ns=report_ns,
                end_ns=report_ns,
                status="completed",
                metadata={
                    "phase": "native_group_report",
                    "scheduler_seconds": scheduler_seconds,
                    "estimated_transfer_bytes": list(estimated_transfer),
                    "actual_transfer_bytes": list(actual_transfer),
                    "ready_window": ready_window,
                    "fallback_reason": fallback_reason,
                    # U4/U5 证据：组内 lane 数、页数与驻留命中数，
                    # 供指标与成本报告派生 resident_hit_rate。
                    "lanes": len(updates),
                    "pages": sum(counts),
                    "cross_lane": cross_used,
                    "resident_hits": sum(report.resident_hits),
                    **({"profile_seconds": dict(profile)}
                       if profile is not None else {}),
                },
            )
            return report
        except BaseException:
            for u in updates:
                u.transaction._device_candidate_failed = True
            # Once any lane has started, an executor exception is not proof
            # that the other lanes are device-independent. Quarantine the
            # complete live group; never infer safety from a peer's fence.
            if group.coordinator._group is group:
                live_grants = [
                    lane.grant for lane in group._lanes.values()
                    if lane.grant is not None and lane.state in ("started", "retiring")
                ]
                if live_grants:
                    group.unknown(live_grants[0])
                # Preflight errors occur before authorization. Only abandon
                # after preparation compensation has left no owned extents.
                elif (not group.coordinator.physical.frozen
                      and all(lane.state == "selected" for lane in group._lanes.values())):
                    group.abandon()
            raise
