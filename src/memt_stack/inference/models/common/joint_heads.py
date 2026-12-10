"""Bounded, serial-window VABP over independent samples in one layer.

Each sample projects once. Independent Head tasks retain their original
residual index and private transaction. No cross-layer reorder or parallel
kernel launch. The managed-state pool excludes projection tensors, as in U3;
the caller limits the experimental concurrent projection envelope.
"""
from functools import partial

import torch

from memt_stack.inference.models.common.matrix_memory_forward import (
    _prepare_deepseek,
    _prepare_qwen,
    _query_head,
)
from memt_stack.inference.models.common.matrix_memory_head_scan import launch_prepared_head
from memt_stack.inference.runtime.features import enabled
from memt_stack.matrix_memory.planning.batch.page_graph_arena import page_graph_enabled
from memt_stack.matrix_memory.planning.batch.vabp import choose_ready


class PreparedSample:
    def __init__(self, adapter, bindings, request):
        from memt_stack.inference.models.deepseek.layer import DeepSeekMemoryBlock
        from memt_stack.inference.models.qwen.layer import QwenMemoryBlock

        adapter._verify_parameters()
        hidden = request.hidden
        block = adapter.block
        if (adapter._tiled_enabled or not bindings.reference_only
                or len(bindings.readers) != 1 or bindings.readers[0] is None
                or bindings.step.native_dispatch is None
                or hidden.ndim != 2 or hidden.device.type != "cuda"
                or hidden.dtype != torch.bfloat16 or len(hidden) == 0
                or hidden.shape[1] != block.hidden_size
                or tuple(request.lengths) != (len(hidden),)
                or request.projection is not None):
            raise ValueError("Invalid coordinated native Head sample")
        self.bindings = bindings
        self.reader = bindings.readers[0]
        self.writer = bindings.writers[0] if request.commit else None
        step = bindings.step
        step._ensure_active()
        if request.commit:
            if (len(bindings.writers) != 1 or self.writer is not step._writer
                    or self.writer.transaction._completion is None
                    or self.reader.object_id != step._source):
                raise ValueError("Head sample requires its own protected writer")
        elif bindings.writers is not None:
            raise ValueError("Query cannot bind a writer")
        if isinstance(block, QwenMemoryBlock):
            prepare = _prepare_qwen
            family = "qwen"
        elif isinstance(block, DeepSeekMemoryBlock):
            prepare = _prepare_deepseek
            family = "deepseek"
        else:
            raise ValueError("Unsupported joint Head model family")
        self.ids = tuple(d.matrix_id for d in adapter.contract.matrices)
        if not self.ids:
            raise ValueError("Empty Head contract")
        backend = step.pool
        runtime = backend.runtime
        self.heads = tuple(backend._heads[mid] for mid in self.ids)
        self.coordinates = tuple(
            (head.start // (head.rows * head.columns),) for head in self.heads
        )
        # Arena 图化只替换页内核的 CPU 提交，不改变传输或记账。要求几何
        # 均匀、commit 路径和稳定的提交计划缓存；否则保持原 eager 路径。
        first = self.heads[0]
        self.arena = None
        if (request.commit and page_graph_enabled()
                and enabled("COMMIT_PLAN_CACHE")
                and all(head.rows == first.rows and head.columns == first.columns
                        for head in self.heads)):
            self.arena = runtime.page_graph_arena.slot(
                lane=self.reader.object_id, family=family, device=hidden.device,
                rows=first.rows, cols=first.columns, tokens=len(hidden),
                heads=len(self.ids), head_cols=adapter._head_cols,
                fused=enabled("FUSED_WY_U"),
            )
        options = {} if self.arena is None else {"arena": self.arena}
        self.read, self.prepare, self.normalize, dtype = prepare(
            adapter, hidden, request.commit, tuple(request.lengths), **options,
        )
        if self.arena is not None:
            self.reads = self.arena.ensure_reads(
                (1, len(hidden), len(self.ids), adapter._head_cols),
                dtype, hidden.device,
            )
        else:
            self.reads = torch.empty(
                (1, len(hidden), len(self.ids), adapter._head_cols),
                device=hidden.device, dtype=dtype,
            )
        self.stream = torch.cuda.current_stream(hidden.device)
        self.done = set()
        self.versions = []
        handle = backend._slot(self.reader.object_id).handle
        with runtime._metadata_lock:
            for mid in self.ids:
                head = backend._heads[mid]
                coord = (head.start // (head.rows * head.columns),)
                version = handle._resolve_page_version(coord, self.reader.snapshot)
                self.versions.append((version.page_version_id, head.rows * head.columns * 4))

    def cost(self, index):
        runtime = self.bindings.step.pool.runtime
        vid, nbytes = self.versions[index]
        # Resident claims belong to the immutable backing tenant; execution
        # still revalidates the actual snapshot and grant at dispatch.
        replica = runtime.device_residency.get_replica(vid)
        if replica is not None:
            return 0
        return nbytes * (1 if runtime.page_store.cache.contains_valid(vid) else 2)

    def run(self, index):
        return self.run_many((index,))

    def run_many(self, indices):
        indices = tuple(indices)
        if (not indices or len(set(indices)) != len(indices)
                or any(index in self.done for index in indices)):
            raise RuntimeError("Invalid or repeated Head execution")

        def consume(index, state):
            self.reads[:, :, index:index + 1, :].copy_(self.read(index, state))

        if self.writer is None:
            if len(indices) != 1:
                raise ValueError("Query Head is single-slot")
            index = indices[0]
            _query_head(self.reader, self.ids[index], lambda state: consume(index, state), self.stream)
            depth = 1
        else:
            report = self.writer.write_native_heads(
                tuple(self.ids[index] for index in indices),
                lambda i: self.prepare(indices[i]),
                lambda i, state: consume(indices[i], state), stream=self.stream,
                launch_fn=launch_prepared_head,
            )
            depth = report.depth
        self.done.update(indices)
        return depth

    def finish(self):
        if self.done != set(range(len(self.ids))):
            raise RuntimeError("Incomplete joint Head sample")
        return self.normalize(self.reads)


def execute_ready_heads(samples, *, ready_window, metrics, pipeline_depth=1):
    """Round-robin sample tie break, bounded lookahead within each sample.

    Costs are advisory payload bytes across two links, not time or bus bytes.
    Every selected task is removed only after confirmed execution. State
    Coordinator retains authoritative quota and fence checks at dispatch.
    """
    if type(ready_window) is not int or ready_window < 1 or not samples:
        raise ValueError("Invalid Head ready window")
    pending = [list(range(len(item.ids))) for item in samples]
    cursor = 0
    while any(pending):
        order = [(cursor + i) % len(samples) for i in range(len(samples))]
        candidates = [(s, h) for s in order for h in pending[s][:ready_window]]
        rank = {item: i for i, item in enumerate(candidates)}
        chosen, cost = choose_ready(
            candidates, cost=lambda q: samples[q[0]].cost(q[1]),
            tie_break=rank.__getitem__,
        )
        sample, head = chosen
        metrics.increment("memt_u4_head_candidate_observations_total", value=len(candidates))
        metrics.increment("memt_u4_head_estimated_transfer_bytes_total", value=cost)
        if len({s for s, _ in candidates}) > 1:
            metrics.increment("memt_u4_head_joint_choices_total")
        indices = [head]
        if pipeline_depth == 2 and samples[sample].writer is not None:
            rest = [q for q in candidates if q != chosen]
            own = [q for q in rest if q[0] == sample]
            if own:
                second, second_cost = choose_ready(
                    own, cost=lambda q: samples[q[0]].cost(q[1]),
                    tie_break=rank.__getitem__,
                )
                peer_costs = [samples[s].cost(h) for s, h in rest if s != sample]
                if not peer_costs or second_cost <= min(peer_costs):
                    indices.append(second[1])
                    metrics.increment("memt_u4_head_estimated_transfer_bytes_total", value=second_cost)
        if len(indices) == 2:
            depth = samples[sample].run_many(indices)
            if depth == 2:
                metrics.increment("memt_u4_joint_pipeline_groups_total")
        else:
            samples[sample].run(head)
        for index in indices:
            pending[sample].remove(index)
        cursor = (sample + 1) % len(samples)
        metrics.increment("memt_u4_head_executions_total", value=len(indices))


def _group_head_kernel(sample):
    """One page kernel that reads and rewrites a single Head Page."""
    by_coordinate = {
        coordinate: (index, head)
        for index, (coordinate, head) in enumerate(
            zip(sample.coordinates, sample.heads, strict=True)
        )
    }

    def page_launch(index, src, dst):
        head = sample.heads[index]
        shape = (head.rows, head.columns)
        sample.reads[:, :, index:index + 1, :].copy_(sample.read(index, src))
        launch_prepared_head(sample.prepare(index), src, dst.reshape(shape))

    def kernel(inputs, out, workspace, tile, stream, transition):
        if len(inputs.pages) != 1 or workspace is not None:
            raise RuntimeError("Group native Head requires one input Page and no workspace")
        index, head = by_coordinate[tile.coordinate]
        shape = (head.rows, head.columns)
        source = inputs.pages[0].reshape(shape)
        if sample.arena is None:
            sample.reads[:, :, index:index + 1, :].copy_(sample.read(index, source))
            launch_prepared_head(sample.prepare(index), source, out.reshape(shape))
            return

        # Fixed operand baskets make this body a pure function of the page
        # window, so it is captured once per lane/geometry and replayed.
        sample.arena.run_or_capture(
            index, source, out, lambda s, d: page_launch(index, s, d),
        )

    if sample.arena is not None:
        kernel.graph_pages = {
            tuple(coordinate): (index, partial(page_launch, index))
            for coordinate, (index, _) in by_coordinate.items()
        }
    return kernel


def execute_group_heads(samples, *, ready_window, metrics, schedule="vabp"):
    """Stage two independent candidate layers under one selected GrantGroup.

    Returns True only when this layer was fully handled (both lanes, or one
    selected lane plus the peer's ordinary single-Grant execution). Returns
    False before any mutation when the pair is ineligible, so the caller may
    keep the established joint-Head path. Any execution failure propagates
    after the group's own fail-closed cleanup.
    """
    import os

    def _abort(reason):
        if os.environ.get("MEMT_PAGE_GRAPH_DEBUG") == "1":
            print(f"[group_heads] skip: {reason}", flush=True)
        return False

    if len(samples) != 2 or any(item.writer is None for item in samples):
        return _abort(
            f"not two writer samples n={len(samples)} "
            f"writers={sum(item.writer is not None for item in samples)}"
        )
    dispatches = [item.bindings.step.native_dispatch for item in samples]
    if any(dispatch is None for dispatch in dispatches):
        return _abort("missing native dispatch")
    coordinator = dispatches[0].coordinator
    if any(dispatch.coordinator is not coordinator for dispatch in dispatches):
        return _abort("different coordinators")
    runtime = samples[0].bindings.step.pool.runtime
    if runtime.budget.pinned_bytes <= 0:
        return _abort("no pinned budget")
    from memt_stack.inference.runtime.matrix.matrix_memory_native_step import (
        build_native_group_admission,
    )
    from memt_stack.inference.runtime.matrix.native_group_executor import (
        NativeGroupUpdate,
        stage_native_group,
    )

    staged = []
    for sequence, (sample, dispatch) in enumerate(zip(samples, dispatches, strict=True)):
        plan, admission = build_native_group_admission(sample.writer, sample.coordinates)
        summary = admission.preflight()
        if not sample.coordinates or summary.tile_count != len(sample.coordinates):
            return _abort("tile count mismatch")
        operation = dispatch.group_operation(
            sample.writer, plan, sample.coordinates, sequence,
        )
        staged.append((sample, dispatch, admission, operation, summary))
    depth = max(dispatch.pipeline_depth for dispatch in dispatches)
    required = sum(
        depth * (summary.max_input_bytes + summary.max_output_bytes)
        for *_, summary in staged
    )
    if required > runtime.budget.pinned_bytes:
        return _abort(
            f"pinned {required} > {runtime.budget.pinned_bytes} for depth {depth}")
    group = coordinator.choose_group(tuple(item[-2] for item in staged))
    if group is None:
        return _abort("no grant group")
    by_operation = {item[-2]: item for item in staged}
    updates = []
    for operation in group.operations:
        sample, dispatch, admission, _, _ = by_operation[operation]
        step = sample.bindings.step
        updates.append(
            NativeGroupUpdate(
                dispatch.group_authority(operation, group),
                sample.writer.transaction,
                admission,
                _group_head_kernel(sample),
                source_snapshot=step._readers[step._source].snapshot,
                arena=sample.arena,
            )
        )
    report = stage_native_group(
        group, tuple(updates), async_dma=True, schedule=schedule,
        ready_window=ready_window,
    )
    selected = set(group.operations)
    backend = samples[0].bindings.step.pool
    for sample, dispatch, admission, operation, summary in staged:
        if operation in selected:
            sample.writer.written.extend(
                backend.contract.descriptors[mid].region for mid in sample.ids
            )
            sample.done.update(range(len(sample.ids)))
        else:
            sample.run_many(tuple(range(len(sample.ids))))
    if metrics is not None:
        metrics.increment("memt_u4_grant_group_layers_total")
        metrics.increment("memt_u4_grant_group_pages_total", value=sum(report.pages))
        metrics.increment("memt_u4_grant_group_lanes_total", value=len(group.operations))
        if len(group.operations) >= 2:
            metrics.increment("memt_u4_grant_group_dual_layers_total")
        # 每个被选中的租户各记一层，HTTP 探针据此断言组内租户构成，
        # 而不是只看累计 lane 数。
        for tenant in sorted({op.owner.tenant for op in group.operations}):
            metrics.increment(
                "memt_u4_grant_group_tenant_layers_total", tenant=tenant
            )
        if report.async_dma:
            metrics.increment("memt_u4_grant_group_async_dma_layers_total")
        if report.graph_captures:
            metrics.increment("memt_u4_page_graph_captures_total", value=report.graph_captures)
        if report.graph_replays:
            metrics.increment("memt_u4_page_graph_replays_total", value=report.graph_replays)
        if report.graph_fallback_reason:
            metrics.increment("memt_u4_page_graph_fallbacks_total")
    return True
