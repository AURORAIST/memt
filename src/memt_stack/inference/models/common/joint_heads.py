"""Bounded, serial-window VABP over independent samples in one layer.

Each sample projects once. Independent Head tasks retain their original
residual index and private transaction. No cross-layer reorder or parallel
kernel launch. The managed-state pool excludes projection tensors, as in U3;
the caller limits the experimental concurrent projection envelope.
"""
import torch

from memt_stack.inference.models.common.matrix_memory_forward import (
    _prepare_deepseek,
    _prepare_qwen,
    _query_head,
)
from memt_stack.inference.models.common.matrix_memory_head_scan import launch_prepared_head
from memt_stack.matrix_memory.planning.vabp import choose_ready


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
        elif isinstance(block, DeepSeekMemoryBlock):
            prepare = _prepare_deepseek
        else:
            raise ValueError("Unsupported joint Head model family")
        self.read, self.prepare, self.normalize, dtype = prepare(
            adapter, hidden, request.commit, tuple(request.lengths),
        )
        self.ids = tuple(d.matrix_id for d in adapter.contract.matrices)
        if not self.ids:
            raise ValueError("Empty Head contract")
        self.reads = torch.empty((1, len(hidden), len(self.ids), adapter._head_cols),
                                 device=hidden.device, dtype=dtype)
        self.stream = torch.cuda.current_stream(hidden.device)
        self.done = set()
        self.versions = []
        backend = step.pool
        runtime = backend.runtime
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
