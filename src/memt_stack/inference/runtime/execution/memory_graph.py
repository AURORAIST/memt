# 把只读记忆计算纳入解码 CUDA Graph 捕获，在重放前上传本批会话的记忆槽号。

"""Read-only memory CUDA nodes sharing SGLang's decode capture lifecycle.

Only device page-table values change at replay. Session planning, MatrixStep
snapshots and publication remain outside capture. Invalid rows use null pages.
"""

import logging
from collections import Counter
from contextlib import contextmanager
from functools import wraps

import torch

from memt_stack.inference.runtime.execution.graph_ownership import (
    GraphPoolOwners,
    replay_bindings,
)


class MemoryDecodeGraph:
    METADATA_BUFFER_LIMIT = 2

    def __init__(self, hooks):
        self.hooks = hooks
        self.capture_active = False
        self.slots = None
        self.page_tables = {}
        self.residuals = {}
        self.constants = {}
        self.pool_owners = GraphPoolOwners()
        self._replay_stream = None
        self.prepared = set()
        self.injected = set()
        self.capture_buckets = set()
        self.fallbacks = Counter()
        self.replays = 0
        self.uploads = 0
        self._last_slots = None
        self._host_buffers = []
        self._metadata_count = None
        self._metadata_poisoned = False
        self._metadata_next = 0
        self.metadata_backpressure = 0

    def note_fallback(self, reason):
        self.fallbacks[reason] += 1
        if self.fallbacks[reason] == 1:
            logging.getLogger(__name__).info(
                "MemT memory decode graph fallback: %s", reason
            )

    def allocate(self, capacity, device):
        if self.slots is None:
            self.slots = torch.full((capacity,), -1, dtype=torch.int64, device=device)
        elif capacity > self.slots.numel():
            raise RuntimeError("Memory graph buffers cannot grow after capture")

    @contextmanager
    def capture(self, runner):
        if self.capture_active:
            raise RuntimeError("Nested memory capture")
        if runner.captured_req_width != 1:
            raise ValueError("Memory graph supports non-speculative decode only")
        # Immutable query plans and epsilon buffers are cached per stream.
        # Warmup must use the SAME stream as capture, before recording starts.
        with torch.cuda.stream(runner.backend._capture_stream):
            # The runner resolves its complete capture ladder before this hook.
            # Allocate for its maximum, independent of bucket visitation order.
            self.allocate(runner.max_num_token, runner.model_runner.device)
            self.slots.fill_(-1)
            self._last_slots = None
            self.capture_active = True
            try:
                yield
            finally:
                self.capture_active = False

    def read(self, layer, hidden, block):
        rows = len(hidden)
        if self.slots is None or rows > self.slots.numel():
            raise RuntimeError("Memory decode capture exceeds static capacity")
        runtime = self.hooks.model.memt_runtime
        key = (layer, rows)
        owners = block.query_capture_constants((1,) * rows)
        constant_key = (
            layer,
            rows,
            torch.cuda.current_stream(hidden.device),
            tuple(id(value) for value in owners),
        )
        # CUDA nodes contain raw pointers, not Python owners. Retain every
        # captured version, including a recapture after an LRU eviction.
        self.constants[constant_key] = owners
        if key not in self.residuals:
            self.residuals[key] = hidden.new_empty((rows, block.value_dim))
        from memt_stack.inference.models.common.matrix_adapter import (
            NativePageBindings,
            NativeRequest,
        )

        self.pool_owners.retain_backend(runtime.pool)
        if layer not in self.page_tables:
            self.page_tables[layer] = torch.zeros(
                (self.slots.numel(), block.num_heads),
                dtype=torch.int64,
                device=hidden.device,
            )
        adapter = runtime.matrix_adapter(layer, block)
        pages = self.page_tables[layer][:rows]
        value, final = adapter.execute(
            NativePageBindings(pages),
            NativeRequest(hidden, (1,) * rows, False),
        )
        if final is not None:
            raise RuntimeError("Read-only capture produced a state update")
        # Explicitly zero padding, retired, memory-disabled and idle rows.
        self.residuals[key].copy_(torch.where(pages[:, :1] != 0, value, 0))
        self.prepared.add(key)
        self.capture_buckets.add(rows)
        return self.residuals[key]

    def upload(self, runtime):
        if self._metadata_poisoned:
            raise RuntimeError(
                "Memory graph metadata completion is unconfirmed; restart the worker"
            )
        if self.slots is None:
            raise RuntimeError("Memory graph has not been captured")
        stream = torch.cuda.current_stream(self.slots.device)
        if self._replay_stream is not None and self._replay_stream != stream:
            raise RuntimeError(
                "Concurrent replay streams cannot share graph slot metadata"
            )
        self._replay_stream = stream
        self.pool_owners.validate(runtime)
        values = replay_slots(runtime, self.slots.numel())
        if runtime._matrix_step is None:
            raise RuntimeError("Memory graph requires admitted matrix snapshots")
        bindings = runtime._matrix_step.bindings(values)
        pointers = {}
        for layer in self.page_tables:
            keys = runtime._matrix_adapters[layer]._keys
            pointers[layer] = tuple(
                address
                for reader in bindings.readers
                for address in (
                    [0] * len(keys)
                    if reader is None
                    else reader._addresses(keys, write=False)
                )
            )
        signature = (values, tuple(pointers.items()))
        if signature != self._last_slots:
            # A partial failure may already have overwritten static device
            # tables. Even the previous signature must then trigger a full copy.
            self._last_slots = None
            self._upload_metadata(values, pointers)
            self._last_slots = signature
            self.uploads += 1
        self.replays += 1

    def _metadata_buffer(self, count):
        if self._metadata_poisoned:
            raise RuntimeError(
                "Memory graph metadata completion is unconfirmed; restart the worker"
            )
        if self._metadata_count is not None and count != self._metadata_count:
            raise RuntimeError("Memory graph metadata layout changed after capture")
        self._metadata_count = count
        for offset in range(len(self._host_buffers)):
            index = (self._metadata_next + offset) % len(self._host_buffers)
            item = self._host_buffers[index]
            if item[1].query():
                self._metadata_next = (index + 1) % self.METADATA_BUFFER_LIMIT
                return item
        if len(self._host_buffers) < self.METADATA_BUFFER_LIMIT:
            item = (
                torch.empty(count, dtype=torch.int64, pin_memory=True),
                torch.cuda.Event(),
            )
            self._host_buffers.append(item)
            self._metadata_next = len(self._host_buffers) % self.METADATA_BUFFER_LIMIT
            return item
        # This pool cannot grow with queued GPU work. Wait for the oldest
        # source upload before rewriting it; no state or ownership check is skipped.
        item = self._host_buffers[self._metadata_next]
        self.metadata_backpressure += 1
        item[1].synchronize()
        self._metadata_next = (self._metadata_next + 1) % self.METADATA_BUFFER_LIMIT
        return item

    def _upload_metadata(self, values, pointers):
        count = len(values) + sum(len(table) for table in pointers.values())
        host, done = self._metadata_buffer(count)
        metadata = list(values)
        for table in pointers.values():
            metadata.extend(table)
        host.copy_(torch.tensor(metadata, dtype=torch.int64))
        try:
            self.slots.copy_(host[: len(values)], non_blocking=True)
            offset = len(values)
            for layer, table in pointers.items():
                self.page_tables[layer].copy_(
                    host[offset : offset + len(table)].view_as(self.page_tables[layer]),
                    non_blocking=True,
                )
                offset += len(table)
        finally:
            # Even a partial failed upload may still read the pinned source.
            # A stale, previously completed Event must never make it reusable.
            try:
                done.record()
            except BaseException:
                self._metadata_poisoned = True
                raise


def replay_slots(runtime, capacity):
    """Resolve live rows on the host; no device reads or cached session IDs."""
    bindings = replay_bindings(runtime)
    values = [-1] * capacity
    pool_capacity = next(iter(runtime.pool.storage.values())).shape[0]
    for sample in runtime.plan.samples:
        if (
            not sample.decode
            or sample.request.operation != "query"
            or sample.stop != sample.start + 1
        ):
            raise RuntimeError("Non-query entered memory decode replay")
        record = runtime.worker_sessions.requests[sample.request.rid]
        if record.complete:
            raise RuntimeError("Retired request entered memory replay")
        if sample.start < 0 or sample.start >= capacity:
            raise RuntimeError("Live rows exceed memory graph capacity")
        if runtime.worker_sessions.memory_read[sample.request.session]:
            bound = runtime._resolved_states[sample.request.rid]
            state = bindings.get(record.state_handle)
            if (
                state is None
                or bound.handle != state.handle
                or bound.slot_generation != state.physical.generation
                or bound.slot_id != state.physical.slot_id
                or bound.content_version != state.content_version
            ):
                raise RuntimeError("Stale state binding entered graph replay")
            slot = bound.slot_id
            if not 0 <= slot < pool_capacity:
                raise RuntimeError("Invalid live memory slot")
            values[sample.start] = slot
    return tuple(values)


def _graph_segments(runner):
    """Per-bucket segment counts for the capture log, or None if unavailable.

    These are private backend attributes read only to report what was captured.
    A dependency that renames them must not abort a worker over a log line, so
    unlike the ownership checks above this one degrades instead of raising.
    """
    try:
        return [len(graph._segments) for graph in runner.backend._graphs.values()]
    except AttributeError:
        return None


def install_memory_capture():
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    if getattr(DecodeCudaGraphRunner.capture_one_shape, "_memt_memory_capture", False):
        return
    native_capture = DecodeCudaGraphRunner.capture_one_shape
    native_load = DecodeCudaGraphRunner.load_batch

    @wraps(native_capture)
    def capture(self, *args, **kwargs):
        hooks = getattr(self.model_runner.model, "_memory_hooks", None)
        manager = getattr(hooks, "memory_decode_graph", None)
        if manager is None:
            return native_capture(self, *args, **kwargs)
        native_model = getattr(self.model_runner.model, "model", None)
        pinned = getattr(native_model, "_pin_decode_graph_owners", False)
        owners = getattr(native_model, "_decode_graph_tensor_owners", ())
        owners_before = len(owners)
        with manager.capture(self):
            result = native_capture(self, *args, **kwargs)
        retained = len(owners) - owners_before
        # DSV4 exposes ownership through its model instance flag. Qwen does not
        # use this API and retains its graph inputs through native ownership.
        if hasattr(native_model, "_pin_decode_graph_owners") and not pinned:
            raise RuntimeError("Native decode tensor ownership is disabled")
        if pinned and retained < len(native_model.layers):
            raise RuntimeError(
                "Decode capture did not retain every native layer's tensor owners"
            )
        if manager.prepared != manager.injected:
            raise RuntimeError("Memory capture left an unconsumed residual")
        logging.getLogger(__name__).info(
            "MemT memory decode captured: local buckets=%s, graph segments=%s, native tensor owners=%d",
            sorted(manager.capture_buckets),
            _graph_segments(self),
            retained,
        )
        return result

    @wraps(native_load)
    def load(self, batch, *args, **kwargs):
        result = native_load(self, batch, *args, **kwargs)
        hooks = getattr(self.model_runner.model, "_memory_hooks", None)
        manager = getattr(hooks, "memory_decode_graph", None)
        if manager is not None:
            runtime = self.model_runner.model.memt_runtime
            if runtime.plan is None:
                raise RuntimeError("Memory replay requires an active lifecycle")
            manager.upload(runtime)
        return result

    capture._memt_memory_capture = True
    DecodeCudaGraphRunner.capture_one_shape = capture
    DecodeCudaGraphRunner.load_batch = load
