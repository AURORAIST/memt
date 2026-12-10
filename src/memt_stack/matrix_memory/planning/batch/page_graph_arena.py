"""Per-lane CUDA Graph arena for the native page-update kernel.

The eager page path pays a large, per-page CPU submit cost: building
``PreparedHead`` operands, validating every pointer and launching the two
Triton kernels (read accumulation + state scan).  A page kernel is a pure
function of fixed-address operands (projection baskets, chunk plan) and a
fixed-geometry source/output window, so the whole body can be captured once
and replayed for every following page of the same lane.

This module owns only the persistent arena: fixed operand baskets, the read
accumulator and the captured graphs.  H2D/D2H transport stays on the caller's
staging streams so page copies still overlap; graphs replace CPU submit only.

Design constraints:

* Every buffer address used by a captured graph is owned by this arena or by
  the caller's long-lived page window, so a replay never observes a stale
  address for a matching key.
* Keys are structural ``(lane, family, geometry, head, window addresses)``.
  A pointer change (for example a freshly allocated window) simply produces a
  new key; the arena never replays a graph against a different layout.
* The arena is bounded.  Once the graph budget is exhausted the caller falls
  back to the existing eager launch, and the fallback is reported, never
  raised.
"""

import os
from collections import OrderedDict
from dataclasses import dataclass


def page_graph_enabled(*, environment=None):
    """Opt-in switch for per-page kernel graph capture (default: off)."""
    environment = os.environ if environment is None else environment
    return environment.get("MEMT_PAGE_GRAPH", "0") == "1"


def page_graph_transport_enabled(*, environment=None):
    """Opt-in switch for capturing H2D/D2H in the page graph (default: off).

    Transport capture replaces the window staging path, so it also needs
    ``MEMT_PAGE_GRAPH=1``. It is separate because it currently forces a
    per-page D2H completion before the page can be published.
    """
    environment = os.environ if environment is None else environment
    return environment.get("MEMT_PAGE_GRAPH_TRANSPORT", "0") == "1"


def page_graph_nonjoint_enabled(*, environment=None):
    """Opt-in switch for the non-joint, single-sample forward arena.

    The joint Head path captures the same page kernel behind an explicit
    two-lane group. The ordinary HTTP forward is a single transaction, so it
    needs a separate opt-in: a captured graph replays the scan without calling
    the launcher again, which is incompatible with per-launch fault probes.
    Default off.
    """
    environment = os.environ if environment is None else environment
    return (environment.get("MEMT_PAGE_GRAPH_NONJOINT", "0") == "1"
            and page_graph_enabled(environment=environment))


def record_page_graph_fallback(runtime, phase, reason):
    """Best-effort observability for a skipped arena/deep-queue decision."""
    from time import monotonic_ns

    now = monotonic_ns()
    runtime._record_resource_event(
        "metadata", start_ns=now, end_ns=now, status="fallback",
        metadata={"phase": phase, "reason": reason},
    )


def page_graph_batch_enabled(*, environment=None):
    """Opt-in switch for submitting several Head pages in one graph replay.

    A batch replays the pages of one lane (two windows) with a single
    ``cudaGraphLaunch`` and a single completion event, amortizing per-page
    launch and host round-trip cost. Requires transport capture.
    """
    environment = os.environ if environment is None else environment
    return environment.get("MEMT_PAGE_GRAPH_BATCH", "0") == "1"


def page_graph_cross_lane_enabled(*, environment=None):
    """Opt-in switch for replaying several lanes' pages in one graph (default: off).

    A lane owns its projection baskets and read accumulator, so lanes are
    never merged into one slot. They only share the replay: one graph launch
    covers every lane's already-prefetched page. Requires transport capture and
    the single-lane deep batch, because those keep the window buffers and the
    completion event semantics unchanged.
    """
    environment = os.environ if environment is None else environment
    return (environment.get("MEMT_PAGE_GRAPH_CROSS_LANE", "0") == "1"
            and page_graph_batch_enabled(environment=environment)
            and page_graph_transport_enabled(environment=environment))


def page_graph_window_slots(*, environment=None):
    """Opt-in absolute number of window slots per graph lane.

    A layer's pages can then be submitted back to back before any collection,
    which is what lets a later page's H2D run while an earlier kernel still
    executes. ``0`` keeps the scheduling depth unchanged.
    """
    environment = os.environ if environment is None else environment
    try:
        return max(0, int(environment.get("MEMT_PAGE_GRAPH_WINDOWS", "0")))
    except ValueError:
        return 0


def page_prefetch_enabled(*, environment=None):
    """Opt-in explicit H2D -> kernel -> D2H pipeline on dedicated streams.

    Uses the arena's per-slot buffers instead of a captured graph so the copy
    stream can run ahead of the compute stream.
    """
    environment = os.environ if environment is None else environment
    return (environment.get("MEMT_PAGE_PREFETCH", "0") == "1"
            and page_graph_transport_enabled(environment=environment))


@dataclass(frozen=True)
class PageGraphKey:
    runtime_id: str
    lane: str
    family: str
    device_index: int
    rows: int
    cols: int
    tokens: int
    heads: int
    head_cols: int
    fused: bool


class PageGraphBatchCache:
    """One multi-lane batch graph cache shared by a Runtime's page slots.

    Each lane keeps its own ``PageGraphSlot`` (baskets, read accumulator and
    window buffers); this cache only owns the replay. A batch entry carries the
    slot it belongs to, so a single captured graph can cover pages of several
    lanes without any buffer aliasing. Keys are structural and include the
    owning slot, window slot and Head index, so a geometry or layout change
    simply captures a new graph. Failures never raise: every page falls back
    to its slot's eager launch.
    """

    def __init__(self, *, max_graphs=512, max_pages=8):
        self.max_graphs = max_graphs
        self.max_pages = max_pages
        self.graphs = OrderedDict()
        self._batch_streams = {}
        self.captures = 0
        self.replays = 0
        self.fallbacks = 0
        self.fallback_reason = None
        self.disabled = False

    def _batch_stream(self, slot, slot_id, device):
        import torch

        key = (slot.key, int(slot_id))
        stream = self._batch_streams.get(key)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._batch_streams[key] = stream
        elif stream.device != torch.device(device):
            raise RuntimeError("page graph batch stream device changed")
        return stream

    @staticmethod
    def _page_ops(state, launch, device_source):
        """One page's H2D (cold only) + kernel + D2H inside a capture."""
        if device_source is None:
            state["src"].copy_(state["host_in"], non_blocking=True)
        launch(state["src"], state["dst"])
        state["host_out"].copy_(state["dst"], non_blocking=True)

    def submit_batch(self, entries):
        """Submit pages of one or more lanes with a single graph replay.

        ``entries`` items are ``(slot, slot_id, index, host_input,
        device_source, launch)``. Returns one pending handle per entry, in the
        same order, suitable for ``PageGraphSlot.collect``. Any capture or
        replay failure degrades to per-page eager execution.
        """
        if self.disabled or not entries:
            self.fallbacks += len(entries)
            return [("ready", self._run_eager(slot, host, source, launch))
                    for slot, _, _, host, source, launch in entries]
        try:
            pendings = []
            for start in range(0, len(entries), self.max_pages):
                pendings.extend(self._submit_chunk(entries[start:start + self.max_pages]))
            return pendings
        except BaseException as exc:  # capture/replay must fall back, not raise
            self.disabled = True
            self.fallback_reason = f"{type(exc).__name__}: {exc}"[:200]
            self.fallbacks += len(entries)
            return [("ready", self._run_eager(slot, host, source, launch))
                    for slot, _, _, host, source, launch in entries]

    def _submit_chunk(self, entries):
        import numpy as np
        import torch

        if self.disabled:
            self.fallbacks += len(entries)
            return [("ready", self._run_eager(slot, host, source, launch))
                    for slot, _, _, host, source, launch in entries]
        states, keys, device = [], [], None
        for slot, slot_id, index, _, source, _ in entries:
            shape = (slot.key.rows, slot.key.cols)
            dev = (source.device if source is not None
                   else torch.device("cuda", slot.key.device_index))
            if device is not None and dev != device:
                raise RuntimeError("page graph batch device changed")
            device = dev
            states.append(slot._slot_buffers(slot_id, shape, torch.float32, dev))
            keys.append((slot.key, int(slot_id), int(index),
                         "kernel" if source is not None else "host"))
        graph = self.graphs.get(tuple(keys))
        if graph is None and len(self.graphs) >= self.max_graphs:
            self.fallback_reason = "graph budget exhausted"
            self.fallbacks += len(entries)
            return [("ready", self._run_eager(slot, host, source, launch))
                    for slot, _, _, host, source, launch in entries]
        if graph is None:
            ordered = list(zip(states, entries, strict=True))
            graph = self._capture_batch(ordered)
            self.graphs[tuple(keys)] = graph
            self.captures += 1
        for state, (slot, _, _, host, source, _) in zip(states, entries, strict=True):
            shape = (slot.key.rows, slot.key.cols)
            if source is not None:
                state["src"].copy_(source.reshape(shape))
            else:
                np.copyto(
                    state["host_in"].numpy(),
                    np.ascontiguousarray(host, dtype=np.float32).reshape(shape),
                )
        self.replays += len(entries)
        graph.replay()
        event = torch.cuda.Event()
        event.record()
        return [("batch", event, state["host_out"]) for state in states]

    def _capture_batch(self, ordered):
        """Capture several (possibly cross-lane) pages on per-slot streams.

        Each page runs on the stream owned by its ``(slot, window)``, forked
        from the first page's stream and joined before capture ends. Replays
        therefore land on distinct capture streams and can overlap instead of
        serializing behind one shared stream.
        """
        import torch

        device = ordered[0][0]["src"].device
        current = torch.cuda.current_stream(device)
        streams = [self._batch_stream(slot, slot_id, device)
                   for _, (slot, slot_id, _, _, _, _) in ordered]
        # 预热覆盖每条流，捕获时分配器与内核均已就绪。
        for stream, (state, entry) in zip(streams, ordered, strict=True):
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self._page_ops(state, entry[5], entry[4])
            current.wait_stream(stream)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=streams[0]):
            if len(streams) > 1:
                fork = torch.cuda.Event()
                fork.record(streams[0])
                for stream in streams[1:]:
                    stream.wait_event(fork)
            for stream, (state, entry) in zip(streams, ordered, strict=True):
                with torch.cuda.stream(stream):
                    self._page_ops(state, entry[5], entry[4])
            for stream in streams[1:]:
                streams[0].wait_stream(stream)
        return graph

    @staticmethod
    def _run_eager(slot, host_input, device_source, launch):
        return slot._run_page_eager(host_input, device_source, launch)


class PageGraphSlot:
    """Fixed buffers and captured graphs for one lane and page geometry."""

    def __init__(self, key, *, max_graphs=512, batch_cache=None):
        self.key = key
        self.max_graphs = max_graphs
        self.baskets = {}
        self.reads = None
        self.src = None
        self.dst = None
        self.host_in = None
        self.host_out = None
        # 双缓冲：每个窗口槽（0/1）独立持有页缓冲与 pinned 输出。
        self.slot_buffers = {}
        self.graphs = OrderedDict()
        self._capture_stream = None
        self._pipe_streams = {}
        # 批量 replay 由共享缓存持有；直接构造的槽保留私有缓存以兼容基准脚本。
        self.batch_cache = (batch_cache if batch_cache is not None
                            else PageGraphBatchCache(max_graphs=max_graphs))
        self.captures = 0
        self.replays = 0
        self.fallbacks = 0
        self.fallback_reason = None
        self.disabled = False

    # -- persistent operands ------------------------------------------------
    def put(self, role, tensor):
        """Copy one projection operand into its fixed arena buffer."""
        import torch

        buffer = self.baskets.get(role)
        if buffer is None:
            buffer = torch.empty_like(tensor, memory_format=torch.contiguous_format)
            self.baskets[role] = buffer
        elif (tuple(buffer.shape) != tuple(tensor.shape)
              or buffer.dtype != tensor.dtype or buffer.device != tensor.device):
            raise RuntimeError("page graph operand geometry changed")
        buffer.copy_(tensor)
        return buffer

    def ensure_reads(self, shape, dtype, device):
        """Return the lane's fixed read accumulator."""
        import torch

        if self.reads is None:
            self.reads = torch.empty(shape, device=device, dtype=dtype)
        elif (tuple(self.reads.shape) != tuple(shape) or self.reads.dtype != dtype
              or self.reads.device != torch.device(device)):
            raise RuntimeError("page graph read accumulator geometry changed")
        return self.reads

    def _ensure_page_buffers(self, shape, dtype, device):
        """Own stable page source/output buffers for graph capture."""
        import torch

        device = torch.device(device)
        if self.src is None:
            self.src = torch.empty(tuple(shape), dtype=dtype, device=device)
            self.dst = torch.empty(tuple(shape), dtype=dtype, device=device)
        elif (tuple(self.src.shape) != tuple(shape)
              or self.src.dtype != dtype or self.src.device != device):
            raise RuntimeError("page graph page geometry changed")
        return self.src, self.dst

    def _ensure_host_buffers(self, shape, dtype, device):
        """Own stable pinned host staging for captured H2D/D2H."""
        import torch

        if self.host_in is None:
            self.host_in = torch.empty(tuple(shape), dtype=dtype, pin_memory=True)
            self.host_out = torch.empty(tuple(shape), dtype=dtype, pin_memory=True)
        elif (tuple(self.host_in.shape) != tuple(shape)
              or self.host_in.dtype != dtype):
            raise RuntimeError("page graph host staging geometry changed")
        return self.host_in, self.host_out

    def _slot_buffers(self, slot_id, shape, dtype, device):
        """Per-window ping-pong buffers so pages overlap without clobbering."""
        import torch

        state = self.slot_buffers.get(int(slot_id))
        if state is None:
            state = {
                "src": torch.empty(tuple(shape), dtype=dtype, device=device),
                "dst": torch.empty(tuple(shape), dtype=dtype, device=device),
                "host_in": torch.empty(tuple(shape), dtype=dtype, pin_memory=True),
                "host_out": torch.empty(tuple(shape), dtype=dtype, pin_memory=True),
            }
            self.slot_buffers[int(slot_id)] = state
        elif (tuple(state["src"].shape) != tuple(shape)
              or state["src"].dtype != dtype or state["src"].device != torch.device(device)):
            raise RuntimeError("page graph window buffer geometry changed")
        return state

    # -- explicit copy/compute pipeline -------------------------------------
    def _pipe_stream(self, kind, slot_id, device):
        import torch

        key = (kind, int(slot_id))
        stream = self._pipe_streams.get(key)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._pipe_streams[key] = stream
        elif stream.device != torch.device(device):
            raise RuntimeError("page pipeline stream device changed")
        return stream

    def prefetch_page(self, slot_id, host_input, device_source, device):
        """Issue this slot's H2D on its copy stream, ahead of the kernel."""
        import numpy as np
        import torch

        shape = (self.key.rows, self.key.cols)
        state = self._slot_buffers(slot_id, shape, torch.float32, device)
        if device_source is not None:
            return device_source.reshape(shape), None
        np.copyto(
            state["host_in"].numpy(),
            np.ascontiguousarray(host_input, dtype=np.float32).reshape(shape),
        )
        stream = self._pipe_stream("h2d", slot_id, device)
        with torch.cuda.stream(stream):
            state["src"].copy_(state["host_in"], non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        return state["src"], event

    def enqueue_page(self, slot_id, launch, source, in_event, compute_stream, device):
        """Kernel on the compute stream, then D2H on the slot's copy stream."""
        import torch

        shape = (self.key.rows, self.key.cols)
        state = self._slot_buffers(slot_id, shape, torch.float32, device)
        with torch.cuda.stream(compute_stream):
            if in_event is not None:
                compute_stream.wait_event(in_event)
            launch(source, state["dst"])
            kernel_done = torch.cuda.Event()
            kernel_done.record(compute_stream)
            state["compute_done"] = kernel_done
            state["compute_stream"] = compute_stream
        d2h = self._pipe_stream("d2h", slot_id, device)
        state["d2h_stream"] = d2h
        with torch.cuda.stream(d2h):
            d2h.wait_event(kernel_done)
            state["host_out"].copy_(state["dst"], non_blocking=True)
            done = torch.cuda.Event()
            done.record(d2h)
        return state["host_out"], done

    # -- split replay / collect (double buffered) ---------------------------
    def submit(self, slot_id, index, host_input, device_source, launch):
        """Enqueue one page graph replay and return a collect handle.

        The replay (H2D + kernel + D2H, or kernel + D2H for a resident page) is
        issued on the current stream and an event is recorded right after it.
        ``collect`` waits only for this page, so the next page can be submitted
        before the caller reads this one back.
        """
        import numpy as np
        import torch

        if self.disabled:
            self.fallbacks += 1
            return ("ready", self._run_page_eager(host_input, device_source, launch))
        try:
            shape = (self.key.rows, self.key.cols)
            dtype = torch.float32
            device = (device_source.device if device_source is not None
                      else torch.device("cuda", self.key.device_index))
            state = self._slot_buffers(slot_id, shape, dtype, device)
            src, dst, host_in, host_out = (
                state["src"], state["dst"], state["host_in"], state["host_out"])
            key = (("kernel" if device_source is not None else "host"),
                   int(slot_id), int(index))
            graph = self.graphs.get(key)
            if graph is None and len(self.graphs) >= self.max_graphs:
                self.fallback_reason = "graph budget exhausted"
                self.fallbacks += 1
                return ("ready", self._run_page_eager(host_input, device_source, launch))
            if graph is None:
                warmup = (
                    (lambda s, d: self._kernel_d2h(launch, s, d, host_out))
                    if device_source is not None
                    else (lambda s, d: self._host_kernel_d2h(launch, s, d, host_in, host_out))
                )
                graph = self._capture(warmup, src, dst)
                self.graphs[key] = graph
                self.captures += 1
            if device_source is not None:
                src.copy_(device_source.reshape(shape))
            else:
                np.copyto(
                    host_in.numpy(),
                    np.ascontiguousarray(host_input, dtype=np.float32).reshape(shape),
                )
            self.replays += 1
            graph.replay()
            event = torch.cuda.Event()
            event.record()
            return ("event", event, host_out)
        except BaseException as exc:  # capture/replay must fall back, not raise
            self.disabled = True
            self.fallback_reason = f"{type(exc).__name__}: {exc}"[:200]
            self.fallbacks += 1
            return ("ready", self._run_page_eager(host_input, device_source, launch))

    def submit_batch(self, pages):
        """Submit several Head pages with one graph replay.

        ``pages`` items stay ``(slot_id, index, host_input, device_source,
        launch)`` for a single-lane caller. The replay itself is delegated to
        the shared batch cache, which also accepts cross-lane entries, so a
        lane never shares its baskets or window buffers with another lane.
        """
        if self.disabled:
            self.fallbacks += len(pages)
            return [("ready", self._run_page_eager(host, source, launch))
                    for _, _, host, source, launch in pages]
        return self.batch_cache.submit_batch(
            [(self, slot_id, index, host, source, launch)
             for slot_id, index, host, source, launch in pages]
        )

    @staticmethod
    def collect(pending):
        if pending[0] == "ready":
            return pending[1]
        pending[1].synchronize()
        return pending[2].numpy()

    # -- execution ----------------------------------------------------------
    def run_or_capture(self, index, source, output, launch):
        """Replay a captured page kernel, capturing it on first use.

        ``launch(source, output)`` must enqueue the complete page kernel body
        on the current stream.  It is only allowed to read ``source`` and to
        write ``output`` (plus the arena's own fixed buffers).

        The graph is captured against arena-owned source/output buffers, so
        the key is only the head index and stays valid across layers even
        though the caller's page window is reallocated every time.
        """
        if self.disabled:
            self.fallbacks += 1
            launch(source, output)
            return
        if source.device.type != "cuda":
            self.fallbacks += 1
            launch(source, output)
            return
        key = int(index)
        graph = self.graphs.get(key)
        if graph is None and len(self.graphs) >= self.max_graphs:
            self.fallback_reason = "graph budget exhausted"
            self.fallbacks += 1
            launch(source, output)
            return
        src, dst = self._ensure_page_buffers(source.shape, source.dtype, source.device)
        if graph is None:
            try:
                src.zero_()
                graph = self._capture(launch, src, dst)
            except BaseException as exc:  # capture must never break linking
                self.disabled = True
                self.fallback_reason = f"{type(exc).__name__}: {exc}"[:200]
                self.fallbacks += 1
                launch(source, output)
                return
            self.graphs[key] = graph
            self.captures += 1
        src.copy_(source)
        self.replays += 1
        graph.replay()
        output.reshape(dst.shape).copy_(dst)

    # -- full page transport ------------------------------------------------
    def run_page(self, index, host_input, device_source, launch):
        """Capture H2D + kernel + D2H, or kernel + D2H for a resident input.

        Returns the output as a pinned host numpy view once the replay's D2H
        has completed. ``host_input`` is required when ``device_source`` is
        None; otherwise the resident Page view is copied on device first.
        """
        import numpy as np
        import torch

        if self.disabled:
            self.fallbacks += 1
            return self._run_page_eager(host_input, device_source, launch)
        try:
            shape = (self.key.rows, self.key.cols)
            dtype = torch.float32
            if device_source is not None:
                device = device_source.device
            else:
                device = torch.device("cuda", self.key.device_index)
            src, dst = self._ensure_page_buffers(shape, dtype, device)
            host_in, host_out = self._ensure_host_buffers(shape, dtype, device)
            key = ("kernel", int(index)) if device_source is not None else ("host", int(index))
            graph = self.graphs.get(key)
            if graph is None and len(self.graphs) >= self.max_graphs:
                self.fallback_reason = "graph budget exhausted"
                self.fallbacks += 1
                return self._run_page_eager(host_input, device_source, launch)
            if graph is None:
                warmup = (
                    (lambda s, d: self._kernel_d2h(launch, s, d, host_out))
                    if device_source is not None
                    else (lambda s, d: self._host_kernel_d2h(launch, s, d, host_in, host_out))
                )
                graph = self._capture(warmup, src, dst)
                self.graphs[key] = graph
                self.captures += 1
            if device_source is not None:
                src.copy_(device_source.reshape(shape))
            else:
                np.copyto(
                    host_in.numpy(),
                    np.ascontiguousarray(host_input, dtype=np.float32).reshape(shape),
                )
            self.replays += 1
            graph.replay()
            torch.cuda.current_stream(device).synchronize()
            return host_out.numpy()
        except BaseException as exc:  # capture/replay must fall back, not raise
            self.disabled = True
            self.fallback_reason = f"{type(exc).__name__}: {exc}"[:200]
            self.fallbacks += 1
            return self._run_page_eager(host_input, device_source, launch)

    @staticmethod
    def _kernel_d2h(launch, source, output, host_out):
        launch(source, output)
        host_out.copy_(output, non_blocking=True)

    @staticmethod
    def _host_kernel_d2h(launch, source, output, host_in, host_out):
        source.copy_(host_in, non_blocking=True)
        launch(source, output)
        host_out.copy_(output, non_blocking=True)

    def _run_page_eager(self, host_input, device_source, launch):
        import numpy as np
        import torch

        if device_source is None:
            device = torch.device("cuda", self.key.device_index)
            source = torch.from_numpy(
                np.ascontiguousarray(host_input, dtype=np.float32).reshape(
                    self.key.rows, self.key.cols)
            ).to(device)
        else:
            source = device_source.reshape(self.key.rows, self.key.cols)
        output = torch.empty_like(source)
        launch(source, output)
        torch.cuda.current_stream(source.device).synchronize()
        return output.cpu().numpy()

    def _capture(self, launch, source, output):
        import torch

        device = source.device
        current = torch.cuda.current_stream(device)
        # 每个槽复用一条捕获侧流，避免每次 capture 新建流与重复同步。
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=device)
        side = self._capture_stream
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(2):
                launch(source, output)
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            launch(source, output)
        return graph

    def stats(self):
        return {
            "captures": self.captures,
            "replays": self.replays,
            "fallbacks": self.fallbacks,
            "graphs": len(self.graphs),
            "fallback_reason": self.fallback_reason,
        }


class PageGraphArena:
    """Bounded set of per-lane slots attached to one Runtime."""

    def __init__(self, runtime, *, max_slots=16):
        self.runtime = runtime
        self.max_slots = max_slots
        self._slots = OrderedDict()
        # 跨 lane 合批只共享 replay：每个 lane 仍持有独立槽与窗口缓冲。
        self.batch_cache = PageGraphBatchCache()

    def slot(self, *, lane, family, device, rows, cols, tokens, heads, head_cols,
             fused):
        import torch

        device = torch.device(device)
        key = PageGraphKey(
            runtime_id=self.runtime.runtime_id,
            lane=str(lane),
            family=str(family),
            device_index=device.index or 0,
            rows=int(rows),
            cols=int(cols),
            tokens=int(tokens),
            heads=int(heads),
            head_cols=int(head_cols),
            fused=bool(fused),
        )
        slot = self._slots.get(key)
        if slot is None:
            if os.environ.get("MEMT_PAGE_GRAPH_DEBUG") == "1":
                print(
                    f"[page_graph] slot lane={key.lane} family={key.family} "
                    f"rows={key.rows} cols={key.cols} tokens={key.tokens} "
                    f"heads={key.heads}",
                    flush=True,
                )
            slot = PageGraphSlot(key, batch_cache=self.batch_cache)
            self._slots[key] = slot
            while len(self._slots) > self.max_slots:
                self._slots.popitem(last=False)
        else:
            self._slots.move_to_end(key)
        return slot

    def stats(self):
        return {
            "slots": len(self._slots),
            "captures": (sum(slot.captures for slot in self._slots.values())
                         + self.batch_cache.captures),
            "replays": (sum(slot.replays for slot in self._slots.values())
                        + self.batch_cache.replays),
            "fallbacks": (sum(slot.fallbacks for slot in self._slots.values())
                          + self.batch_cache.fallbacks),
            "batch_graphs": len(self.batch_cache.graphs),
        }
