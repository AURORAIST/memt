"""Opt-in D0 fixed-geometry completion reservations and a cold single-slot path.

Payload limits are managed bytes, not filesystem preallocation. Metadata limits
count registered identities and declared staging entries, not Python heap bytes.
The window is one actual allocation from the existing DevicePool.
"""
from contextlib import ExitStack, closing, nullcontext
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from ..._internal import host_window
from ...device.pinned_staging import PinnedHostStagingPool
from ...errors import DeviceOutOfMemory, ResourceBudgetExceeded
from ...execution.page_output_executor import TileInputs
from ...execution.page_output_plan import PagePlanSummary


class CompletionReservation:
    def __init__(self, tx, coordinates, *, tile_entries=0):
        runtime = tx.runtime
        if runtime.budget is None or runtime._durability is not None:
            raise ValueError("completion reservations require a managed D0 Runtime")
        if tx.object_id in runtime._unpublished_roots or tx.descriptor != tx.base_descriptor:
            raise ValueError("completion reservations require a published fixed geometry")
        if tx._staged_pages.keys() or tx._completion is not None:
            raise ValueError("completion reservation requires a pristine transaction")
        if type(tile_entries) is not int or tile_entries < 0:
            raise ValueError("invalid reserved Tile metadata count")
        coords = set()
        payload_bytes = 0
        n = tx.descriptor.page_count
        # Bounded by both geometry and the configured entry budget.
        for coordinate in coordinates:
            q = tuple(coordinate)
            region = tx.descriptor.page_valid_region(q)
            if q in coords:
                raise ValueError("duplicate reserved coordinate")
            if len(coords) >= min(n, runtime.budget.cached_metadata_entries):
                raise ResourceBudgetExceeded("completion declaration exceeds entry budget")
            coords.add(q)
            payload_bytes += region.size * tx.descriptor.itemsize
        if not coords:
            raise ValueError("completion write set must not be empty")
        if len(tx.base_segment.page_map) != n:
            raise ValueError("completion reservation requires complete base PageMap")
        self.coordinates = frozenset(coords)
        self.runtime = runtime
        self.publish_entries = min(n, len(coords) * n.bit_length()) + len(coords) + 2
        # Declaration + staged extent/receipt identities remain reserved until close.
        self.staging_entries = 3 * len(coords) + 1
        self.tile_entries = tile_entries
        self.entries = self.publish_entries + self.staging_entries + tile_entries
        if not runtime._try_reserve_planning_entries(self.entries):
            raise ResourceBudgetExceeded("transaction metadata reservation exceeds budget")
        try:
            tx._staged_pages.reserve_payload(tx.transaction_id, payload_bytes)
        except BaseException:
            self.close()
            raise

    def validate_page(self, tx, coordinate, payload):
        q = tuple(coordinate)
        if (tx.descriptor != tx.base_descriptor or q not in self.coordinates
                or tx._staged_pages.contains(q)):
            raise ValueError("write outside reserved geometry or duplicate staged Page")
        array = np.asarray(payload)
        if (array.shape != tx.descriptor.page_valid_region(q).shape
                or array.dtype != np.dtype(tx.descriptor.dtype)):
            raise ValueError("reserved Page payload does not match descriptor")

    def validate_subset(self, tx, coordinates):
        """Reject overlap or out-of-envelope work before any kernel launch."""
        coords = tuple(tuple(q) for q in coordinates)
        selected = frozenset(coords)
        if (not coords or len(selected) != len(coords)
                or tx.descriptor != tx.base_descriptor
                or not selected <= self.coordinates
                or any(tx._staged_pages.contains(q) for q in selected)):
            raise ValueError("invalid or already staged completion subset")
        return selected

    def validate_coverage(self, tx):
        if (tx.descriptor != tx.base_descriptor
                or frozenset(tx._staged_pages.keys()) != self.coordinates):
            raise ValueError("reserved update has incomplete or invalid coverage")

    def consume_publish(self, requested):
        # Called under the same Runtime metadata lock that protects publication.
        # Return only publication credits, leaving staging/declaration charged.
        if requested > self.publish_entries or self.publish_entries == 0:
            raise RuntimeError("publication exceeds reserved metadata")
        self.runtime._release_planning_entries(self.publish_entries)
        self.entries -= self.publish_entries
        self.publish_entries = 0

    def close(self):
        if self.entries:
            self.runtime._release_planning_entries(self.entries)
            self.entries = 0
            self.publish_entries = 0


class ProtectedWindow:
    """A real reusable allocation, never transferred to residency."""
    def __init__(self, runtime, size, *, alignment=None, optional=False):
        self.runtime = runtime
        self.pool = runtime.device_pool
        allocate = self.pool.allocate if optional else runtime.device_residency.allocate_workspace_buffer
        self.buffer = allocate(size, owner="protected-execution-window", alignment=alignment)
        self.lease = None
        self.hot = []
        self.staging = []
        self.optional = self.output_lease = None
        self.unknown_transfer = False
        self.tile = None
        self.offsets = ()
        self.out_offset = 0
        self.scratch_offset = None
        self.hits = 0
        self.hot_input_bytes = 0
        # None is the legacy uncoordinated path; an explicit set requires
        # every borrowed input to be authorized by the current Grant.
        self.authorized_input_versions = None
        self.authorized_outputs = None
        self.adoptable = 0
        # 统一资源事件（只观测）：Tile 生命周期、Page 搬运与内核调用。
        self._telemetry_identity = None
        self._telemetry_open = False
        self._telemetry_tenant = None
        self._telemetry_transaction = None
        # 竞技场图化传输：只在显式图槽绑定时启用，逐页回退到普通 prefetch。
        self._graph_arena = None
        self._graph_index = None
        self._graph_launch = None
        self._graph_host = None
        self._graph_source = None
        self._graph_pending = None
        # 显式预取流水：H2D 先于内核发出，D2H 在独立流上完成。
        self._pipe_state = None
        self._pipe_source = None
        self._pipe_event = None
        self._pipe_done = None
        self._pipe_compute_event = None
        self._pipe_compute_stream = None
        self._pipe_d2h_stream = None
        self._pipe_h2d_stream = None
        self._pipe_device = None
        # 双缓冲窗口槽编号（0/1），由 group 执行器在预取前设置。
        self.graph_slot_id = 0
        # 每个窗口槽的独立 stream，使跨页 H2D/内核/D2H 真正重叠。
        self.graph_stream = None

    def fence(self):
        if self.unknown_transfer:
            self.pool._synchronize_device_after_event_error()
            self.unknown_transfer = False
        for name in ("output_lease", "lease"):
            lease = getattr(self, name)
            if lease is not None:
                lease.close(wait=True)
                if self.pool.has_lease(lease.lease_id):
                    self.pool.reap(wait=True)
                if self.pool.has_lease(lease.lease_id):
                    raise RuntimeError("protected window completion is unconfirmed")
                setattr(self, name, None)
        while self.hot:
            lease = self.hot[-1]
            lease.close(wait=True)
            self.runtime.device_residency.reap(wait=True)
            if self.pool.has_lease(lease._device_lease.lease_id):
                raise RuntimeError("resident input retirement is unconfirmed")
            self.hot.pop()

    def _release_tile(self):
        self.fence()
        if self._telemetry_open:
            self._telemetry_tile_close("abandoned")
        while self.staging:
            self.staging[-1].close()
            self.staging.pop()
        if self.optional is not None:
            self.optional.close()
            self.optional = None
        self.tile = None

    def close(self):
        self._release_tile()
        self.buffer.close()
        if self.pool.has_allocation(self.buffer.allocation_id, self.buffer.generation):
            self.pool.reap(wait=True)
        if self.pool.has_allocation(self.buffer.allocation_id, self.buffer.generation):
            raise RuntimeError("protected window still owns an allocation")

    # -- 统一资源事件（只观测） ------------------------------------------
    def _telemetry_tile_open(self, tx, tile):
        recorder = getattr(self.runtime, "telemetry", None)
        self._telemetry_identity = f"{tx.transaction_id}:{tile.coordinate!r}"
        self._telemetry_tenant = tx.backing_tenant
        self._telemetry_transaction = tx.transaction_id
        if recorder is None:
            self._telemetry_open = False
            return
        try:
            recorder.tile_alloc(
                self._telemetry_identity,
                tile.output_bytes + sum(p.byte_length for p in tile.input_pages),
                tenant=self._telemetry_tenant,
                transaction=self._telemetry_transaction,
                detail=(("coordinate", repr(tile.coordinate)),),
            )
            self._telemetry_open = True
        except Exception:
            self._telemetry_open = False

    def _telemetry_transfer(self, source, target, nbytes, *, resource, identity, status="completed"):
        recorder = getattr(self.runtime, "telemetry", None)
        if recorder is None or not nbytes:
            return
        try:
            recorder.transfer(
                source, target, nbytes, resource=resource, identity=identity,
                tenant=self._telemetry_tenant, transaction=self._telemetry_transaction,
                status=status,
            )
        except Exception:
            return

    def _telemetry_kernel(self, duration_ns, tile):
        recorder = getattr(self.runtime, "telemetry", None)
        if recorder is None:
            return
        try:
            recorder.kernel(
                "tile", self._telemetry_identity, duration_ns=duration_ns,
                nbytes=tile.output_bytes, tenant=self._telemetry_tenant,
                transaction=self._telemetry_transaction,
                detail=(("stage", "enqueue"),),
            )
        except Exception:
            return

    def _telemetry_tile_close(self, status):
        if not self._telemetry_open:
            return
        recorder = getattr(self.runtime, "telemetry", None)
        self._telemetry_open = False
        if recorder is None:
            return
        try:
            recorder.release(
                "hbm", self._telemetry_identity, status=status,
                tenant=self._telemetry_tenant, transaction=self._telemetry_transaction,
            )
        except Exception:
            return

    def prefetch(self, tx, plan, tile, transfer):
        """Resolve inputs and issue their H2D before any kernel is enqueued."""
        if self.tile is not None:
            raise RuntimeError("protected slot is occupied")
        self.tile = tile
        self._telemetry_tile_open(tx, tile)
        cursor = 0

        def place(size, alignment):
            nonlocal cursor
            alignment = max(alignment, self.pool.alignment)
            cursor += (-cursor) % alignment
            start = cursor
            cursor += size
            if cursor > self.buffer.byte_length:
                raise ResourceBudgetExceeded("Tile exceeds protected window")
            return start

        offsets = []
        manager = self.runtime.device_residency
        if transfer is not None:
            self.lease = self.buffer.lease(owner="protected-tile")
        for page in tile.input_pages:
            offset = place(page.byte_length, np.dtype(page.dtype).alignment)
            binding = plan.sources[page.source]
            with self.runtime._metadata_lock:
                version = binding.handle._resolve_page_version(page.coordinate, binding.snapshot)
                if version.page_version_id != page.page_version_id:
                    raise RuntimeError("input PageVersion differs from plan")
                hot = (manager.try_lease_valid(version)
                       if self.authorized_input_versions is None
                       or version.page_version_id in self.authorized_input_versions else None)
            if hot is not None:
                self.hot.append(hot)
                self.hits += 1
                self.hot_input_bytes += page.byte_length
                offsets.append((offset, hot))
                continue
            if 4 * page.byte_length > host_window(tx.runtime):
                raise ResourceBudgetExceeded("protected input exceeds pageable Host window")
            with binding.handle.lease_page(page.coordinate, snapshot=binding.snapshot,
                                           owner="protected-window-read") as page_lease:
                if page_lease.page_version_id != page.page_version_id:
                    raise RuntimeError("input PageVersion differs from plan")
                data = page_lease.read()
                if (data.nbytes != page.byte_length or data.shape != page.region.shape
                        or data.dtype != np.dtype(page.dtype)):
                    raise RuntimeError("input Page differs from plan")
                if transfer is None:
                    self.unknown_transfer = True
                    self.buffer.write(data, relative_offset=offset)
                    self.unknown_transfer = False
                else:
                    staging = transfer.inputs.acquire()
                    self.staging.append(staging)
                    staging.write_array(data)
                    self.lease.retain_until_complete(staging)
                    self.lease.copy_from_host_async(staging.host_buffer, page.byte_length,
                                                    transfer.h2d, relative_offset=offset)
            del data
            self._telemetry_transfer(
                "host", "hbm", page.byte_length, resource="page",
                identity=page.page_version_id,
            )
            offsets.append((offset, None))
        self.offsets = offsets
        self.out_offset = place(tile.output_bytes, np.dtype(tx.descriptor.dtype).alignment)
        self.scratch_offset = place(tile.workspace_bytes, 1) if tile.workspace_bytes else None
        if self.lease is None:
            self.lease = self.buffer.lease(owner="protected-tile")
        if tx.runtime.retain_backed_outputs:
            if self.authorized_outputs is None:
                self.optional = manager.try_optional_output(tile.output_bytes,
                                                            alignment=np.dtype(tx.descriptor.dtype).alignment)
            else:
                self.optional = self.authorized_outputs.get(tile.coordinate)
                if self.optional is not None and self.optional.byte_length != tile.output_bytes:
                    raise RuntimeError("authorized candidate extent size mismatch")
            if self.optional is not None:
                self.output_lease = self.optional.lease(owner="optional-output")

    def graph_prefetch(self, tx, plan, tile, arena, index, launch):
        """Prepare one cold Page for a full-page CUDA Graph replay.

        Page bytes stay in Host and are staged into the arena's pinned input;
        resident inputs are read through their lease before replay. The actual
        H2D + kernel + D2H is issued by ``arena.run_page`` in ``finish``.
        """
        if self.tile is not None:
            raise RuntimeError("protected slot is occupied")
        if (len(tile.input_pages) != 1 or tile.workspace_bytes
                or tx.runtime.retain_backed_outputs):
            raise RuntimeError("graph transport requires one cold Page and no workspace")
        self.tile = tile
        self._telemetry_tile_open(tx, tile)
        page = tile.input_pages[0]
        manager = self.runtime.device_residency
        binding = plan.sources[page.source]
        with self.runtime._metadata_lock:
            version = binding.handle._resolve_page_version(page.coordinate, binding.snapshot)
            if version.page_version_id != page.page_version_id:
                raise RuntimeError("input PageVersion differs from plan")
            hot = (manager.try_lease_valid(version)
                   if self.authorized_input_versions is None
                   or version.page_version_id in self.authorized_input_versions else None)
        self._graph_arena = arena
        self._graph_index = index
        self._graph_launch = launch
        self._graph_slot_id = self.graph_slot_id
        self._graph_pending = None
        if hot is not None:
            self.hot.append(hot)
            self.hits += 1
            self.hot_input_bytes += page.byte_length
            self._graph_source = hot.view()
            self._graph_host = None
            self._pipe_prefetch(arena, None)
            return
        if 4 * page.byte_length > host_window(tx.runtime):
            raise ResourceBudgetExceeded("protected input exceeds pageable Host window")
        with binding.handle.lease_page(page.coordinate, snapshot=binding.snapshot,
                                       owner="protected-window-read") as page_lease:
            if page_lease.page_version_id != page.page_version_id:
                raise RuntimeError("input PageVersion differs from plan")
            data = page_lease.read()
            if (data.nbytes != page.byte_length or data.shape != page.region.shape
                    or data.dtype != np.dtype(page.dtype)):
                raise RuntimeError("input Page differs from plan")
            self._graph_host = np.array(data, copy=True)
        del data
        self._graph_source = None
        self._telemetry_transfer(
            "host", "hbm", page.byte_length, resource="page",
            identity=page.page_version_id,
        )
        self._pipe_prefetch(arena, self._graph_host)

    def _pipe_prefetch(self, arena, host_input):
        """Issue the H2D now so it can overlap an earlier page's kernel."""
        from memt_stack.matrix_memory.planning.batch.page_graph_arena import (
            page_prefetch_enabled,
        )
        if not page_prefetch_enabled():
            return
        import torch
        device = torch.device("cuda", arena.key.device_index)
        source, event = arena.prefetch_page(
            self._graph_slot_id, host_input, self._graph_source, device)
        self._pipe_state = arena._slot_buffers(
            self._graph_slot_id, (arena.key.rows, arena.key.cols),
            torch.float32, device)
        self._pipe_source = source
        self._pipe_event = event
        self._pipe_h2d_stream = arena._pipe_stream("h2d", self._graph_slot_id, device)
        self._pipe_device = device

    def activate(self, tx, kernel, transition, stream, *, transfer=None):
        """Enqueue the Page kernel after prefetched inputs (and its D2H)."""
        if self._graph_arena is not None:
            # Submit the whole H2D + kernel + D2H as one graph replay; the
            # matching finish only waits for this page's D2H to complete.
            import torch

            if self._pipe_state is not None:
                compute = (self.graph_stream if self.graph_stream is not None
                           else stream)
                with ExitStack() as uses:
                    for hot in self.hot:
                        uses.enter_context(hot.use_on(compute))
                    _, self._pipe_done = self._graph_arena.enqueue_page(
                        self._graph_slot_id, self._graph_launch, self._pipe_source,
                        self._pipe_event, compute, self._pipe_device)
                    self._pipe_compute_event = self._pipe_state.get("compute_done")
                    self._pipe_compute_stream = self._pipe_state.get("compute_stream")
                    self._pipe_d2h_stream = self._pipe_state.get("d2h_stream")
                return
            target = self.graph_stream if self.graph_stream is not None else stream
            context = torch.cuda.stream(target) if target is not None else nullcontext()
            with context:
                self._graph_pending = self._graph_arena.submit(
                    self._graph_slot_id, self._graph_index,
                    self._graph_host, self._graph_source, self._graph_launch,
                )
            return
        tile = self.tile
        if tile is None:
            raise RuntimeError("protected slot has no prefetched tile")
        out_lease = self.output_lease or self.lease
        out_offset = 0 if self.output_lease is not None else self.out_offset
        views = tuple(hot.view() if hot is not None else self.lease.view(page.dtype, page.region.shape, offset)
                      for page, (offset, hot) in zip(tile.input_pages, self.offsets))
        output = out_lease.view(tx.descriptor.dtype, tile.output.shape, out_offset)
        scratch = (None if self.scratch_offset is None else
                   self.lease.view("uint8", (tile.workspace_bytes,), self.scratch_offset))
        context = nullcontext()
        if self.pool.device.startswith("cuda"):
            import torch
            device = torch.device(self.pool.device)
            stream = torch.cuda.current_stream(device) if stream is None else stream
            if torch.device(stream.device) != device:
                raise ValueError("protected window stream device mismatch")
            context = torch.cuda.stream(stream)
        if transfer is not None:
            self.lease.wait_on(stream)
        with context, ExitStack() as uses:
            uses.enter_context(self.lease.use_on(stream))
            if self.output_lease is not None:
                uses.enter_context(self.output_lease.use_on(stream))
            for hot in self.hot:
                uses.enter_context(hot.use_on(stream))
            started_ns = perf_counter_ns()
            result = kernel(TileInputs(views, tile), output, scratch, tile, stream, transition)
            self._telemetry_kernel(perf_counter_ns() - started_ns, tile)
            if result is not None:
                raise TypeError("Page kernel must write into output and return None")
        if transfer is not None:
            self.readback = transfer.outputs.acquire()
            self.staging.append(self.readback)
            out_lease.retain_until_complete(self.readback)
            out_lease.wait_on(transfer.d2h)
            out_lease.copy_to_host_async(self.readback.host_buffer, tile.output_bytes,
                                         transfer.d2h, relative_offset=out_offset)

    def launch(self, tx, plan, tile, kernel, transition, stream, *, transfer=None):
        self.prefetch(tx, plan, tile, transfer)
        self.activate(tx, kernel, transition, stream, transfer=transfer)

    def finish(self, tx, *, transfer=None):
        tile = self.tile
        if self._graph_arena is not None:
            if self._pipe_done is not None:
                self._pipe_done.synchronize()
                payload = self._pipe_state["host_out"].numpy().reshape(tile.output.shape)
            else:
                payload = self._graph_arena.collect(self._graph_pending)
                payload = np.asarray(payload).reshape(tile.output.shape)
            tx._put_staged_page(tile.coordinate, payload)
            self._telemetry_transfer(
                "hbm", "host", tile.output_bytes, resource="page",
                identity=f"{tx.transaction_id}:out:{tile.coordinate!r}",
            )
            self._telemetry_tile_close("completed")
            self._graph_arena = None
            self._graph_index = None
            self._graph_launch = None
            self._graph_host = None
            self._graph_source = None
            self._graph_pending = None
            self._pipe_state = None
            self._pipe_source = None
            self._pipe_event = None
            self._pipe_done = None
            self._pipe_compute_event = None
            self._pipe_compute_stream = None
            self._pipe_d2h_stream = None
            self._pipe_h2d_stream = None
            self._pipe_device = None
            self._release_tile()
            return
        self.fence()
        if transfer is None:
            self.unknown_transfer = True
            source = self.optional or self.buffer
            raw = source.read(tile.output_bytes, relative_offset=0 if self.optional is not None else self.out_offset)
            self.unknown_transfer = False
            payload = np.frombuffer(raw, dtype=tx.descriptor.dtype).reshape(tile.output.shape)
        else:
            payload = self.readback._numpy_view(tx.descriptor.dtype, tile.output.shape, tile.output_bytes)
        receipt = tx._put_staged_page(tile.coordinate, payload)
        del payload
        if self.optional is not None and tx._retain_backed_output(tile.coordinate, self.optional, receipt):
            self.optional = None
            self.adoptable += 1
        self._telemetry_transfer(
            "hbm", "host", tile.output_bytes, resource="page",
            identity=f"{tx.transaction_id}:out:{tile.coordinate!r}",
        )
        self._telemetry_tile_close("completed")
        self._release_tile()

    def execute(self, tx, plan, tile, kernel, transition, stream):
        self.launch(tx, plan, tile, kernel, transition, stream)
        self.finish(tx)


class _ProtectedPlanning:
    """Local budget carved from already reserved Runtime metadata entries."""
    def __init__(self, tile_entries, credits):
        self.tile_entries = tile_entries
        self.credits = credits
        self.used = 0

    def reserve(self, count):
        if self.used + count > self.credits:
            return False
        self.used += count
        return True

    def release(self, count):
        if not 0 <= count <= self.used:
            raise RuntimeError("protected planning reservation mismatch")
        self.used -= count


class _ProtectedExecution:
    def __init__(self, runtime):
        self.runtime = runtime
        self.windows = []
        self.inputs = self.outputs = None
        self.h2d = self.d2h = None
        self.extra_entries = 0

    def close(self):
        while self.windows:
            self.windows[-1].close()
            self.windows.pop()
        self.close_staging()
        if self.extra_entries:
            self.runtime._release_planning_entries(self.extra_entries)
            self.extra_entries = 0

    def close_staging(self):
        for name in ("inputs", "outputs"):
            pool = getattr(self, name)
            if pool is not None:
                pool.close()
                setattr(self, name, None)

    def open_staging(self, max_input, max_inputs, max_output, stream, *, slots=2):
        if type(slots) is not int or slots not in (1, 2):
            raise ValueError("invalid protected staging depth")
        runtime = self.runtime
        cuda = runtime.device_pool.device.startswith("cuda")
        size = slots * (max_input * max_inputs + max_output)
        if cuda:
            if size > runtime.budget.pinned_bytes:
                return False
            import torch
            device = torch.device(runtime.device_pool.device)
            if stream is not None and torch.device(stream.device) != device:
                raise ValueError("protected window stream device mismatch")
            self.h2d = torch.cuda.Stream(device=device)
            self.d2h = torch.cuda.Stream(device=device)
        elif stream is not None:
            raise ValueError("CPU protected pipeline does not accept a stream")
        elif size + 4 * max(max_input, max_output) > host_window(runtime):
            return False
        try:
            if max_inputs:
                self.inputs = PinnedHostStagingPool(max_input, slots=slots * max_inputs, pin_memory=cuda,
                                                    device=runtime.device_pool.device)
            self.outputs = PinnedHostStagingPool(max_output, slots=slots, pin_memory=cuda,
                                                 device=runtime.device_pool.device)
        except (RuntimeError, MemoryError):
            self.close_staging()
            return False
        return True


@dataclass(frozen=True)
class ProtectedExecutionReport(PagePlanSummary):
    depth: int
    schedule: str
    resident_hits: int
    retained_outputs: int
    fallback_reason: str | None = None


def stage_protected_update(tx, admission, kernel, *, stream=None, options=None, successor_hint=None):
    """Reserve required W first; add optional slot and scheduling only before launch."""
    from ...adapters.update import UpdateExecutionOptions
    from ..update.update_scheduler import iter_update_candidates

    options = UpdateExecutionOptions(protected_window=True) if options is None else options
    runtime = tx.runtime
    authority = options.window_authority
    spec = admission.bound.geometry.spec
    if (spec.target != tx.base_descriptor or spec.sparse or spec.fill_new
            or not spec._full_page_writes):
        raise ValueError("protected updates require fixed geometry and full-Page writes")
    with runtime._execution_lock:
        tx._ensure_open()
        admission.bound.validate_transaction(tx)
        try:
            summary = admission.preflight()
            if not summary.tile_count:
                return ProtectedExecutionReport(0, 0, 0, 0, 0, 0, options.schedule, 0, 0)
            tile_entries = per_plan = max_inputs = max_input = 0
            alignment = max(runtime.device_pool.alignment, np.dtype(spec.target.dtype).alignment)
            for transition, plan in admission.iter_page_plans():
                tile = plan.tile(transition.coordinate)
                entries = len(tile.reads) + 2 * len(tile.input_pages) + len(tile.fragments)
                tile_entries = max(tile_entries, entries)
                per_plan = max(per_plan, 1 + entries + len(transition.writes) + len(transition.preserve)
                               + len(transition.initialize) + len(transition.source_fragments))
                max_inputs = max(max_inputs, len(tile.input_pages))
                for page in tile.input_pages:
                    max_input = max(max_input, page.byte_length)
                    alignment = max(alignment, np.dtype(page.dtype).alignment)
                    if 4 * page.byte_length > host_window(runtime):
                        raise ResourceBudgetExceeded("protected input exceeds pageable Host window")
            coordinates = tuple(tuple(a // p for a, p in zip(region.starts, spec.target.page_shape))
                                for region in spec.writes)
            existing = tx._completion is not None
            if existing:
                selected = tx._completion.validate_subset(tx, coordinates)
            else:
                tx.reserve_update_pages(coordinates, _tile_entries=per_plan)
                selected = tx._completion.coordinates
            tx._successor_hint = successor_hint if successor_hint is not None and successor_hint.matches(tx, spec.target) else None
            owner = _ProtectedExecution(runtime)
            tx._device_tile_cleanup = owner
            schedule = options.schedule
            fallback = []
            depth = 1
            ready = min(options.ready_window, summary.tile_count)
            # Account for queued, selected, speculative and in-flight plans.
            credits = 2 * ready + 32
            planning_extra = (ready + 3) * per_plan + credits if schedule != "fifo" else 0
            if planning_extra and not runtime._try_reserve_planning_entries(planning_extra):
                schedule = "fifo"
                planning_extra = 0
                fallback.append("scheduler metadata")
            owner.extra_entries += planning_extra
            try:
                # A caller-owned envelope may span multiple layer barriers.
                # Reserve only the missing transient planning credits here;
                # output and publication reservations remain transaction-owned.
                if existing:
                    extra = max(0, per_plan - tx._completion.tile_entries)
                    if extra:
                        if not runtime._try_reserve_planning_entries(extra):
                            raise ResourceBudgetExceeded("completion subset planning exceeds budget")
                        owner.extra_entries += extra
                if authority is None:
                    owner.windows.append(ProtectedWindow(runtime, summary.minimum_pool_bytes, alignment=alignment))
                else:
                    desired_depth = 1
                    if options.pipeline_depth == 2 and summary.tile_count > 1:
                        if runtime._try_reserve_planning_entries(per_plan):
                            owner.extra_entries += per_plan
                            desired_depth = 2
                        else:
                            fallback.append("second slot metadata")
                    depth, reason = authority.prepare_execution(
                        tx, selected, summary.minimum_pool_bytes, alignment, owner,
                        depth=desired_depth, max_input=max_input, max_inputs=max_inputs,
                        max_output=summary.max_output_bytes, stream=stream,
                    )
                    if reason:
                        fallback.append(reason)
                if authority is None and options.pipeline_depth == 2 and summary.tile_count > 1:
                    if runtime._try_reserve_planning_entries(per_plan):
                        owner.extra_entries += per_plan
                        try:
                            owner.windows.append(ProtectedWindow(runtime, summary.minimum_pool_bytes,
                                                                 alignment=alignment, optional=True))
                        except DeviceOutOfMemory:
                            fallback.append("second slot allocation")
                        else:
                            if owner.open_staging(max_input, max_inputs, summary.max_output_bytes, stream):
                                depth = 2
                            else:
                                owner.windows[-1].close()
                                owner.windows.pop()
                                fallback.append("Host staging budget/allocation")
                    else:
                        fallback.append("second slot metadata")
                planning = _ProtectedPlanning(tile_entries, credits if planning_extra else 0)
                pending = []
                count = 0
                with closing(iter_update_candidates(admission, schedule=schedule, ready_window=ready,
                                                     protected=planning)) as candidates:
                    for candidate in candidates:
                        window = owner.windows[count % depth]
                        if window.tile is not None:
                            assert pending.pop(0) is window
                            window.finish(tx, transfer=owner if depth == 2 else None)
                            if authority is not None:
                                authority.after_tile(window)
                        if authority is not None:
                            authority.before_tile(candidate.physical, window)
                        window.launch(tx, candidate.plan, candidate.physical, kernel, candidate.transition,
                                      stream, transfer=owner if depth == 2 else None)
                        count += 1
                        if depth == 1:
                            window.finish(tx)
                            if authority is not None:
                                authority.after_tile(window)
                        else:
                            pending.append(window)
                    for window in pending:
                        window.finish(tx, transfer=owner)
                        if authority is not None:
                            authority.after_tile(window)
                if planning.used:
                    raise RuntimeError("protected planner leaked local credits")
                if not all(tx._staged_pages.contains(q) for q in selected):
                    raise ValueError("completion subset has incomplete coverage")
                if not existing:
                    tx._completion.validate_coverage(tx)
                report = ProtectedExecutionReport(count, summary.max_input_bytes, summary.max_output_bytes,
                                                   summary.max_workspace_bytes, summary.minimum_pool_bytes, depth, schedule,
                                                   sum(w.hits for w in owner.windows),
                                                   sum(w.adoptable for w in owner.windows),
                                                   "; ".join(fallback) or None)
                if authority is not None:
                    authority.finish()
            finally:
                # Cleanup owns all active DMA/leases until it succeeds.
                owner.close()
                tx._device_tile_cleanup = None
            if authority is not None:
                authority.retire()
            return report
        except BaseException:
            tx._device_candidate_failed = True
            if authority is not None:
                authority.abort()
            raise
