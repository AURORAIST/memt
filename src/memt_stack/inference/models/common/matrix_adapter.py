"""Describe native memory matrices without replacing their pools or kernels."""

from dataclasses import dataclass

import torch

from memt_stack.inference.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_stack.inference.runtime.matrix.contract import ExecutionMode, MemoryContract
from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor
from memt_stack.inference.runtime.matrix.plans import (
    AccessPlan,
    ExecutionStage,
    OperationPlan,
    UpdatePlan,
)


@dataclass(frozen=True)
class NativeRequest:
    hidden: object
    lengths: tuple[int, ...]
    commit: bool
    projection: object = None


@dataclass(frozen=True)
class NativePageBindings:
    read_pages: object
    write_pages: object | None = None


class MemTMatrixAdapter:
    """Each native head is a matrix; legacy residency owns all page lifetimes.

    Fingerprints bind to this process's loaded parameter identities/versions.
    They deliberately do not authorize reuse across independently loaded models.
    """

    def __init__(self, pool, layer, block, *, contract=None, tiled_window_bytes=0):
        self.pool, self.layer, self.block = pool, layer, block
        _, heads, rows, columns = pool.geometry.layer_shapes[layer]
        self._weights = self._signature()
        self._bind_parameters()
        if contract is None:
            descriptors = tuple(
                MatrixDescriptor(
                    f"layer.{layer}.head.{head}", (rows, columns), (rows, columns)
                )
                for head in range(heads)
            )
            contract = MemoryContract(
                descriptors,
                CompatibilityDescriptor(
                    type(block).__qualname__,
                    "native-matrix-fp32-v1",
                    "native-packed-memory-v1",
                    (("loaded_parameters", repr(self._weights)),)
                    if self._weights[2]
                    and all(item[2] is not None for item in self._weights[2])
                    else (),
                ),
            )
        self._head_ids = tuple(descriptor.matrix_id for descriptor in contract.matrices)
        self._head_rows, self._head_cols = rows, columns
        # TILED streaming is opt-in: only blocks that expose a windowed stage
        # primitive and a positive byte budget enable it. Default keeps the
        # existing FULL_WORKING_SET path byte-for-byte unchanged.
        self._tiled_window_bytes = int(tiled_window_bytes or 0)
        self._tiled_enabled = bool(
            self._tiled_window_bytes > 0
            and getattr(block, "supports_tiled_window", False)
        )
        if self._tiled_enabled:
            contract = MemoryContract(
                contract.matrices,
                contract.compatibility,
                modes=(ExecutionMode.FULL_WORKING_SET, ExecutionMode.TILED),
            )
        self.contract = contract
        self._keys = tuple(
            key for descriptor in contract.matrices for key, _ in descriptor.tiles()
        )
        self._plans = {
            commit: (
                self._build_tiled_plan(commit)
                if self._tiled_enabled
                else self._build_plan(commit)
            )
            for commit in (False, True)
        }
        # Per-request TILED accumulators, populated by plan()/execute_stage().
        self._tiled_proj = None
        self._tiled_read = None

    def _build_plan(self, commit):
        regions = tuple(
            descriptor.region for descriptor in self.contract.descriptors.values()
        )
        writes = regions if commit else ()
        access = AccessPlan(regions, writes)
        access.validate(self.contract.descriptors, self.contract.descriptors)
        return OperationPlan(access, UpdatePlan(writes) if writes else None)

    def _build_tiled_plan(self, commit):
        """Partition heads into windowed stages bounded by ``window_bytes``.

        Each native head is one matrix (a full ``[K, V]`` page). A stage covers a
        contiguous head subset; commit stages additionally pin a same-sized
        candidate writer per head. The generic ``WindowBindings`` enforces the
        byte budget and raises ``MemoryError`` before pinning when even a single
        stage does not fit.
        """
        regions = tuple(self.contract.descriptors[mid].region for mid in self._head_ids)
        per_head_bytes = self._head_rows * self._head_cols * 4  # FP32 state pages
        head_bytes = per_head_bytes * (2 if commit else 1)
        heads_per_stage = max(1, self._tiled_window_bytes // head_bytes)
        stages = []
        prev = None
        for start in range(0, len(self._head_ids), heads_per_stage):
            end = min(start + heads_per_stage, len(self._head_ids))
            name = f"heads.{start}.{end}"
            stage_regions = tuple(regions[start:end])
            stages.append(
                ExecutionStage(
                    name,
                    (prev,) if prev else (),
                    reads=stage_regions,
                    writes=stage_regions if commit else (),
                )
            )
            prev = name
        writes = regions if commit else ()
        access = AccessPlan(
            reads=regions,
            writes=writes,
            stages=tuple(stages),
            scratch_bytes=heads_per_stage * per_head_bytes * 8,
            mode=ExecutionMode.TILED,
            window_bytes=self._tiled_window_bytes,
        )
        access.validate(self.contract.descriptors, self.contract.descriptors)
        return OperationPlan(access, UpdatePlan(writes) if writes else None)

    def _bind_parameters(self):
        """Cache the static parameter structure for cheap per-layer checks."""
        self._parameters = tuple(getattr(self.block, "named_parameters", lambda: ())())
        self._parameter_versions = tuple(
            None if value.is_inference() else value._version
            for _, value in self._parameters
        )
        self._block_id = id(self.block)

    def _verify_parameters(self):
        if id(self.block) != self._block_id:
            raise RuntimeError("Native model parameters changed after contract binding")
        current = tuple(getattr(self.block, "named_parameters", lambda: ())())
        if len(current) != len(self._parameters):
            raise RuntimeError("Native model parameters changed after contract binding")
        for (name, value), (cached_name, cached), version in zip(
            current, self._parameters, self._parameter_versions, strict=True
        ):
            if name != cached_name or id(value) != id(cached):
                raise RuntimeError(
                    "Native model parameters changed after contract binding"
                )
            if version is not None and value._version != version:
                raise RuntimeError(
                    "Native model parameters changed after contract binding"
                )

    def _signature(self):
        parameters = getattr(self.block, "named_parameters", lambda: ())()
        values = []
        for name, value in parameters:
            try:
                version = value._version
            except RuntimeError:
                # Inference tensors have no mutation counter. Identity is only
                # a process-local binding, never evidence for model migration.
                version = None
            values.append((name, id(value), version))
        return id(self.block), repr(getattr(self.block, "config", None)), tuple(values)

    def plan(self, descriptors, request):
        self._verify_parameters()
        if self._tiled_enabled:
            # Project once per request; execute_stage reuses the cached q/k/v/gate
            # across all head-subset stages so each stage only re-reads state.
            context = request.projection or self.project_context(
                request.hidden, request.commit, request.lengths
            )
            self._tiled_proj, self._tiled_gates, self._flash_qk, self._flash_writer = (
                context
            )
            self._tiled_read = None
        return self._plans[bool(request.commit)]

    def project_context(self, hidden, commit, lengths=None):
        import torch.nn.functional as F

        block = self.block
        if hasattr(block, "kv_groups"):
            q, k, v, gate, erase, write, decay = block._project(hidden)
            query, key = block._prepare_qk(q, k, erase)
            writer = None
            if commit:
                from memt_stack.inference.models.common.plan_cache import writer_plan
                from memt_stack.inference.models.deepseek.ops.packed import (
                    packed_plan,
                    prepare_writer,
                )

                plan = writer_plan(
                    packed_plan,
                    lengths or (len(hidden),),
                    hidden.device,
                    chunk_tokens=block.chunk_tokens,
                )
                writer = prepare_writer(key, v, decay, write, plan)
            return (q, k, v, gate), (erase, write, decay), (query, key), writer
        hidden_batch = hidden.unsqueeze(0)
        weight, dim = block.in_proj.weight, block.head_dim
        q, k, v = F.linear(hidden_batch, weight[: block.qkv_width]).split(
            block.qkv_rows, dim=-1
        )
        q, k, v = [
            projection.view(1, len(hidden), block.num_heads, dim)
            for projection in (q, k, v)
        ]
        gate = block.g_down(F.linear(hidden_batch, weight[-block.gate_rank :]))
        gates = (
            block._write_gates(
                F.linear(hidden_batch, weight[block._write_gate_slice]), 1, len(hidden)
            )
            if commit
            else None
        )
        return (q, k, v, gate), gates, None, None

    @staticmethod
    def slice_context(context, start, stop):
        return tuple(
            None if group is None else tuple(value[:, start:stop] for value in group)
            for group in context
        )

    def execute_stage(self, bindings, request, stage):
        """Run one head-subset window through the real kernels, accumulating read.

        Reuses the same dense kernels/reference ops as the FULL_WORKING_SET path;
        ``take_tiled_output`` applies ``o_norm`` once after all stages, so the
        per-head reduction and projection order are preserved (diff 0 vs full).
        """
        block = self.block
        device = request.hidden.device
        h0, h1 = (int(x) for x in stage.name.split(".")[1:])
        q, k, v, _gate = self._tiled_proj
        head_ids = self._head_ids[h0:h1]
        regions = [self.contract.descriptors[mid].region for mid in head_ids]
        state = torch.stack([bindings.read(region) for region in regions]).unsqueeze(0)
        if device.type == "cpu":
            read, nb = self._stage_reference(block, q, k, v, state, request, h0, h1)
        else:
            read, nb = self._stage_triton(block, q, k, v, state, request, h0, h1)
        if read.dim() == 3:  # CPU reference returns [L, H, V]
            read = read.unsqueeze(0)
        if self._tiled_read is None:
            self._tiled_read = torch.empty(
                1,
                read.shape[1],
                block.num_heads,
                block.head_dim,
                device=device,
                dtype=read.dtype,
            )
        self._tiled_read[:, :, h0:h1, :] = read
        if request.commit:
            for i, region in enumerate(regions):
                bindings.write(region, nb[0, i])
            bindings.mark_written()

    def _stage_triton(self, block, q, k, v, state, request, h0, h1):
        from memt_stack.inference.models.qwen.ops.normalization import l2norm
        from memt_stack.inference.models.qwen.ops.packed import token_memory_packed
        from memt_stack.inference.models.qwen.ops.query_plan import query_plan
        from memt_stack.inference.models.qwen.ops.read import memt_gdn2_read_fwd

        lengths = list(request.lengths)
        if self._flash_qk is not None:
            from memt_stack.inference.models.common.plan_cache import writer_plan
            from memt_stack.inference.models.deepseek.ops._triton.state import memt_gdn2_fwd_h
            from memt_stack.inference.models.deepseek.ops.packed import packed_plan
            from memt_stack.inference.models.deepseek.ops.read import (
                packed_snapshot_read,
                snapshot_read,
            )

            query, key = self._flash_qk
            query, key = (value[:, :, h0:h1].contiguous() for value in (query, key))
            if not request.commit:
                return packed_snapshot_read(
                    query, state, lengths, block.read_scale
                ), None
            w, u, kg, decay = (
                value[:, :, h0:h1].contiguous() for value in self._flash_writer
            )
            plan = writer_plan(
                packed_plan, lengths, state.device, chunk_tokens=block.chunk_tokens
            )
            read = snapshot_read(
                query, state, lengths, block.read_scale, bf16_accumulator_output=True
            )
            _, final = memt_gdn2_fwd_h(
                kg, w, u, decay, plan, initial_state=state, output_final_state=True
            )
            return read, final
        if not request.commit:
            qn = l2norm(q[:, :, h0:h1, :].contiguous())
            plan = query_plan(lengths, state.device)
            rb = memt_gdn2_read_fwd(
                qn, state.contiguous(), plan, block.read_scale, out_dtype=v.dtype
            )
            return rb, None
        erase, write, log_decay = self._tiled_gates
        qs, ks, erases = block._symmetric_inputs(q, k, erase)
        rb, nb = token_memory_packed(
            qs[:, :, h0:h1, :].contiguous(),
            ks[:, :, h0:h1, :].contiguous(),
            v[:, :, h0:h1, :].contiguous(),
            log_decay[:, :, h0:h1, :].contiguous(),
            write[:, :, h0:h1, :].contiguous(),
            state.contiguous(),
            state.contiguous(),
            erase=erases[:, :, h0:h1, :].contiguous(),
            lengths=lengths,
            scale=block.read_scale,
            chunk_tokens=block.chunk_tokens,
            paged=False,
        )
        return rb, nb

    def _stage_reference(self, block, q, k, v, state, request, h0, h1):
        from memt_stack.inference.models.qwen.ops.reference import (
            commit_scan as reference_commit_scan,
        )
        from memt_stack.inference.models.qwen.ops.reference import (
            reference_l2norm,
            snapshot_read,
        )

        lengths = list(request.lengths)
        if not request.commit:
            qn = reference_l2norm(q).squeeze(0)[:, h0:h1, :]
            rb = snapshot_read(qn, state, lengths, block.read_scale)
            return rb, None
        erase, write, log_decay = self._tiled_gates
        key = (reference_l2norm(k).float() * erase.float()).to(k.dtype)
        rb, nb = reference_commit_scan(
            reference_l2norm(q).squeeze(0)[:, h0:h1, :],
            key.squeeze(0)[:, h0:h1, :],
            v.squeeze(0)[:, h0:h1, :],
            write.squeeze(0)[:, h0:h1, :],
            log_decay.squeeze(0)[:, h0:h1, :],
            state,
            lengths,
            scale=block.read_scale,
            chunk_tokens=block.chunk_tokens,
        )
        return rb, nb

    def take_tiled_output(self):
        """Apply ``o_norm`` once over the accumulated read and return the result."""
        block = self.block
        _q, _k, _v, gate = self._tiled_proj
        if self._tiled_read is None:
            raise RuntimeError("No TILED output was produced")
        read = self._tiled_read  # [1, L, H, V]
        # Adapters live across layers/requests; only the caller owns the output.
        self._tiled_read = self._tiled_proj = self._tiled_gates = None
        flash = self._flash_qk is not None
        self._flash_qk = None
        self._flash_writer = None
        if read.device.type == "cpu":
            return block._reference_output(read.squeeze(0), gate), None
        if flash:
            return block.o_norm(read, gate).reshape(
                read.shape[1], block.value_dim
            ), None
        out = block.o_norm(
            read.reshape(-1, block.head_dim), gate.reshape(-1, block.head_dim)
        )
        return out.view(read.shape[1], block.value_dim), None

    def discard_tiled_output(self):
        self._tiled_read = self._tiled_proj = self._tiled_gates = None
        self._flash_qk = self._flash_writer = None

    def execute(self, bindings, request):
        # External reference bindings cannot expose native page addresses.
        # Dispatch before the CUDA/native fast-path selection.
        if getattr(bindings, "reference_only", False):
            try:
                self._verify_parameters()
                return self._execute_external_reference(bindings, request)
            except BaseException:
                bindings.fail()
                raise
        self._verify_parameters()
        if not isinstance(bindings, NativePageBindings) and (
            request.hidden.device.type == "cpu"
            or not hasattr(self.block, "packed_query_pages")
        ):
            return self._execute_reference(bindings, request)
        native = isinstance(bindings, NativePageBindings)
        if native:
            read_pages = bindings.read_pages
            write_pages = bindings.write_pages
        else:
            read_pages = bindings.read_page_table(self._keys, request.hidden.device)
            write_pages = (
                bindings.write_page_table(self._keys, request.hidden.device)
                if request.commit
                else None
            )
        if request.commit:
            if write_pages is None:
                raise ValueError(
                    "Native commit requires independently bound destination pages"
                )
            result = self.block.packed_commit_pages(
                request.hidden,
                read_pages,
                write_pages,
                lengths=request.lengths,
            )
        else:
            result = self.block.packed_query_pages(
                request.hidden, read_pages, lengths=request.lengths
            )
        if result[1] is not None:
            raise RuntimeError("Native page adapter returned a dense state")
        if request.commit and not native:
            bindings.mark_written(self._keys)
        return result

    def execute_gmmr_native(
        self, bindings, request, *, pipeline=False, compute_envelope=None,
        live_schedule=False, ready_window=8,
    ):
        """Explicit native GMMR path with optional R4 live Page scheduling."""
        try:
            self._verify_parameters()
            from memt_stack.inference.models.common.matrix_memory_forward import (
                execute_native_forward,
            )

            return execute_native_forward(
                self, bindings, request, pipeline=pipeline,
                compute_envelope=compute_envelope,
                live_schedule=live_schedule, ready_window=ready_window,
            )
        except BaseException:
            bindings.fail()
            raise

    def _execute_reference(self, bindings, request):
        """Use the same snapshots and transactions with CPU reference algebra."""
        if isinstance(bindings, NativePageBindings):
            raise ValueError("CPU reference execution requires managed matrix bindings")
        states = []
        for reader in bindings.readers:
            heads = []
            for key in self._keys:
                if reader is None:
                    value = torch.zeros(
                        self._head_rows, self._head_cols, device=request.hidden.device
                    )
                else:
                    value = reader.segments.pages._view(reader.snapshot.table.get(key))
                heads.append(value)
            states.append(torch.stack(heads))
        state = torch.stack(states)
        residual, final = self.block.packed(
            request.hidden,
            state,
            lengths=request.lengths,
            commit=request.commit,
            write_states=state,
        )
        if request.commit:
            for index, writer in enumerate(bindings.writers):
                for head, descriptor in enumerate(self.contract.matrices):
                    writer.write(descriptor.region, final[index, head])
            bindings.mark_written(self._keys)
        else:
            mask = torch.tensor(
                [reader is not None for reader in bindings.readers],
                dtype=torch.bool,
                device=request.hidden.device,
            ).repeat_interleave(
                torch.tensor(request.lengths, device=request.hidden.device)
            )
            residual = torch.where(mask[:, None], residual, 0)
        return residual, None

    def _execute_external_reference(self, bindings, request):
        """Stage immutable FP32 heads, then call the existing packed algorithm.

        CPU is useful for contract tests. CUDA uses synchronous transfers;
        these dense tensors are outside the GMMR managed DevicePool.
        """
        if self._tiled_enabled:
            raise ValueError("External reference bindings do not support TILED")
        hidden = request.hidden
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
            raise ValueError("Expected packed hidden tensor [tokens, hidden_size]")
        if hidden.device.type not in ("cpu", "cuda"):
            raise ValueError("External reference execution requires CPU or CUDA")
        lengths = tuple(request.lengths)
        if (
            not lengths
            or any(type(n) is not int or n <= 0 for n in lengths)
            or sum(lengths) != len(hidden)
        ):
            raise ValueError("Invalid packed sample lengths")
        readers = tuple(bindings.readers)
        if len(readers) != len(lengths):
            raise ValueError("Reader count does not match packed samples")
        writers = bindings.writers
        if request.commit:
            if writers is None or len(writers) != len(readers):
                raise ValueError("Commit requires one writer per packed sample")
            if any(reader is None or writer is None
                   for reader, writer in zip(readers, writers, strict=True)):
                raise ValueError("External commit cannot contain padding")
            if len({id(writer) for writer in writers}) != len(writers):
                raise ValueError("Duplicate external candidate in packed commit")
        elif writers is not None:
            raise ValueError("Query cannot bind external writers")

        # Allocate only this layer's dense working set; never assemble a slot.
        shape = (len(readers), len(self.contract.matrices),
                 self._head_rows, self._head_cols)
        state = torch.zeros(shape, dtype=torch.float32, device=hidden.device)
        for sample, reader in enumerate(readers):
            if reader is None:
                continue
            for head, descriptor in enumerate(self.contract.matrices):
                value = reader.read(descriptor.region, device="cpu")
                if (
                    not isinstance(value, torch.Tensor)
                    or value.device.type != "cpu"
                    or value.dtype != torch.float32
                    or tuple(value.shape) != descriptor.shape
                ):
                    raise ValueError("External reader returned invalid head tensor")
                state[sample, head].copy_(value, non_blocking=False)

        # Match the native reference path: both read and update initialize
        # from the same pinned source, never from an unconfirmed candidate.
        residual, final = self.block.packed(
            hidden, state, lengths=lengths, commit=request.commit,
            write_states=state,
        )
        if (
            not isinstance(residual, torch.Tensor)
            or residual.ndim != 2
            or len(residual) != len(hidden)
            or residual.dtype != hidden.dtype
            or residual.device != hidden.device
        ):
            raise RuntimeError("Invalid packed residual")
        if request.commit:
            if (
                not isinstance(final, torch.Tensor)
                or tuple(final.shape) != shape
                or final.dtype != torch.float32
                or final.device != hidden.device
            ):
                raise RuntimeError("Invalid packed candidate state")
            # No publication here. Each synchronous host copy is staged by
            # the transaction, and only MemoryStep.commit may publish it.
            for sample, writer in enumerate(writers):
                for head, descriptor in enumerate(self.contract.matrices):
                    payload = final[sample, head].detach().to(
                        device="cpu", non_blocking=False
                    ).contiguous()
                    writer.write(descriptor.region, payload)
        else:
            if final is not None:
                raise RuntimeError("Read-only packed execution returned a candidate")
            mask = torch.tensor(
                [reader is not None for reader in readers],
                dtype=torch.bool, device=hidden.device,
            ).repeat_interleave(torch.tensor(lengths, device=hidden.device))
            residual = torch.where(mask[:, None], residual, 0)
        return residual, None
