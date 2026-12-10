# 逐层执行：按提交/查询分组运行记忆、回填残差并维护每步状态。

"""Per-layer forward execution."""

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.execution.memory_runtime.stream import metadata_stream
from memt_stack.inference.runtime.session.prepared import prepare_group
from memt_stack.inference.runtime.state.registry import state_locked


class ForwardMixin:
    @torch.no_grad()
    @state_locked
    def run_layer(
        self, layer: int, hidden: torch.Tensor, output: torch.Tensor, compute
    ) -> torch.Tensor:
        """Execute prepared samples and fill caller-owned residual rows."""
        if self.plan is None or layer in self._layers or layer not in self.pool.storage:
            raise SessionError("Each registered memory layer must run once per step")
        if self.external_storage and self._external_cleanup_pending:
            raise SessionError("External cleanup pending")
        if (
            hidden.ndim != 2
            or output.ndim != 2
            or len(hidden) != len(output)
            or len(hidden) < self.plan.token_count
        ):
            raise ValueError("Expected token-row hidden and residual buffers")
        if hidden.device != output.device or hidden.dtype != output.dtype:
            raise ValueError("Residual buffer must match hidden dtype and device")
        if (
            hidden.numel()
            and output.numel()
            and hidden.untyped_storage().data_ptr()
            == output.untyped_storage().data_ptr()
        ):
            raise ValueError("Residual buffer must not alias hidden states")
        if metadata_stream(hidden.device) != self._execution_stream:
            raise SessionError(
                "Memory layers must execute on the admitted forward stream"
            )
        output.zero_()
        with self.tracer.span(
            "memt.step.layer", layer=layer, tokens=len(hidden), status="running"
        ):
            self._run_prepared(layer, hidden, output, compute)
        self._layers.add(layer)
        return output

    def _run_prepared(self, layer, hidden, output, compute):
        if self.coordinated_batch and len(self.plan.samples) > 1:
            return self._run_coordinated_batch(layer, hidden, output, compute)
        if (
            self.padded_decode_query
            and self.slot_read
            and self.plan.samples
            and all(
                s.decode and s.request.operation == "query" for s in self.plan.samples
            )
        ):
            self._run_padded_query(layer, hidden, output, compute)
            return
        baseline_layout = not (self.metadata_cache or self.slot_read)
        for commit in (False, True):
            key = (commit, hidden.device, metadata_stream(hidden.device))
            if not self.metadata_cache or key not in self._prepared_groups:
                group = prepare_group(
                    self.plan,
                    self.worker_sessions,
                    hidden.device,
                    resolved_states=self._resolved_states,
                    commit=commit,
                    slot_read=self.slot_read,
                    contiguous_reads=not baseline_layout,
                )
                if self.metadata_cache:
                    self._prepared_groups[key] = group
            else:
                group = self._prepared_groups[key]
            if group is None:
                continue
            rows = (
                hidden[slice(*group.span)]
                if group.span is not None
                else hidden.index_select(0, group.indices)
            )
            if commit and len(set(group.write_slot_ids)) != len(group.write_slot_ids):
                raise SessionError("Each writer requires exclusive candidate pages")
            residual, final = self._execute_matrix(
                layer,
                compute,
                rows,
                group.slot_ids,
                group.lengths,
                group.write_slot_ids if commit else None,
            )
            if final is not None:
                raise RuntimeError("Matrix execution returned a dense final state")
            if (
                residual.shape != (group.token_count, output.shape[1])
                or residual.dtype != output.dtype
            ):
                raise RuntimeError("Packed memory output invariant violated")
            if group.span is not None:
                output[slice(*group.span)].copy_(residual)
            else:
                output.index_copy_(0, group.indices, residual)

    def _run_coordinated_batch(self, layer, hidden, output, compute):
        """Independent token spans and candidate transactions; one window at a time.

        All samples of this layer are ready. Default U3 rotation is retained.
        The U4 opt-in reobserves exact source PageVersions before each sample.
        Every eligible sample executes exactly once within the layer barrier.
        """
        samples = self.plan.samples
        shift = len(self._layers) % len(samples)
        ready = [
            sample
            for sample in samples[shift:] + samples[:shift]
            if sample.request.operation == "commit"
            or self.worker_sessions.memory_read[sample.request.session]
        ]
        # Bound extra live model projection operands. Outside this small
        # experimental envelope keep the established serial-sample path.
        if (
            self.coordinated_head_vabp
            and 1 < len(ready) <= 2
            and sum(s.stop - s.start for s in ready) <= 256
        ):
            self._run_joint_heads(layer, hidden, output, compute, ready)
            ready = []
        while ready:
            if self.coordinated_host_vabp:
                from memt_stack.inference.runtime.matrix.host_ready import (
                    choose_host_ready,
                )

                index, missing = choose_host_ready(
                    ready,
                    layer,
                    self._matrix_step,
                    self._resolved_states,
                )
                self.metrics.increment(
                    "memt_u4_host_selected_missing_bytes_total", value=missing
                )
                self.metrics.increment(
                    "memt_u4_host_candidate_observations_total", value=len(ready)
                )
                if index:
                    self.metrics.increment("memt_u4_host_reordered_samples_total")
                sample = ready.pop(index)
            else:
                sample = ready.pop(0)
            rid = sample.request.rid
            commit = sample.request.operation == "commit"
            binding = self._resolved_states[rid]
            rows = hidden[sample.start:sample.stop]
            cache = self._matrix_bridge.runtime.page_store.cache
            hits, misses = cache.hit_count, cache.miss_count
            result, final = self._execute_matrix(
                layer,
                compute,
                rows,
                (binding.slot_id,),
                (len(rows),),
                (binding.write_slot_id,) if commit else None,
                matrix_step=self._matrix_step.child(rid),
            )
            if (
                final is not None
                or result.shape != output[sample.start:sample.stop].shape
                or result.dtype != output.dtype
            ):
                raise RuntimeError("Coordinated sample output invariant violated")
            output[sample.start:sample.stop].copy_(result)
            self.metrics.increment("memt_coordinated_batch_samples_total")
            if self.coordinated_host_vabp:
                self.metrics.increment(
                    "memt_u4_host_cache_hits_total", value=cache.hit_count - hits
                )
                self.metrics.increment(
                    "memt_u4_host_cache_misses_total", value=cache.miss_count - misses
                )
        self.metrics.increment("memt_coordinated_batch_layers_total")
        self.metrics.increment(
            "memt_coordinated_batch_kind_total",
            commits=sum(s.request.operation == "commit" for s in samples),
            samples=len(samples),
        )

    def _run_joint_heads(self, layer, hidden, output, compute, samples):
        from memt_stack.inference.models.common.joint_heads import (
            PreparedSample,
            execute_group_heads,
            execute_ready_heads,
        )
        from memt_stack.inference.models.common.matrix_adapter import NativeRequest

        adapter = self.matrix_adapter(layer, compute)
        prepared = []
        try:
            for sample in samples:
                rid = sample.request.rid
                binding = self._resolved_states[rid]
                commit = sample.request.operation == "commit"
                rows = hidden[sample.start:sample.stop]
                child = self._matrix_step.child(rid)
                bindings = child.bindings(
                    (binding.slot_id,),
                    (binding.write_slot_id,) if commit else None,
                )
                prepared.append(
                    PreparedSample(
                        adapter,
                        bindings,
                        NativeRequest(rows, (len(rows),), commit),
                    )
                )
            grouped = execute_group_heads(
                prepared,
                ready_window=self.gmmr_ready_window,
                metrics=self.metrics,
            )
            if not grouped:
                execute_ready_heads(
                    prepared,
                    ready_window=self.gmmr_ready_window,
                    metrics=self.metrics,
                    pipeline_depth=self.coordinated_pipeline_depth,
                )
            for sample, item in zip(samples, prepared, strict=True):
                result = item.finish()
                destination = output[sample.start:sample.stop]
                if result.shape != destination.shape or result.dtype != destination.dtype:
                    raise RuntimeError("Joint Head residual invariant violated")
                destination.copy_(result)
                self.metrics.increment("memt_coordinated_batch_samples_total")
            self.metrics.increment("memt_u4_joint_head_layers_total")
        except BaseException:
            for item in prepared:
                item.bindings.fail()
            raise

    def _run_padded_query(self, layer, hidden, output, compute):
        """Keep the native decode row geometry in the compiled reference too."""
        key = (False, hidden.device, metadata_stream(hidden.device))
        if not self.metadata_cache or key not in self._prepared_groups:
            group = prepare_group(
                self.plan,
                self.worker_sessions,
                hidden.device,
                resolved_states=self._resolved_states,
                commit=False,
                slot_read=True,
            )
            if self.metadata_cache:
                self._prepared_groups[key] = group
        else:
            group = self._prepared_groups[key]
        if group is None:
            return
        ids = [-1] * len(hidden)
        live = iter(group.slot_ids)
        for sample in self.plan.samples:
            if self.worker_sessions.memory_read[sample.request.session]:
                ids[sample.start] = next(live)
        residual, final = self._execute_matrix(
            layer, compute, hidden, ids, (1,) * len(hidden)
        )
        if (
            final is not None
            or residual.shape != output.shape
            or residual.dtype != output.dtype
        ):
            raise RuntimeError("Matrix padded query invariant violated")
        mask = torch.tensor(ids, device=hidden.device)[:, None] >= 0
        output.copy_(torch.where(mask, residual, 0))
