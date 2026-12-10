# 矩阵执行：绑定模型适配器、运行 TILED/native/reference 路径。

"""Matrix execution path."""

import torch


class MatrixMixin:
    def matrix_adapter(self, layer, compute):
        from memt_stack.inference.models.common.matrix_adapter import (
            MemTMatrixAdapter,
        )
        from memt_stack.inference.runtime.matrix.contract import MemoryContract

        adapter = self._matrix_adapters.get(layer)
        if adapter is not None and adapter.block is not compute and adapter._parameters:
            raise RuntimeError("A live memory layer cannot change its bound model")
        if adapter is None or adapter.block is not compute:
            matrix_ids = {
                f"layer.{layer}.head.{head}"
                for head in range(self.pool.geometry.layer_shapes[layer][1])
            }
            contract = MemoryContract(
                tuple(
                    descriptor
                    for descriptor in self._matrix_contract.matrices
                    if descriptor.matrix_id in matrix_ids
                ),
                self._matrix_contract.compatibility,
            )
            adapter = MemTMatrixAdapter(
                self.pool,
                layer,
                compute,
                contract=contract,
                tiled_window_bytes=self._tiled_window_bytes,
            )
            self._matrix_adapters[layer] = adapter
        return adapter

    def _execute_matrix(
        self,
        layer,
        compute,
        rows,
        read_slots,
        lengths,
        write_slots=None,
        *,
        matrix_step=None,
    ):
        from memt_stack.inference.models.common.matrix_adapter import NativeRequest

        step = self._matrix_step if matrix_step is None else matrix_step
        adapter = self.matrix_adapter(layer, compute)
        if self.pool.host_backed:
            # Full packed projections/gates/output and per-head writer operands.
            # Check before projecting any payload; never materialize full state.
            workspace = (
                len(rows) * compute.num_heads * compute.head_dim * 32
                + 4 * self._tiled_window_bytes
            )
            pages = self._matrix_bridge.pages
            if workspace > pages.scratch_capacity:
                raise MemoryError(
                    "Packed projection and writer workspace exceed the HBM ticket"
                )
            pages.workspace_peak = max(getattr(pages, "workspace_peak", 0), workspace)
            self._matrix_ledger.record_scratch_peak(None, step.request_id, workspace)
        request = NativeRequest(rows, tuple(lengths), write_slots is not None)
        if adapter._tiled_enabled:
            context = adapter.project_context(rows, write_slots is not None, lengths)
            outputs, offset = [], 0
            for index, (read_id, length) in enumerate(
                zip(read_slots, lengths, strict=True)
            ):
                if read_id < 0:
                    outputs.append(rows.new_zeros((length, compute.value_dim)))
                else:
                    write_id = None if write_slots is None else write_slots[index]
                    item = NativeRequest(
                        rows[offset : offset + length],
                        (length,),
                        write_id is not None,
                        adapter.slice_context(context, offset, offset + length),
                    )
                    step.run_tiled(adapter, read_id, write_id, item)
                    outputs.append(adapter.take_tiled_output()[0])
                offset += length
            return torch.cat(outputs), None
        if self.pool.host_backed:
            raise ValueError(
                "Host-backed execution requires a TILED-capable model adapter"
            )
        bindings = step.bindings(read_slots, write_slots)
        self.last_gmmr_page_report = None
        if self.gmmr_native:
            result = adapter.execute_gmmr_native(
                bindings, request, pipeline=self.gmmr_pipeline,
                compute_envelope=self.gmmr_compute_envelope,
                live_schedule=self.matrix_memory_vabp,
                ready_window=self.gmmr_ready_window,
            )
            if step is not None:
                self.last_gmmr_page_report = step.last_page_report
                if (
                    self.coordinated_pipeline_depth >= 2
                    and step.last_page_report is not None
                    and step.last_page_report.depth == 2
                    and write_slots is not None
                ):
                    self.metrics.increment("memt_u4_pipeline_depth_two_layers_total")
            return result
        return adapter.execute(bindings, request)
