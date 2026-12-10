"""R2c: stage one native recurrent head in the existing MemoryStep."""

from memt_stack.inference.runtime.matrix.coverage import covers
from memt_stack.inference.runtime.matrix.matrix_memory_head_plan import build_head_commit_plan


class _RecurrentHeadPolicy:
    """Read source 1 (the pinned recurrent slot), never private staged state."""

    def __init__(self, plan):
        self.plan = plan

    def validate_output(self, descriptor):
        self.plan.policy.validate_output(descriptor)

    def read_regions(self, output):
        from memt_stack.matrix_memory.execution.page_output_plan import ReadRegion

        self.plan.policy.head_for(output)
        return (ReadRegion(1, output),)

    def workspace_bytes(self, output):
        return self.plan.policy.workspace_bytes(output)

    def consumers_of(self, version, bound):
        if version.page_key.object_id == self.plan.sources[0].handle.object_id:
            return (version.page_key.coordinate,)
        return ()


def build_native_group_admission(writer, coordinates):
    """Bind one layer's Head Pages to a group-stageable update admission.

    The transaction-wide CompletionReservation is created once at admission;
    repeated calls must stage disjoint layer subsets of that reservation.
    """
    from memt_stack.matrix_memory.adapters import BoundSource
    from memt_stack.matrix_memory.planning.update.update_admission import UpdateAdmission
    from memt_stack.matrix_memory.planning.update.update_compiler import (
        UpdateSpec,
        compile_snapshot_update,
    )

    step = writer.step
    backend = step.pool
    source = step._source
    snapshot = step._readers[source].snapshot
    plan = build_head_commit_plan(
        backend, source, snapshot, writer.target, writer.transaction,
        workspace_for_head=lambda mid, shape: 0,
    )
    spec = UpdateSpec(
        writer.transaction.descriptor,
        tuple(writer.transaction.descriptor.page_valid_region(q) for q in coordinates),
    )
    bound = compile_snapshot_update(
        spec, writer.transaction.handle, writer.transaction.base_snapshot,
    )
    admission = UpdateAdmission(
        bound, _RecurrentHeadPolicy(plan),
        (BoundSource(plan.sources[0].handle, plan.sources[0].snapshot),),
        tuple(coordinates),
    )
    return plan, admission


def stage_prepared_head(writer, matrix_id, prepared, *, stream=None, read_callback=None, launch_fn=None):
    """Write one head into its existing candidate, without committing the slot.

    The caller supplies already prepared, stream-ordered model operands.
    This primitive manages state input/output only. The rest of the model
    forward remains the caller's responsibility.

    ``launch_fn`` is the native kernel launcher; see ``stage_prepared_heads``.
    """
    from memt_stack.matrix_memory.execution.page_output_executor import execute_page_tile

    if launch_fn is None:
        raise TypeError(
            "launch_fn is required; pass matrix_memory_head_scan.launch_prepared_head "
            "from the models layer"
        )

    step = writer.step
    step._ensure_active()
    if writer.transaction._completion is not None:
        return stage_prepared_heads(
            writer, (matrix_id,),
            lambda index: prepared() if callable(prepared) else prepared,
            lambda index, state: read_callback(state) if read_callback is not None else None,
            stream=stream, launch_fn=launch_fn,
        )
    try:
        if step._writer is not writer:
            raise ValueError("Writer is not the active candidate")
        backend = step.pool
        region = backend.contract.descriptors[matrix_id].region
        if (
            not covers(writer.plan.writes, region)
            or not covers(step.access.writes, region)
            or not covers(step.access.reads, region)
        ):
            raise ValueError("Native head exceeds declared access")
        if any(r.matrix_id == matrix_id for r in writer.written):
            raise ValueError("Head already written in this step")
        head = backend._heads[matrix_id]
        source = step._source
        snapshot = step._readers[source].snapshot
        # The scan itself allocates no explicit global scratch tensor.
        # Prepared operands, Triton internal resources, residual and model
        # temporaries are NOT accounted for by this zero workspace value.
        plan = build_head_commit_plan(
            backend, source, snapshot, writer.target, writer.transaction,
            workspace_for_head=lambda mid, shape: 0,
        )
        coordinate = (head.start // (head.rows * head.columns),)
        def kernel(inputs, out, workspace, tile, active_stream):
            if len(inputs.pages) != 1 or workspace is not None:
                raise RuntimeError("Native head plan requires exactly one input Page")
            shape = (head.rows, head.columns)
            # inputs.pages[0] is already a borrowed read-only array (flat page
            # shape); reshape to the head's logical 2-D shape.
            source_view = inputs.pages[0].reshape(shape)
            if read_callback is not None:
                read_callback(source_view)
            # A deferred operand factory allows same-stream reuse of
            # query scratch after the last read, before the scan.
            operands = prepared() if callable(prepared) else prepared
            launch_fn(operands, source_view, out)
        tile = execute_page_tile(writer.transaction, plan, coordinate, kernel, stream=stream)
        writer.written.append(region)
        return tile
    except BaseException:
        step._failed = True
        raise



def stage_prepared_heads(
    writer, matrix_ids, prepare_head, read_head, *, stream=None,
    live_schedule=False, ready_window=8, scratch=None, launch_fn=None,
    authority=None, arena=None,
):
    """Stage one Layer's independent Head Pages inside the existing candidate.

    VABP may reorder only the supplied Layer coordinates. The callback index
    remains the original Head index, so residual assembly and model semantics
    do not depend on dispatch order. Publication remains the caller's commit.

    ``launch_fn`` is the native kernel launcher (e.g.
    ``matrix_memory_head_scan.launch_prepared_head``). The caller in the models layer
    supplies it so this runtime-layer module stays free of algorithm imports.
    """
    from memt_stack.matrix_memory.execution.page_output_pipeline import execute_page_output_pipeline

    if launch_fn is None:
        raise TypeError(
            "launch_fn is required; pass matrix_memory_head_scan.launch_prepared_head "
            "from the models layer"
        )

    if type(live_schedule) is not bool:
        raise TypeError("live_schedule must be boolean")
    if type(ready_window) is not int or ready_window <= 0:
        raise ValueError("ready_window must be a positive integer")
    step = writer.step
    step._ensure_active()
    try:
        if step._writer is not writer:
            raise ValueError("Writer is not the active candidate")
        if not callable(prepare_head) or not callable(read_head):
            raise TypeError("Expected native head callbacks")
        ids = tuple(matrix_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate head in native pipeline")
        backend = step.pool
        done = {region.matrix_id for region in writer.written}
        coordinates, regions, head_by_coordinate = [], [], {}
        for index, matrix_id in enumerate(ids):
            region = backend.contract.descriptors[matrix_id].region
            if (
                matrix_id in done
                or not covers(writer.plan.writes, region)
                or not covers(step.access.writes, region)
                or not covers(step.access.reads, region)
            ):
                raise ValueError("Native pipeline exceeds declared or unwritten coverage")
            head = backend._heads[matrix_id]
            coordinate = (head.start // (head.rows * head.columns),)
            coordinates.append(coordinate)
            regions.append(region)
            head_by_coordinate[coordinate] = (index, head)

        source = step._source
        snapshot = step._readers[source].snapshot
        plan = build_head_commit_plan(
            backend, source, snapshot, writer.target, writer.transaction,
            workspace_for_head=lambda mid, shape: 0,
        )

        def page_launch(index, source_view, output_view):
            """Read + scan one Head Page; the body a captured graph replays."""
            read_head(index, source_view)
            launch_fn(prepare_head(index), source_view, output_view)

        def kernel(inputs, out, workspace, tile, active_stream, scratch_scope=None):
            if len(inputs.pages) != 1 or workspace is not None:
                raise RuntimeError("Expected one immutable input head")
            index, head = head_by_coordinate[tile.coordinate]
            shape = (head.rows, head.columns)
            # inputs.pages[0] is already the borrowed read-only array view
            # (flat page shape from the residency record); reshape to the
            # head's logical 2-D shape for the kernel.
            src = inputs.pages[0].reshape(shape)
            if arena is not None:
                if scratch is not None or scratch_scope is not None:
                    raise RuntimeError(
                        "page graph capture cannot use per-flight scratch"
                    )
                arena.run_or_capture(
                    index, src, out.reshape(shape),
                    lambda s, d, index=index: page_launch(index, s, d),
                )
                return
            if scratch is None:
                if scratch_scope is not None:
                    raise RuntimeError("Unexpected TileScratch scope")
                read_head(index, src)
                operands = prepare_head(index)
            else:
                if scratch_scope is None:
                    raise RuntimeError("TileScratch scope was not supplied by the pipeline")
                # Query/cast operands are live during phase 1; scan operands
                # occupy phase 2. Each in-flight Head owns a distinct arena.
                scratch_scope.advance(1)
                read_head(index, src, scratch_scope)
                scratch_scope.advance(2)
                operands = prepare_head(index, scratch_scope)
            # out is the borrowed writable output view (flat page shape);
            # reshape to the head's logical 2-D shape for the kernel.
            launch_fn(operands, src, out.reshape(shape))

        if arena is not None:
            # 深队列/批量提交按坐标直接取（索引, 页启动闭包），与 joint 路径一致。
            from functools import partial

            kernel.graph_pages = {
                tuple(coordinate): (index, partial(page_launch, index))
                for coordinate, (index, _) in head_by_coordinate.items()
            }

        protected = writer.transaction._completion is not None
        # 非 joint 单 lane 的整层深队列：复用 GrantGroup（单 op）与
        # NativeGroupExecutor 的窗口调度；要求传输图、批量提交和 >2 窗口。
        # 条件不满足时保持既有双槽/逐页路径，默认开关全关，并记录回退原因。
        if arena is not None:
            from memt_stack.matrix_memory.planning.batch.page_graph_arena import (
                page_graph_batch_enabled,
                page_graph_transport_enabled,
                page_graph_window_slots,
                page_prefetch_enabled,
                record_page_graph_fallback,
            )

            if not protected:
                reason = "transaction is not protected"
            elif authority is not None:
                reason = "caller-supplied authority"
            elif step.native_dispatch is None:
                reason = "no coordinated native dispatch"
            elif not backend.runtime.device_pool.device.startswith("cuda"):
                reason = "device is not CUDA"
            elif backend.runtime.retain_backed_outputs:
                reason = "retained COT outputs"
            elif scratch is not None:
                reason = "per-flight TileScratch"
            elif not page_graph_batch_enabled():
                reason = "page graph batch switch off"
            elif not page_graph_transport_enabled():
                reason = "page graph transport switch off"
            elif page_graph_window_slots() <= 2:
                reason = "window slots <= 2"
            elif page_prefetch_enabled():
                reason = "page prefetch mode"
            else:
                reason = None
            if reason is None:
                from memt_stack.inference.runtime.matrix.native_group_executor import (
                    NativeGroupUpdate,
                    stage_native_group,
                )

                group_plan, admission = build_native_group_admission(
                    writer, coordinates,
                )
                operation = step.native_dispatch.group_operation(
                    writer, group_plan, coordinates, 0,
                )
                group = step.native_dispatch.coordinator.choose_group((operation,))
                if group is None:
                    reason = "coordinator did not grant a group"
                else:
                    lane_authority = step.native_dispatch.group_authority(
                        operation, group,
                    )
                    report = stage_native_group(
                        group,
                        (NativeGroupUpdate(
                            lane_authority, writer.transaction, admission, kernel,
                            source_snapshot=snapshot, arena=arena,
                        ),),
                        schedule="fifo", ready_window=ready_window,
                    )
                    if sum(report.pages) != len(coordinates):
                        raise RuntimeError("native group staging incomplete")
                    writer.written.extend(regions)
                    return report
            step.page_graph_deep_fallback = reason
            record_page_graph_fallback(
                backend.runtime, "page_graph_deep_fallback", reason,
            )
        if step.native_dispatch is not None:
            if authority is not None or not protected:
                raise ValueError("coordinated native dispatch cannot bypass transaction authorization")
            authority = step.native_dispatch.authorize_update(writer, plan, coordinates)
        if authority is not None:
            if not protected:
                raise ValueError("coordinated native execution requires a transaction envelope")
            authority.validate_source(writer.transaction, snapshot, coordinates)
        if protected and (scratch is not None or (
            backend.runtime.retain_backed_outputs and not getattr(authority, "retain_output", False)
            and backend.runtime.device_residency._residency_authority is not None
        )):
            raise ValueError("protected native execution requires accounted output retention")
        if live_schedule or protected:
            # Preserve the existing MemoryStep transaction and layer barrier.
            # Source zero is the target transaction base; source one is the
            # pinned MemT recurrent source (possibly a different slot).
            from memt_stack.matrix_memory.adapters import (
                BoundSource,
                UpdateExecutionOptions,
                UpdateSpec,
            )

            spec = UpdateSpec(
                writer.transaction.descriptor,
                tuple(writer.transaction.descriptor.page_valid_region(q)
                      for q in coordinates),
            )

            def update_kernel(inputs, out, workspace, tile, active_stream, transition, *scope):
                return kernel(inputs, out, workspace, tile, active_stream, *scope)

            report = writer.transaction.stage_update(
                spec, _RecurrentHeadPolicy(plan), update_kernel,
                sources=(BoundSource(plan.sources[0].handle, snapshot),),
                coordinates=coordinates,
                options=UpdateExecutionOptions(
                    schedule=("fifo" if protected else "ve-vabp"),
                    pipeline_depth=(getattr(authority, "pipeline_depth", 1) if protected else 2),
                    ready_window=ready_window, scratch=scratch,
                    protected_window=protected, window_authority=authority,
                ),
                stream=stream,
            )
        else:
            report = execute_page_output_pipeline(
                writer.transaction, plan, kernel, coordinates=coordinates,
                stream=stream, scratch=scratch,
            )
        # Record coverage only once all staged heads are drained. A failed
        # call poisons the transaction even if some earlier heads were staged.
        writer.written.extend(regions)
        return report
    except BaseException:
        step._failed = True
        if authority is not None:
            authority.abort()
        raise
