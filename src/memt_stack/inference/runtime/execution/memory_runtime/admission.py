# 前向准入：校验预置绑定、获取驻留租约并构建矩阵步骤。

"""Per-forward admission and plan construction."""

from copy import copy

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.execution.memory_runtime.stream import metadata_stream
from memt_stack.inference.runtime.rank.forward import admission_signature
from memt_stack.inference.runtime.residency.types import ResidencyRequest
from memt_stack.inference.runtime.session.plan import StepPlan
from memt_stack.inference.runtime.session.prepared import ResolvedStateBinding
from memt_stack.inference.runtime.state.registry import state_locked


class AdmissionMixin:
    @state_locked
    def begin(self, forward_batch, *, graph=False) -> StepPlan:
        self.ranks.ensure_ready("admission")
        previous = self.plan
        try:
            with self.tracer.span(
                "memt.step.begin",
                rids=len(forward_batch.rids or ()),
                graph=graph,
                status="admitting",
            ):
                return self.ranks.run(
                    "admission",
                    lambda: self._begin_local(forward_batch, graph),
                    signature=lambda plan: admission_signature(self, plan, graph),
                )
        except BaseException:
            if not self.external_storage and previous is None and self.plan is not None:
                for op in self._write_operations.values():
                    self.worker_sessions.states.cancel_write(op.handle, op)
                if self._residency_lease is not None:
                    self.residency.cancel(self._residency_lease)
                self._clear_step()
            raise

    def _retire_prepared_matrix_step(self, rid):
        child = self._prepared_matrix_steps.get(rid)
        if child is not None:
            child.close()
            del self._prepared_matrix_steps[rid]

    @state_locked
    def prepare_coordinated_request(self, rid):
        """Reserve the real private SSD output before forwarding to SGLang.

        The queued child holds its own snapshot and CompletionReservation.
        No GPU window is allocated here. Ownership moves to the forward step
        exactly once, or is retired by the normal WorkerSessions fence.
        """
        if not self.coordinated_native:
            return
        from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan
        from memt_stack.matrix_memory.errors import ResourceBudgetExceeded

        sessions = self.worker_sessions
        registry = sessions.states
        prepared = sessions.requests[rid]
        if prepared.complete or rid in self._prepared_matrix_steps:
            return
        try:
            if self.plan is not None:
                raise SessionError("Cannot prepare coordinated state during a forward")
            c = self.backing_coordinator
            if c.frozen or c.physical.frozen or c.snapshot()["state"] != "idle":
                raise SessionError("Coordinated native worker requires recovery")
            if prepared.request.operation != "commit":
                registry.materialize(prepared.state_handle)
                return
            source = sessions.commit_source(rid)
            registry.materialize(source)
            registry.materialize_destination(prepared.state_handle)
            src = registry.inspect(source)
            dst = registry.inspect(prepared.state_handle)
            regions = tuple(d.region for d in self._matrix_contract.matrices)
            child = self._matrix_bridge.step(AccessPlan(regions, regions), request_id=rid)
            self._prepared_matrix_steps[rid] = child
            child.add_writer(
                src.external_slot.slot_id,
                dst.external_slot.slot_id,
                UpdatePlan(regions),
                consumer=self._matrix_contract.compatibility,
                tenant_id=src.tenant_id,
            )
            child._writer.reserve_native_update()
        except BaseException as error:
            try:
                sessions.fence(prepared.request.session, rid)
            except BaseException as cleanup:
                raise OSError(
                    "Prepared state cleanup remains owned; recover session"
                ) from cleanup
            if isinstance(error, (ResourceBudgetExceeded, CapacityError)):
                self.metrics.increment("memt_coordinated_preflight_rejected_total")
                raise CapacityError(
                    "Coordinated state capacity exhausted; abort and retry the request"
                ) from error
            raise

    def _take_prepared_matrix_step(self, rid, access):
        child = self._prepared_matrix_steps.get(rid)
        if child is None:
            return self._matrix_bridge.step(access, request_id=rid)
        if child.access != access:
            raise SessionError("Prepared matrix access changed before forward")
        return self._prepared_matrix_steps.pop(rid)

    def _begin_local(self, forward_batch, graph) -> StepPlan:
        if self.plan is not None:
            raise SessionError("Previous step has not finished")
        batch = copy(forward_batch)
        batch.rids = [
            rid
            if rid in self.worker_sessions.requests
            and not self.worker_sessions.requests[rid].complete
            else "retired"
            for rid in (forward_batch.rids or [])
        ]
        plan = StepPlan.from_batch(batch)
        if self.gmmr_native and len(plan.samples) > 1 and not self.coordinated_batch:
            raise ValueError("Native GMMR R2c supports one memory sample per forward")
        if self.coordinated_native and plan.samples:
            c = self.backing_coordinator
            if c.frozen or c.physical.frozen or c.snapshot()["state"] != "idle":
                raise SessionError("Coordinated native worker requires recovery")
            rt = self._matrix_bridge.runtime
            authority = rt.device_residency._residency_authority
            if authority is not None:
                authority.assert_tracked()
            elif rt.device_pool.stats().allocated_bytes:
                raise SessionError("Untracked native DevicePool allocation")
        if self.external_storage:
            if graph:
                raise ValueError("GMMR reference mode does not support graph capture")
            if (
                not self.coordinated_batch
                and sum(s.request.operation == "commit" for s in plan.samples) > 1
            ):
                raise ValueError("GMMR reference mode supports one commit per forward")
        if self.pool.host_backed and plan.token_count > getattr(
            self.pool, "matrix_max_tokens", 256
        ):
            raise ValueError(
                "Streaming request exceeds its declared token workspace limit"
            )
        # Validate every prepared binding before any admission or metadata change.
        for sample in plan.samples:
            request = self.worker_sessions.requests[sample.request.rid]
            self.worker_sessions.require(sample.request.session)
            self.worker_sessions.validate_incarnation(
                sample.request.session, request.incarnation
            )
            commit = sample.request.operation == "commit"
            expected = (
                self.worker_sessions.transactions[sample.request.session].candidate
                if commit
                else self.worker_sessions.sessions[sample.request.session]
            )
            if request.state_handle != expected:
                raise SessionError("Prepared request has a stale state binding")
            if commit:
                self.worker_sessions.validate_advance(
                    sample.request.rid, sample.stop - sample.start
                )
        requests = tuple(
            admission
            for sample in plan.samples
            for admission in self._admission_requests(sample)
        )
        lease = self.residency.acquire(requests, graph=graph) if requests else None
        resolved = {}
        writes = {}
        matrix_step = None
        try:
            bindings = (
                {} if lease is None else {state.handle: state for state in lease.states}
            )
            for sample in plan.samples:
                request = self.worker_sessions.requests[sample.request.rid]
                if sample.request.operation == "commit":
                    source = bindings[
                        self.worker_sessions.commit_source(sample.request.rid)
                    ]
                    target = bindings[request.state_handle]
                    resolved[sample.request.rid] = ResolvedStateBinding(
                        source.handle,
                        source.physical.slot_id,
                        source.physical.generation,
                        source.content_version,
                        request.state_handle,
                        target.physical.slot_id,
                        target.physical.generation,
                    )
                else:
                    state = bindings[request.state_handle]
                    resolved[sample.request.rid] = ResolvedStateBinding(
                        state.handle,
                        state.physical.slot_id,
                        state.physical.generation,
                        state.content_version,
                    )
            for sample in plan.samples:
                if sample.request.operation == "commit":
                    handle = resolved[sample.request.rid].write_handle
                    writes[sample.request.rid] = (
                        self.worker_sessions.states.begin_write(
                            handle, owner=lease.owner
                        )
                    )
            if plan.samples:
                from memt_stack.inference.runtime.matrix.plans import AccessPlan, UpdatePlan

                regions = tuple(
                    descriptor.region for descriptor in self._matrix_contract.matrices
                )
                commits = any(
                    sample.request.operation == "commit" for sample in plan.samples
                )
                access = AccessPlan(regions, regions if commits else ())
                update = UpdatePlan(regions) if commits else None
                batch_request_id = (
                    ",".join(sample.request.rid for sample in plan.samples) or None
                )
                if self.coordinated_batch and len(plan.samples) > 1:
                    from memt_stack.inference.runtime.matrix.coordinated_batch import (
                        CoordinatedBatch,
                    )
                    from memt_stack.inference.runtime.matrix.native_dispatch import (
                        NativeDispatch,
                    )

                    # Retain the batch owner before any child setup may fail.
                    matrix_step = CoordinatedBatch()

                    for sample in plan.samples:
                        rid = sample.request.rid
                        binding = resolved[rid]
                        commit = sample.request.operation == "commit"
                        tenant = self.worker_sessions.states.inspect(
                            binding.handle
                        ).tenant_id
                        child = self._take_prepared_matrix_step(
                            rid,
                            AccessPlan(regions, regions if commit else ()),
                        )
                        matrix_step.add(rid, child)
                        if commit:
                            child.add_writer(
                                binding.slot_id,
                                binding.write_slot_id,
                                UpdatePlan(regions),
                                consumer=self._matrix_contract.compatibility,
                                tenant_id=tenant,
                            )
                        else:
                            child.add_reader(
                                binding.slot_id,
                                consumer=self._matrix_contract.compatibility,
                                tenant_id=tenant,
                            )
                        child.native_dispatch = NativeDispatch(
                            self.backing_coordinator,
                            child,
                            sample.request,
                            self.worker_sessions.requests[rid],
                            binding,
                            self.worker_sessions,
                            write_operation=writes.get(rid),
                            pipeline_depth=self.coordinated_pipeline_depth,
                            retain_output=self.coordinated_cot,
                        )
                        if commit and child._writer.transaction._completion is None:
                            child._writer.reserve_native_update()
                else:
                    if self.coordinated_native and len(plan.samples) == 1:
                        matrix_step = self._take_prepared_matrix_step(
                            batch_request_id, access
                        )
                    else:
                        matrix_step = self._matrix_bridge.step(
                            access, request_id=batch_request_id
                        )
                    for sample in plan.samples:
                        binding = resolved[sample.request.rid]
                        if self.external_storage:
                            tenant_id = self.worker_sessions.states.inspect(
                                binding.handle
                            ).tenant_id
                        else:
                            tenant_id = (
                                None
                                if self.tenancy is None
                                else self.tenancy.tenant_for_session(
                                    sample.request.session
                                )
                            )
                        if sample.request.operation == "commit":
                            matrix_step.add_writer(
                                binding.slot_id,
                                binding.write_slot_id,
                                update,
                                consumer=self._matrix_contract.compatibility,
                                tenant_id=tenant_id,
                            )
                        else:
                            matrix_step.add_reader(
                                binding.slot_id,
                                consumer=self._matrix_contract.compatibility,
                                tenant_id=tenant_id,
                            )
                    if self.coordinated_native:
                        from memt_stack.inference.runtime.matrix.native_dispatch import (
                            NativeDispatch,
                        )

                        sample = plan.samples[0]
                        binding = resolved[sample.request.rid]
                        prepared = self.worker_sessions.requests[sample.request.rid]
                        matrix_step.native_dispatch = NativeDispatch(
                            self.backing_coordinator,
                            matrix_step,
                            sample.request,
                            prepared,
                            binding,
                            self.worker_sessions,
                            write_operation=writes.get(sample.request.rid),
                            pipeline_depth=self.coordinated_pipeline_depth,
                            retain_output=self.coordinated_cot,
                        )
                        if (
                            matrix_step._writer is not None
                            and matrix_step._writer.transaction._completion is None
                        ):
                            matrix_step._writer.reserve_native_update()
        except BaseException as error:
            # No model layer has started, so cancellation can preserve contents.
            if self.external_storage:
                # Retain all owners until the ordinary cleanup path succeeds.
                self._matrix_step = matrix_step
                self._residency_lease = lease
                self._write_operations = writes
                self.plan = plan
                self._external_cleanup_pending = True
                self._external_cleanup_cancel = True
                self._external_completion = None
                try:
                    self._cleanup_external(cancel=True)
                except BaseException as cleanup:
                    error.add_note(f"External admission cleanup remains owned: {cleanup}")
                raise
            if matrix_step is not None:
                matrix_step.close()
            for operation in writes.values():
                self.worker_sessions.states.cancel_write(operation.handle, operation)
            if lease is not None:
                self.residency.cancel(lease)
            raise
        # Only publish a step once every handle has successfully resolved.
        self._resolved_states = resolved
        self._write_operations = writes
        self._matrix_step = matrix_step
        self._residency_lease = lease
        self.plan = plan
        self._execution_stream = metadata_stream(
            next(iter(self.pool.storage.values())).device
        )
        self.metrics.increment(
            "memt_forward_total",
            commits=sum(
                sample.request.operation == "commit" for sample in plan.samples
            ),
        )
        self.metrics.increment("memt_forward_tokens_total", plan.token_count)
        return plan

    def _admission_requests(self, sample):
        """Admit the readable source plus, for commits, the write destination."""
        request = self.worker_sessions.requests[sample.request.rid]
        if request.request.operation != "commit":
            return (ResidencyRequest(request.state_handle),)
        source = self.worker_sessions.commit_source(sample.request.rid)
        if source == request.state_handle:
            return (ResidencyRequest(request.state_handle, True),)
        return (ResidencyRequest(source), ResidencyRequest(request.state_handle, True))
