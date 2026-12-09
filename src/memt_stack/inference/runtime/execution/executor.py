# 在一次模型前向中按会话分组运行各层的记忆读写，将增量填回原 token 行，并更新提交进度。

"""Eager baseline: execute independent samples with one shared step lifecycle."""

import os
from contextlib import nullcontext
from copy import copy

import torch

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.features import enabled
from memt_stack.inference.runtime.metrics import RuntimeMetrics
from memt_stack.inference.runtime.rank.agreement import RankAgreement
from memt_stack.inference.runtime.rank.forward import abort_failed_commits, admission_signature
from memt_stack.inference.runtime.residency.events import record_completion
from memt_stack.inference.runtime.residency.manager import MemoryResidencyManager
from memt_stack.inference.runtime.residency.types import ResidencyRequest
from memt_stack.inference.runtime.session.plan import StepPlan
from memt_stack.inference.runtime.session.prepared import ResolvedStateBinding, prepare_group
from memt_stack.inference.runtime.session.worker_sessions import WorkerSessions
from memt_stack.inference.runtime.state.paged import PagedStatePool
from memt_stack.inference.runtime.state.registry import state_locked
from memt_stack.inference.runtime.tracing import RuntimeTracer


def _metadata_stream(device):
    """Partition every device metadata buffer by its actual creation stream."""
    return torch.cuda.current_stream(device) if device.type == "cuda" else None


class MemoryRuntime:
    def __init__(
        self,
        pool: PagedStatePool,
        *,
        host_pool=None,
        transfer_engine=None,
        ranks=None,
        metrics=None,
        tracer=None,
        tenancy=None,
        gmmr_runtime=None,
        gmmr_page_bytes=1 << 20,
        gmmr_native=False,
        gmmr_pipeline=False,
        gmmr_retain_backed_outputs=False,
        gmmr_compute_envelope=None,
        matrix_memory_vabp=False,
        gmmr_ready_window=8,
        backing_coordinator=None,
        tenant_resolver=None,
        coordinated_batch=False,
        coordinated_host_vabp=False,
        coordinated_resident_query=False,
        coordinated_head_vabp=False,
        coordinated_pipeline_depth=1,
        coordinated_cot=False,
    ):
        self.pool = pool
        if not isinstance(pool, PagedStatePool):
            raise TypeError("MemoryRuntime requires a paged state backend")
        self.external_storage = getattr(pool, "external_storage", False)
        if type(gmmr_native) is not bool:
            raise TypeError("gmmr_native must be boolean")
        if gmmr_native and not self.external_storage:
            raise ValueError("Native GMMR execution requires external storage")
        if type(gmmr_pipeline) is not bool or (gmmr_pipeline and not gmmr_native):
            raise ValueError("GMMR pipeline requires explicit native execution")
        if type(gmmr_retain_backed_outputs) is not bool:
            raise TypeError("gmmr_retain_backed_outputs must be boolean")
        if gmmr_retain_backed_outputs and not (gmmr_native and gmmr_pipeline):
            raise ValueError(
                "GMMR backed-output retention requires native GMMR and the two-slot pipeline"
            )
        self.gmmr_native = gmmr_native
        self.gmmr_pipeline = gmmr_pipeline
        self.gmmr_retain_backed_outputs = gmmr_retain_backed_outputs
        if type(matrix_memory_vabp) is not bool:
            raise TypeError("matrix_memory_vabp must be boolean")
        if type(gmmr_ready_window) is not int or gmmr_ready_window <= 0:
            raise ValueError("gmmr_ready_window must be a positive integer")
        if matrix_memory_vabp and not (gmmr_native and gmmr_pipeline):
            raise ValueError("GMMR VABP requires native GMMR execution and the two-slot pipeline")
        if gmmr_retain_backed_outputs and not matrix_memory_vabp:
            raise ValueError(
                "GMMR backed-output retention requires VABP live Page execution"
            )
        if matrix_memory_vabp:
            try:
                from memt_stack.matrix_memory.planning.live_pages import (  # noqa: F401
                    execute_live_page_pipeline,
                )
            except ImportError as exc:
                raise RuntimeError("GMMR R4 requires the R3 live Page pipeline API") from exc
        self.matrix_memory_vabp = matrix_memory_vabp
        self.gmmr_ready_window = gmmr_ready_window
        self.last_gmmr_page_report = None
        if gmmr_compute_envelope is not None:
            from memt_stack.matrix_memory.execution.compute_scope import ExternalCudaEnvelope

            if not gmmr_native or not isinstance(gmmr_compute_envelope, ExternalCudaEnvelope):
                raise ValueError("Managed compute requires native GMMR and an ExternalCudaEnvelope")
        self.gmmr_compute_envelope = gmmr_compute_envelope
        if self.external_storage != (gmmr_runtime is not None):
            raise ValueError("External storage requires an explicit GMMR Runtime")
        if self.external_storage and any(
            value is not None for value in (host_pool, transfer_engine, tenancy)
        ):
            raise ValueError("GMMR reference mode owns storage; no native migration or tenancy")
        if (backing_coordinator is None) != (tenant_resolver is None):
            raise ValueError("Backing coordinator and trusted tenant resolver must be supplied together")
        if backing_coordinator is not None:
            from memt_stack.inference.runtime.state_coordination import StateCoordinator

            if not self.external_storage or not isinstance(backing_coordinator, StateCoordinator):
                raise ValueError("Backing coordinator requires external matrix storage")
            if not callable(tenant_resolver):
                raise TypeError("tenant_resolver must be a trusted worker callable")
            if gmmr_native and (
                gmmr_pipeline or matrix_memory_vabp or gmmr_retain_backed_outputs
                or gmmr_compute_envelope is not None
            ):
                raise ValueError("Coordinated native dispatch requires the exclusive serial state window")
            if pool.matrix_delegate is not None or pool._slots._allocated:
                raise ValueError("Backing coordination must precede slot allocation")
        self.backing_coordinator = backing_coordinator
        self._owned_matrix_runtime = None
        self._owned_matrix_closed = False
        self.coordinated_native = backing_coordinator is not None and gmmr_native
        if type(coordinated_batch) is not bool or (coordinated_batch and not self.coordinated_native):
            raise ValueError("Coordinated batch requires coordinated native execution")
        self.coordinated_batch = coordinated_batch
        if type(coordinated_host_vabp) is not bool or (coordinated_host_vabp and not coordinated_batch):
            raise ValueError("Host VABP requires coordinated batch execution")
        self.coordinated_host_vabp = coordinated_host_vabp
        if type(coordinated_resident_query) is not bool or (
            coordinated_resident_query and not self.coordinated_native
        ):
            raise ValueError("Resident query requires coordinated native execution")
        self.coordinated_resident_query = coordinated_resident_query
        if type(coordinated_head_vabp) is not bool or (
            coordinated_head_vabp and not (coordinated_batch and coordinated_resident_query)
        ):
            raise ValueError("Head VABP requires coordinated batch and resident execution")
        self.coordinated_head_vabp = coordinated_head_vabp
        if (type(coordinated_pipeline_depth) is not int or coordinated_pipeline_depth not in (1, 2)
                or (coordinated_pipeline_depth == 2 and not self.coordinated_native)):
            raise ValueError("Coordinated pipeline requires native execution and depth 1 or 2")
        self.coordinated_pipeline_depth = coordinated_pipeline_depth
        if type(coordinated_cot) is not bool or (coordinated_cot and not coordinated_resident_query):
            raise ValueError("Coordinated COT requires accounted resident execution")
        self.coordinated_cot = coordinated_cot
        self.host_pool = host_pool
        # Optional per-tenant admission gate; ``None`` keeps single-tenant mode.
        self.tenancy = tenancy
        self.metrics = metrics or RuntimeMetrics()
        self.tracer = tracer or RuntimeTracer()
        self.ranks = ranks if ranks is not None else RankAgreement()
        if self.external_storage and (
            self.ranks.size != 1
            or enabled("MEMORY_DECODE_GRAPH")
            or int(os.environ.get("MEMT_TILED_WINDOW_BYTES", "0") or 0)
        ):
            raise ValueError("GMMR reference mode requires single rank, eager, non-TILED execution")
        self._external_cleanup_pending = False
        self._external_cleanup_cancel = False
        self._external_completion = None
        self.plan: StepPlan | None = None
        self._layers: set[int] = set()
        self.worker_sessions = WorkerSessions(
            pool, host_pool=host_pool, metrics=self.metrics, tracer=self.tracer,
            tenant_resolver=tenant_resolver,
        )
        self._state_lock = self.worker_sessions._state_lock
        self._execution_stream = None
        if self.external_storage:
            from memt_stack.inference.runtime.residency.external import ExternalStateAdmission

            self.residency = ExternalStateAdmission(self.worker_sessions.states)
        else:
            self.residency = MemoryResidencyManager(
                self.worker_sessions.states,
                host_pool=host_pool,
                transfer_engine=transfer_engine,
                metrics=self.metrics,
                tracer=self.tracer,
            )
        self._residency_lease = None
        self.kv_sessions = set()
        self.metadata_cache = enabled("METADATA_CACHE")
        self.slot_read = enabled("SLOT_READ")
        self.padded_decode_query = enabled("PADDED_DECODE_QUERY") and not self.gmmr_native
        self._prepared_groups = {}
        self._resolved_states: dict[str, ResolvedStateBinding] = {}
        self._write_operations = {}
        self._matrix_adapters = {}
        # Opt-in TILED head-subset streaming window budget (bytes). 0 disables
        # it and keeps the FULL_WORKING_SET path byte-for-byte unchanged.
        self._tiled_window_bytes = int(
            os.environ.get("MEMT_TILED_WINDOW_BYTES", "0") or 0
        )
        if pool.host_backed:
            self._tiled_window_bytes = pool.matrix_window_bytes
            if enabled("MEMORY_DECODE_GRAPH"):
                raise ValueError(
                    "Streaming Host pages use eager Memory; TILED graph capture is unsupported"
                )
        self._matrix_bridge = None
        self._matrix_contract = None
        self._matrix_step = None
        self._prepared_matrix_steps = {}
        if self.coordinated_native:
            self.worker_sessions.retire_prepared = self._retire_prepared_matrix_step
        self._matrix_ledger = None
        from memt_stack.inference.runtime.matrix.compatibility import (
            CompatibilityDescriptor,
        )
        from memt_stack.inference.runtime.matrix.contract import MemoryContract
        from memt_stack.inference.runtime.matrix.descriptor import MatrixDescriptor
        from memt_stack.inference.runtime.matrix.ledger import Ledger
        from memt_stack.inference.runtime.matrix.pool import MatrixPoolBridge

        self._matrix_ledger = Ledger()
        descriptors = []
        groups = {}
        for layer, shape in pool.geometry.layer_shapes.items():
            _, width, rows, columns = shape
            groups[layer] = tuple(f"layer.{layer}.head.{head}" for head in range(width))
            descriptors.extend(
                MatrixDescriptor(matrix_id, (rows, columns), (rows, columns))
                for matrix_id in groups[layer]
            )
        self._matrix_contract = MemoryContract(
            tuple(descriptors),
            CompatibilityDescriptor(
                "MemT",
                "native-matrix-fp32-v1",
                "native-packed-memory-v1",
                (("memory_runtime", "native-page-contract-v1"),),
            ),
        )
        if self.external_storage:
            from memt_stack.inference.runtime.matrix.matrix_memory_backend import (
                GMMRMemoryStatePool,
            )

            self._matrix_bridge = GMMRMemoryStatePool(
                gmmr_runtime, self._matrix_contract, groups,
                page_bytes=gmmr_page_bytes,
            )
            if self.gmmr_native:
                from memt_stack.inference.runtime.matrix.matrix_memory_head_plan import (
                    HeadPagePolicy,
                )

                if (
                    gmmr_runtime.device_pool is None
                    or not gmmr_runtime.device_pool.device.startswith("cuda")
                    or torch.device(gmmr_runtime.device_pool.device) != torch.device(pool.device)
                ):
                    raise ValueError("Native GMMR requires a managed CUDA pool on the compute device")
                HeadPagePolicy(self._matrix_bridge, lambda mid, shape: 0)
            if self.gmmr_retain_backed_outputs and not hasattr(
                gmmr_runtime, "retain_backed_outputs"
            ):
                raise RuntimeError(
                    "Backed-output retention requires GMMR R7.5 Candidate Adoption"
                )
            if hasattr(gmmr_runtime, "retain_backed_outputs"):
                # This GMMR Runtime is dedicated to the attached external
                # backend. MemoryRuntime's explicit option is authoritative;
                # the default therefore cannot inherit a stale opt-in flag.
                gmmr_runtime.retain_backed_outputs = self.gmmr_retain_backed_outputs or self.coordinated_cot
            if backing_coordinator is not None:
                caps = {
                    "host": gmmr_runtime.page_store.cache.capacity_bytes,
                    "ssd": gmmr_runtime.budget.storage_bytes,
                }
                if backing_coordinator.physical.budgets.get("hbm") != gmmr_runtime.device_pool.capacity_bytes:
                    raise ValueError("Coordinator HBM capacity differs from actual DevicePool")
                gmmr_runtime.configure_backing_tenants(
                    {tenant: caps for tenant in backing_coordinator.physical.tenants},
                    authority=backing_coordinator.physical,
                )
                if self.coordinated_resident_query:
                    from memt_stack.inference.runtime.matrix.residency_authority import (
                        ResidencyAuthority,
                    )

                    gmmr_runtime.device_residency.configure_residency_authority(
                        ResidencyAuthority(gmmr_runtime, backing_coordinator)
                    )
            self._matrix_ledger = None
            pool.install_external_backend(self._matrix_bridge)
            return
        self._matrix_bridge = MatrixPoolBridge(
            pool,
            self._matrix_contract,
            groups,
            ledger=self._matrix_ledger,
            # TILED windows read stage tiles through the shared scratch pool;
            # size it to the configured window budget (0 when TILED is off).
            scratch_bytes=(
                pool.matrix_hbm_bytes - pool.nbytes
                if pool.host_backed
                else self._tiled_window_bytes * 8
            ),
            tenancy=self.tenancy,
        )
        pool.install_matrix_delegate(self._matrix_bridge)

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
                src.external_slot.slot_id, dst.external_slot.slot_id, UpdatePlan(regions),
                consumer=self._matrix_contract.compatibility, tenant_id=src.tenant_id,
            )
            child._writer.reserve_native_update()
        except BaseException as error:
            try:
                sessions.fence(prepared.request.session, rid)
            except BaseException as cleanup:
                raise OSError("Prepared state cleanup remains owned; recover session") from cleanup
            if isinstance(error, (ResourceBudgetExceeded, CapacityError)):
                self.metrics.increment("memt_coordinated_preflight_rejected_total")
                raise CapacityError("Coordinated state capacity exhausted; abort and retry the request") from error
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
            if not self.coordinated_batch and sum(s.request.operation == "commit" for s in plan.samples) > 1:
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

                    # Retain the batch owner before any child setup may fail.
                    matrix_step = CoordinatedBatch()
                    from memt_stack.inference.runtime.matrix.native_dispatch import (
                        NativeDispatch,
                    )

                    for sample in plan.samples:
                        rid = sample.request.rid
                        binding = resolved[rid]
                        commit = sample.request.operation == "commit"
                        tenant = self.worker_sessions.states.inspect(binding.handle).tenant_id
                        child = self._take_prepared_matrix_step(
                            rid, AccessPlan(regions, regions if commit else ()),
                        )
                        matrix_step.add(rid, child)
                        if commit:
                            child.add_writer(
                                binding.slot_id, binding.write_slot_id, UpdatePlan(regions),
                                consumer=self._matrix_contract.compatibility, tenant_id=tenant,
                            )
                        else:
                            child.add_reader(
                                binding.slot_id, consumer=self._matrix_contract.compatibility,
                                tenant_id=tenant,
                            )
                        child.native_dispatch = NativeDispatch(
                            self.backing_coordinator, child, sample.request,
                            self.worker_sessions.requests[rid], binding, self.worker_sessions,
                            write_operation=writes.get(rid),
                            pipeline_depth=self.coordinated_pipeline_depth,
                            retain_output=self.coordinated_cot,
                        )
                        if commit and child._writer.transaction._completion is None:
                            child._writer.reserve_native_update()
                else:
                    if self.coordinated_native and len(plan.samples) == 1:
                        matrix_step = self._take_prepared_matrix_step(batch_request_id, access)
                    else:
                        matrix_step = self._matrix_bridge.step(access, request_id=batch_request_id)
                    for sample in plan.samples:
                        binding = resolved[sample.request.rid]
                        if self.external_storage:
                            tenant_id = self.worker_sessions.states.inspect(binding.handle).tenant_id
                        else:
                            tenant_id = (
                                None if self.tenancy is None
                                else self.tenancy.tenant_for_session(sample.request.session)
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
                            self.backing_coordinator, matrix_step, sample.request,
                            prepared, binding, self.worker_sessions,
                            write_operation=writes.get(sample.request.rid),
                            pipeline_depth=self.coordinated_pipeline_depth,
                            retain_output=self.coordinated_cot,
                        )
                        if (matrix_step._writer is not None
                                and matrix_step._writer.transaction._completion is None):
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
        self._execution_stream = _metadata_stream(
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

    def metrics_snapshot(self):
        """Live gauges plus accumulated counters served by the metrics endpoint."""
        migration = self.residency.migration
        registry = self.worker_sessions.states
        gauges = {
            "memt_sessions": len(self.worker_sessions.sessions),
            "memt_open_transactions": len(self.worker_sessions.transactions),
            "memt_active_requests": len(self.worker_sessions.requests),
            "memt_states": len(registry.records),
            "memt_retired_states": len(registry.reclaimer.retired),
            "memt_gpu_slots_total": self.pool.capacity,
            "memt_gpu_slots_free": self.pool.free_slots,
            "memt_pinned_slots": sum(
                len(lease.states) for lease in self.residency.pins.active
            ),
            "memt_pending_transfers": 0
            if migration is None
            else len(migration.pending),
        }
        if self.external_storage:
            gauges.pop("memt_gpu_slots_total")
            gauges.pop("memt_gpu_slots_free")
            gauges["memt_external_slots_total"] = self.pool.capacity
            gauges["memt_external_slots_free"] = self.pool.free_slots
            gauges["memt_gpu_state_allocated_bytes"] = 0
        elif self.pool.state_layout == "paged":
            gauges["memt_gpu_pages_total"] = sum(
                p.capacity for p in self.pool.page_pools.values()
            )
            gauges["memt_gpu_pages_free"] = sum(
                p.slots.free_slots for p in self.pool.page_pools.values()
            )
            gauges["memt_gpu_state_allocated_bytes"] = self.pool.nbytes
        if self.host_pool is not None:
            gauges["memt_host_slots_total"] = self.host_pool.capacity
            gauges["memt_host_slots_free"] = self.host_pool.free_slots
            gauges["memt_staging_bytes"] = self.host_pool.staging_nbytes
            gauges["memt_host_bytes_total"] = self.host_pool.nbytes
            gauges["memt_host_ssd_backed"] = int(
                self.host_pool.config.backing_path is not None
            )
        matrix_ledger_snapshot = None
        if self._matrix_bridge is not None and self._matrix_ledger is not None:
            pages = self._matrix_bridge.pages
            if pages.replicas is not None:
                gauges.update(
                    memt_matrix_host_bytes=pages.host_nbytes,
                    memt_matrix_gpu_window_bytes=pages.replicas.nbytes,
                    memt_matrix_pinned_staging_bytes=pages.replicas.staging_bytes,
                    memt_matrix_workspace_peak_bytes=getattr(
                        pages, "workspace_peak", 0
                    ),
                )
            matrix_ledger_snapshot = self._matrix_ledger.snapshot()
            totals = matrix_ledger_snapshot["totals"]
            gauges["memt_ledger_hbm_byte_seconds"] = totals["logical_hbm_byte_seconds"]
            gauges["memt_ledger_physical_hbm_byte_seconds"] = totals[
                "physical_hbm_byte_seconds"
            ]
            gauges["memt_ledger_peak_bytes"] = totals["peak_bytes"]
            gauges["memt_ledger_copied_bytes"] = totals["copied_bytes"]
            gauges["memt_ledger_generated_bytes"] = totals["generated_bytes"]
            gauges["memt_ledger_h2d_bytes"] = totals["h2d_bytes"]
            gauges["memt_ledger_d2h_bytes"] = totals["d2h_bytes"]
            gauges["memt_ledger_scratch_peak_bytes"] = totals["scratch_peak_bytes"]
            gauges["memt_ledger_manifest_nodes"] = totals["manifest_nodes"]
        snapshot = self.metrics.snapshot(gauges)
        if self.backing_coordinator is not None:
            c = self.backing_coordinator
            runtime = self._matrix_bridge.runtime
            # Report JSON-safe aggregate evidence rather than exposing internal
            # tuple-keyed holder identities or resource ticket objects.
            physical = c.physical.snapshot()
            service = c.snapshot()
            gauges = snapshot["gauges"]
            gauges.update({
                "memt_coordinated_hbm_allocated_bytes": runtime.device_pool.stats().allocated_bytes,
                "memt_coordinated_frozen": int(service["frozen"] or c.physical.frozen),
                "memt_coordinated_idle": int(service["state"] == "idle"),
                "memt_coordinated_prepared_writers": len(self._prepared_matrix_steps),
            })
            for tier, value in physical["backing_commitments"].items():
                gauges[f"memt_coordinated_{tier}_committed_bytes"] = value
            observed = runtime.backing_accounting()
            for tier in ("host", "ssd"):
                gauges[f"memt_coordinated_{tier}_actual_bytes"] = sum(
                    row["used_bytes"] + row.get("reserved_bytes", 0)
                    for row in observed["tenants"][tier].values()
                )
            for tenant, credits in service["service"].items():
                gauges[f'memt_coordinated_service_credits{{tenant="{tenant}"}}'] = credits
            if self.coordinated_native:
                device_stats = runtime.device_residency.stats()
                gauges.update({
                    "memt_coordinated_pinned_active_bytes": physical["pinned"],
                    "memt_coordinated_hbm_peak_bytes": runtime.device_pool.stats().peak_allocated_bytes,
                    "memt_u4_resident_bytes": device_stats.resident_bytes,
                    "memt_u4_resident_upload_bytes": device_stats.upload_bytes,
                    "memt_u4_adopted_candidate_bytes": device_stats.adopted_candidate_bytes,
                    "memt_u4_reclaimed_candidate_bytes": device_stats.reclaimed_candidate_bytes,
                })
            snapshot["coordinated_state"] = {
                "mode": ("joint_native" if self.coordinated_batch else
                         "serial_native" if self.coordinated_native else "backing_only"),
                "state": service["state"], "frozen": service["frozen"],
                "optimizations": {
                    "host_vabp": self.coordinated_host_vabp,
                    "resident_query": self.coordinated_resident_query,
                    "head_vabp": self.coordinated_head_vabp,
                    "pipeline_depth": self.coordinated_pipeline_depth,
                    "cot": self.coordinated_cot,
                    "pinned_budget_bytes": runtime.budget.pinned_bytes,
                },
                "service": service["service"], "raw_work": service["raw"],
                "pools": physical["pools"],
                "backing_commitments": physical["backing_commitments"],
                "actual": observed,
                "hbm_allocated_bytes": runtime.device_pool.stats().allocated_bytes,
            }
        if matrix_ledger_snapshot is not None:
            snapshot["matrix_ledger"] = matrix_ledger_snapshot
        ready_scheduler = getattr(self, "_tenant_ready_scheduler", None)
        if ready_scheduler is not None:
            ready_state = ready_scheduler.snapshot()
            snapshot["tenant_ready_scheduler"] = ready_state
            snapshot["gauges"]["memt_ready_peak_waiting_tenants"] = ready_state["peak_waiting_tenants"]
            snapshot["gauges"]["memt_ready_peak_competing_tenants"] = ready_state["peak_competing_tenants"]
            snapshot["gauges"]["memt_ready_peak_waiting_requests"] = ready_state["peak_waiting_requests"]
        return snapshot

    def _admission_requests(self, sample):
        """Admit the readable source plus, for commits, the write destination."""
        request = self.worker_sessions.requests[sample.request.rid]
        if request.request.operation != "commit":
            return (ResidencyRequest(request.state_handle),)
        source = self.worker_sessions.commit_source(sample.request.rid)
        if source == request.state_handle:
            return (ResidencyRequest(request.state_handle, True),)
        return (ResidencyRequest(source), ResidencyRequest(request.state_handle, True))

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
        if _metadata_stream(hidden.device) != self._execution_stream:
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
            key = (commit, hidden.device, _metadata_stream(hidden.device))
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
            sample for sample in samples[shift:] + samples[:shift]
            if sample.request.operation == "commit"
            or self.worker_sessions.memory_read[sample.request.session]
        ]
        # Bound extra live model projection operands. Outside this small
        # experimental envelope keep the established serial-sample path.
        if (self.coordinated_head_vabp and 1 < len(ready) <= 2
                and sum(s.stop - s.start for s in ready) <= 256):
            self._run_joint_heads(layer, hidden, output, compute, ready)
            ready = []
        while ready:
            if self.coordinated_host_vabp:
                from memt_stack.inference.runtime.matrix.host_ready import choose_host_ready

                index, missing = choose_host_ready(
                    ready, layer, self._matrix_step, self._resolved_states,
                )
                self.metrics.increment("memt_u4_host_selected_missing_bytes_total", value=missing)
                self.metrics.increment("memt_u4_host_candidate_observations_total", value=len(ready))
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
                layer, compute, rows, (binding.slot_id,), (len(rows),),
                (binding.write_slot_id,) if commit else None,
                matrix_step=self._matrix_step.child(rid),
            )
            if final is not None or result.shape != output[sample.start:sample.stop].shape or result.dtype != output.dtype:
                raise RuntimeError("Coordinated sample output invariant violated")
            output[sample.start:sample.stop].copy_(result)
            self.metrics.increment("memt_coordinated_batch_samples_total")
            if self.coordinated_host_vabp:
                self.metrics.increment("memt_u4_host_cache_hits_total", value=cache.hit_count - hits)
                self.metrics.increment("memt_u4_host_cache_misses_total", value=cache.miss_count - misses)
        self.metrics.increment("memt_coordinated_batch_layers_total")
        self.metrics.increment(
            "memt_coordinated_batch_kind_total",
            commits=sum(s.request.operation == "commit" for s in samples),
            samples=len(samples),
        )

    def _run_joint_heads(self, layer, hidden, output, compute, samples):
        from memt_stack.inference.models.common.joint_heads import (
            PreparedSample,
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
                    (binding.slot_id,), (binding.write_slot_id,) if commit else None,
                )
                prepared.append(PreparedSample(
                    adapter, bindings, NativeRequest(rows, (len(rows),), commit),
                ))
            execute_ready_heads(prepared, ready_window=self.gmmr_ready_window,
                                metrics=self.metrics, pipeline_depth=self.coordinated_pipeline_depth)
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
        self, layer, compute, rows, read_slots, lengths, write_slots=None, *, matrix_step=None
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
            self._matrix_ledger.record_scratch_peak(
                None, step.request_id, workspace
            )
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
                if (self.coordinated_pipeline_depth == 2 and step.last_page_report is not None
                        and step.last_page_report.depth == 2 and write_slots is not None):
                    self.metrics.increment("memt_u4_pipeline_depth_two_layers_total")
            return result
        return adapter.execute(bindings, request)

    def _run_padded_query(self, layer, hidden, output, compute):
        """Keep the native decode row geometry in the compiled reference too."""
        key = (False, hidden.device, _metadata_stream(hidden.device))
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

    @state_locked
    def finish(self, success: bool) -> None:
        if self.plan is None:
            raise SessionError("No active memory step")
        if self.external_storage and self._external_cleanup_pending:
            # A previous cleanup failure is not permission to rerun commit.
            if success:
                raise SessionError("External cleanup pending; call finish(False) to retry cleanup")
            return self._cleanup_external(cancel=self._external_cleanup_cancel)
        with self.tracer.span("memt.step.finish", success=success, status="finishing"):
            return self._finish(success)

    def _finish(self, success: bool) -> None:
        if self.ranks.size == 1:
            return self._finish_local(success)
        self.ranks.ensure_ready("forward completion")
        sessions = self.worker_sessions
        transactions = [
            (s.request.session, sessions.transactions[s.request.session].id)
            for s in self.plan.samples
            if s.request.operation == "commit"
        ]
        try:
            self._finish_local(success)
        except SessionError:
            if transactions:
                for session, transaction in transactions:
                    self.ranks.decide(
                        "abort",
                        session=session,
                        transaction=transaction,
                        payload={
                            "reason": "forward failed",
                            "receipts": [
                                [receipt, str(status)]
                                for receipt, status in sorted(
                                    sessions.transactions[session].receipts.items()
                                )
                            ],
                        },
                    )
                self.ranks.run(
                    "abort failed commits",
                    lambda: abort_failed_commits(self, transactions),
                    decided=True,
                )
            raise

    def _finish_local(self, success):
        context = (
            nullcontext()
            if self._execution_stream is None
            else torch.cuda.stream(self._execution_stream)
        )
        with context:
            return self._finish_on_stream(success)

    def _commit_receipts(self):
        """Acknowledgements grouped per transaction, in agreed plan order."""
        grouped = {}
        for sample in self.plan.samples:
            if sample.request.operation != "commit":
                continue
            request = self.worker_sessions.requests[sample.request.rid]
            key = (
                sample.request.session,
                self.worker_sessions.transactions[sample.request.session].id,
            )
            grouped.setdefault(key, []).append([request.receipt, "applied"])
        return [
            (session, transaction, sorted(receipts))
            for (session, transaction), receipts in grouped.items()
        ]

    def _finish_on_stream(self, success):
        if self.external_storage:
            return self._finish_external(success)
        completion = None

        def prepare():
            nonlocal completion
            if not success:
                raise SessionError("Model forward failed")
            if self.plan.samples and self._layers != self.pool.storage.keys():
                raise SessionError("Not all memory layers executed")
            for sample in self.plan.samples:
                if sample.request.operation == "commit":
                    self.worker_sessions.validate_advance(
                        sample.request.rid,
                        sample.stop - sample.start,
                        operation=self._write_operations[sample.request.rid],
                    )
            if self._write_operations or self._matrix_step is not None:
                completion = record_completion(self.pool)
                if self._write_operations:
                    completion.synchronize()
            if self._matrix_step is not None:
                # Write operations synchronize the completion above; avoid a
                # second full-stream fence in the generic commit path.
                self._matrix_step.commit(
                    completion, fenced=bool(self._write_operations)
                )

        def acknowledge():
            for sample in self.plan.samples:
                if sample.request.operation == "commit":
                    self.worker_sessions.advance(
                        sample.request.rid,
                        sample.stop - sample.start,
                        operation=self._write_operations[sample.request.rid],
                    )

        try:
            if self.ranks.size == 1 and not success:
                return
            self.ranks.run("forward completion", prepare)
            if self._write_operations:
                for session, transaction, receipts in self._commit_receipts():
                    self.ranks.decide(
                        "commit receipts",
                        session=session,
                        transaction=transaction,
                        payload={"receipts": receipts},
                    )
                self.ranks.run("commit receipts", acknowledge, decided=True)
        finally:
            try:
                for operation in self._write_operations.values():
                    record = self.worker_sessions.states.inspect(operation.handle)
                    if record.pending == operation:
                        self.worker_sessions.states.fail_write(
                            operation.handle, operation
                        )
            finally:
                try:
                    if self._residency_lease is not None:
                        if completion is None:
                            completion = record_completion(self.pool)
                        self.residency.release(self._residency_lease, completion)
                finally:
                    self._clear_step(completion)

    def _finish_external(self, success):
        """Publish only private candidates, then acknowledge their receipts."""
        try:
            if not success and self.coordinated_batch:
                self.worker_sessions.invalidate_forward_receipts(self._write_operations)
            if success:
                if self.plan.samples and self._layers != self.pool.storage.keys():
                    raise SessionError("Not all memory layers executed")
                for sample in self.plan.samples:
                    if sample.request.operation == "commit":
                        self.worker_sessions.validate_advance(
                            sample.request.rid, sample.stop - sample.start,
                            operation=self._write_operations[sample.request.rid],
                        )
                self._external_completion = record_completion(self.pool)
                self._external_completion.synchronize()
                if self._matrix_step is not None:
                    self._matrix_step.commit(self._external_completion, fenced=True)
                for sample in self.plan.samples:
                    if sample.request.operation == "commit":
                        self.worker_sessions.advance(
                            sample.request.rid, sample.stop - sample.start,
                            operation=self._write_operations[sample.request.rid],
                        )
        except BaseException as error:
            self._external_cleanup_pending = True
            # No receipt from a failed joint forward may remain publishable,
            # even if a preceding candidate already acknowledged its write.
            if self.coordinated_batch:
                try:
                    self.worker_sessions.invalidate_forward_receipts(self._write_operations)
                except BaseException as invalidation:
                    error.add_note(f"Failed forward receipt invalidation: {invalidation}")
            try:
                self._cleanup_external(cancel=False)
            except BaseException as cleanup:
                error.add_note(f"External forward cleanup remains owned: {cleanup}")
            raise
        self._external_cleanup_pending = True
        self._cleanup_external(cancel=False)

    def _cleanup_external(self, *, cancel):
        # Keep step/pin references until each cleanup operation has succeeded.
        # A failed fence must never release storage or retry a committed write.
        if not cancel:
            if self._external_completion is None:
                context = (
                    nullcontext() if self._execution_stream is None
                    else torch.cuda.stream(self._execution_stream)
                )
                with context:
                    self._external_completion = record_completion(self.pool)
            self._external_completion.synchronize()
        if self._matrix_step is not None:
            self._matrix_step.close()
            self._matrix_step = None
        for rid, operation in tuple(self._write_operations.items()):
            record = self.worker_sessions.states.inspect(operation.handle)
            if record.pending == operation:
                if cancel:
                    self.worker_sessions.states.cancel_write(operation.handle, operation)
                else:
                    self.worker_sessions.states.fail_write(operation.handle, operation)
            del self._write_operations[rid]
        if self._residency_lease is not None:
            # Already fenced, or the forward never began. No deferred GPU work
            # can reference these logical pins.
            self.residency.cancel(self._residency_lease)
            self._residency_lease = None
        self._clear_step()
        self._external_completion = None
        self._external_cleanup_pending = False
        self._external_cleanup_cancel = False

    def _clear_step(self, completion=None):
        matrix_step = self._matrix_step
        self._matrix_step = None
        if matrix_step is not None:
            matrix_step.close(completion)
        for adapter in self._matrix_adapters.values():
            adapter.discard_tiled_output()
        self.plan = None
        self._execution_stream = None
        self._layers.clear()
        self._prepared_groups = {}
        self._resolved_states = {}
        self._write_operations = {}
        self._residency_lease = None
        # Matrix rollback releases candidate ownership after residency unpins.
        # Retry retirement now that both ownership layers have closed.
        self.residency.poll()

    @state_locked
    def close(self):
        """Normal worker shutdown; a failed drain retains all remaining owners."""
        if self._owned_matrix_closed:
            return
        if self.plan is not None:
            raise SessionError("Cannot close a runtime during a model forward")
        self.residency.drain()
        for session in tuple(self.worker_sessions.sessions):
            self.worker_sessions.reset(session, close=True)
        registry = self.worker_sessions.states
        registry.reclaimer.poll(raise_errors=True)
        for handle in tuple(registry.records):
            registry.release(handle)
        self.residency.close()
        if self._matrix_bridge is not None:
            self._matrix_bridge.collect()
        device = next(iter(self.pool.storage.values())).device
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        if self._owned_matrix_runtime is not None:
            self._owned_matrix_runtime.close()
            self._owned_matrix_closed = True
