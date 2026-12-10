# 运行时构造：校验矩阵/外部存储选项，装配会话、驻留与矩阵桥。

"""MemoryRuntime construction and option validation."""

import os

import torch

from memt_stack.inference.runtime.features import enabled
from memt_stack.inference.runtime.metrics import RuntimeMetrics
from memt_stack.inference.runtime.rank.agreement import RankAgreement
from memt_stack.inference.runtime.residency.manager import MemoryResidencyManager
from memt_stack.inference.runtime.session.plan import StepPlan
from memt_stack.inference.runtime.session.prepared import ResolvedStateBinding
from memt_stack.inference.runtime.session.worker_sessions import WorkerSessions
from memt_stack.inference.runtime.state.paged import PagedStatePool
from memt_stack.inference.runtime.tracing import RuntimeTracer


class ConstructionMixin:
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
                from memt_stack.matrix_memory.planning.live.live_pages import (  # noqa: F401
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
        if type(coordinated_batch) is not bool or (
            coordinated_batch and not self.coordinated_native
        ):
            raise ValueError("Coordinated batch requires coordinated native execution")
        self.coordinated_batch = coordinated_batch
        if type(coordinated_host_vabp) is not bool or (
            coordinated_host_vabp and not coordinated_batch
        ):
            raise ValueError("Host VABP requires coordinated batch execution")
        self.coordinated_host_vabp = coordinated_host_vabp
        if type(coordinated_resident_query) is not bool or (
            coordinated_resident_query and not self.coordinated_native
        ):
            raise ValueError("Resident query requires coordinated native execution")
        self.coordinated_resident_query = coordinated_resident_query
        if type(coordinated_head_vabp) is not bool or (
            coordinated_head_vabp
            and not (coordinated_batch and coordinated_resident_query)
        ):
            raise ValueError("Head VABP requires coordinated batch and resident execution")
        self.coordinated_head_vabp = coordinated_head_vabp
        if (
            type(coordinated_pipeline_depth) is not int
            or coordinated_pipeline_depth not in (1, 2, 4)
            or (coordinated_pipeline_depth >= 2 and not self.coordinated_native)
        ):
            raise ValueError(
                "Coordinated pipeline requires native execution and depth 1, 2 or 4")
        self.coordinated_pipeline_depth = coordinated_pipeline_depth
        if type(coordinated_cot) is not bool or (
            coordinated_cot and not coordinated_resident_query
        ):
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
                gmmr_runtime.retain_backed_outputs = (
                    self.gmmr_retain_backed_outputs or self.coordinated_cot
                )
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
