# 执行步骤：保持快照与候选写入器存活，驱动 TILED 阶段并提交。

"""MatrixStep and its stage driver."""

from contextlib import ExitStack

from memt_stack.inference.runtime.matrix.execution.bindings import (
    MatrixBatchBindings,
    MatrixBindings,
)
from memt_stack.inference.runtime.matrix.execution.completion import (
    DeferredCompletion,
    ImmediateCompletion,
)
from memt_stack.inference.runtime.matrix.plans import ExecutionMode
from memt_stack.inference.runtime.matrix.window import WindowBindings
from memt_stack.inference.runtime.tenancy import Resource


def _is_padding(object_id):
    return object_id is None or (type(object_id) is int and object_id < 0)


def _drive_stages(
    runtime, source, access, transaction, adapter, request, object_id, request_id
):
    """Share the same serial/two-lane pipeline between live and generic steps."""
    replicas = getattr(runtime.pages, "replicas", None)
    buffers = 1 if replicas is None else replicas.buffers
    peak = 0

    def window(index):
        binding = WindowBindings(
            runtime.segments,
            source,
            access,
            access.stages[index],
            transaction,
            object_id=object_id,
            request_id=request_id,
        )
        binding.prefetch(index % buffers)
        return binding

    current = following = None
    try:
        if not access.stages:
            return 0
        current = window(0)
        for index, stage in enumerate(access.stages):
            current.ready()
            peak = max(peak, current.nbytes)
            adapter.execute_stage(current, request, stage)
            # GPU compute was enqueued above. The next H2D uses the independent
            # DMA stream and a different physical lane before current D2H waits.
            if buffers == 2 and index + 1 < len(access.stages):
                following = window(index + 1)
            current.close()
            current = None
            if index + 1 < len(access.stages):
                current = following if following is not None else window(index + 1)
                following = None
        return peak
    finally:
        errors = []
        for binding in (current, following):
            if binding is not None:
                try:
                    binding.close(discard=True)
                except BaseException as error:
                    errors.append(error)
        if errors:
            raise BaseExceptionGroup("Window cleanup failed; owners retained", errors)


class MatrixStep:
    """Keep snapshots and candidate writers alive across an execution graph."""

    def __init__(self, runtime, access, *, request_id=None):
        self.runtime, self.access = runtime, access
        self.request_id = request_id
        self._stack = ExitStack()
        self._binding_stack = ExitStack()
        self._readers = {}
        self._writers = {}
        self._sources = {}
        self._transactions = []
        self._tenant_tickets = []
        self._staging_admitted = False
        self._double_buffered = set()
        self._closed = False
        self._completion = (
            DeferredCompletion() if runtime.pages.device.type == "cuda" else None
        )

    def add_reader(self, object_id, *, consumer=None, tenant_id=None):
        if object_id in self._readers:
            return
        self._bind_tenant(object_id, tenant_id)
        self._admit_staging(tenant_id)
        snapshot = self._stack.enter_context(
            self.runtime.segments.snapshot(
                object_id, consumer=consumer, fence=self._completion is None
            )
        )
        bindings = MatrixBindings(
            self.runtime.segments,
            snapshot,
            self.access,
            completion=self._completion,
            object_id=object_id,
            request_id=self.request_id,
        )
        self._readers[object_id] = bindings
        self._binding_stack.callback(bindings.close)

    def add_writer(
        self, source, target, plan, *, consumer=None, owner=None, tenant_id=None
    ):
        if target in self._writers:
            if source != self._sources[target]:
                raise RuntimeError("Conflicting source for a candidate writer")
            return
        self._sources[target] = source
        self._admit_staging(tenant_id)
        self.add_reader(source, consumer=consumer, tenant_id=tenant_id)
        self._bind_tenant(target, tenant_id)
        self._admit(plan, source, target, tenant_id)
        transaction = self._stack.enter_context(
            self.runtime.transactions.begin_from(
                source,
                target,
                self._readers[source].snapshot,
                plan,
                consumer=consumer,
                owner=owner,
                request_id=self.request_id,
            )
        )
        self._transactions.append(transaction)
        bindings = MatrixBindings(
            self.runtime.segments,
            transaction.base,
            self.access,
            transaction,
            completion=self._completion,
            object_id=target,
            request_id=self.request_id,
        )
        self._writers[target] = bindings
        self._binding_stack.callback(bindings.close)

    def bindings(self, reads, writes=None):
        readers = [
            None if _is_padding(object_id) else self._readers[object_id]
            for object_id in reads
        ]
        if writes is None:
            return MatrixBatchBindings(readers)
        writers = [
            None if _is_padding(object_id) else self._writers[object_id]
            for object_id in writes
        ]
        return MatrixBatchBindings(readers, writers)

    def run_tiled(self, adapter, read_id, write_id, request):
        """Drive one object's TILED plan on this step's snapshot/transaction.

        Reuses the snapshot and candidate writer already acquired by
        ``add_reader``/``add_writer``, so the live step keeps ownership of
        fencing, completion and the final commit. Only the per-stage windowed
        reads/writes are driven here; ``MatrixStep.commit`` still publishes the
        candidates. This keeps the live path off the separate
        ``MatrixRuntime.execute`` transaction lifecycle.
        """
        if not hasattr(adapter, "execute_stage"):
            raise ValueError("Adapter does not implement staged (TILED) execution")
        if write_id is not None:
            transaction = self._writers[write_id].transaction
            source = transaction.base
        else:
            transaction = None
            source = self._readers[read_id].snapshot
        plan = adapter.plan(source.descriptors, request)
        access = plan.access
        if access.mode != ExecutionMode.TILED:
            raise ValueError("run_tiled requires a TILED access plan")
        self.last_window_peak = _drive_stages(
            self.runtime,
            source,
            access,
            transaction,
            adapter,
            request,
            write_id if write_id is not None else read_id,
            self.request_id,
        )

    def _tenant(self, tenant_id):
        tenancy = getattr(self.runtime, "tenancy", None)
        if tenancy is None:
            return None
        return tenant_id or tenancy.default_tenant

    def _bind_tenant(self, object_id, tenant_id):
        tenant = self._tenant(tenant_id)
        if tenant is None:
            return tenant
        tenancy = self.runtime.tenancy
        tenancy.bind_object(object_id, tenant)
        self.runtime.bind_resident(object_id, tenant)
        ledger = getattr(self.runtime, "ledger", None)
        if ledger is not None:
            ledger.bind_tenant(object_id, tenant)
        return tenant

    def _admit_staging(self, tenant_id):
        if getattr(self, "_staging_admitted", False):
            return
        replicas = self.runtime.pages.replicas
        staging = (
            replicas.staging_bytes
            if replicas is not None
            else self.access.scratch_bytes + self.access.window_bytes
        )
        if not staging:
            return
        tenancy = getattr(self.runtime, "tenancy", None)
        if tenancy is None:
            return
        self._tenant_tickets.append(
            tenancy.admit(
                self._tenant(tenant_id),
                (
                    {
                        Resource.STAGING: staging,
                        Resource.HBM: replicas.nbytes
                        + self.runtime.pages.scratch_capacity,
                        Resource.DOUBLE_BUFFER: (replicas.buffers - 1)
                        * replicas.window_bytes,
                    }
                    if replicas is not None
                    else {Resource.STAGING: staging}
                ),
                request_id=self.request_id,
            )
        )
        self._staging_admitted = True

    def _admit(self, plan, source, object_id, tenant_id):
        """Charge the candidate, its source buffer and metadata before allocation.

        The source snapshot is pinned while the destination is written, so its
        bytes are a real second live buffer (``DOUBLE_BUFFER``), not an estimate.
        Everything returns on commit or close.
        """
        tenancy = getattr(self.runtime, "tenancy", None)
        if tenancy is None:
            return
        amounts = {}
        candidate = sum(region.shape[0] * region.shape[1] * 4 for region in plan.writes)
        if candidate:
            amounts[Resource.CANDIDATE] = candidate
            if (
                self.runtime.pages.replicas is None
                and source not in self._double_buffered
            ):
                table = self._readers[source].snapshot.table
                second = sum(
                    self.runtime.pages.nbytes_of(ref) for _, ref in table.items()
                )
                if second:
                    amounts[Resource.DOUBLE_BUFFER] = second
                    self._double_buffered.add(source)
        descriptors = self.runtime.segments.active[source].descriptors
        metadata = sum(
            len(descriptor.tiles()) * 8 for descriptor in descriptors.values()
        )
        if metadata:
            amounts[Resource.METADATA] = metadata
        tenant = self._tenant(tenant_id)
        self._tenant_tickets.append(
            tenancy.admit(tenant, amounts, request_id=self.request_id)
        )
        ledger = getattr(self.runtime, "ledger", None)
        if ledger is not None:
            ledger.bind_tenant(object_id, tenant)

    def _release_admissions(self):
        tickets, self._tenant_tickets = self._tenant_tickets, []
        for ticket in tickets:
            ticket.release()

    def _set_completion(self, event):
        if self._completion is None:
            return
        if event is None:
            self.runtime.pages.fence()
            event = ImmediateCompletion()
        self._completion.set(event)
        self.runtime.pages.poll()

    def commit(self, completion=None, *, fenced=False):
        """Publish candidates after an optional completion has been confirmed.

        ``fenced`` reports that the caller already synchronized the completion
        on this stream, so the transaction does not synchronize a second time.
        """
        self._set_completion(completion)
        self._binding_stack.close()
        for transaction in self._transactions:
            transaction.commit(fence=not fenced)
        self._release_admissions()
        self.runtime.sync_quarantine()

    def close(self, completion=None):
        if self._closed:
            return
        self._closed = True
        self._set_completion(completion)
        try:
            self._binding_stack.close()
        finally:
            self._release_admissions()
            self._stack.close()
            self.runtime.sync_quarantine()
