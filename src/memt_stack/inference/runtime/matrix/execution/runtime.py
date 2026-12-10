# 矩阵运行时：管理段与事务，执行 FULL_WORKING_SET/TILED 并同步租户配额。

"""MatrixRuntime execution lifecycle."""

from memt_stack.inference.runtime.matrix.compatibility import require_compatible
from memt_stack.inference.runtime.matrix.execution.bindings import MatrixBindings
from memt_stack.inference.runtime.matrix.execution.step import _drive_stages
from memt_stack.inference.runtime.matrix.plans import ExecutionMode
from memt_stack.inference.runtime.matrix.reuse import (
    ReusingSegmentManager,
    ReusingTransactionManager,
)
from memt_stack.inference.runtime.tenancy import Resource


def _step_bytes(access):
    """Bytes one execution admits before it allocates any page."""
    amounts = {Resource.STAGING: access.scratch_bytes + access.window_bytes}
    candidate = sum(region.shape[0] * region.shape[1] * 4 for region in access.writes)
    if candidate:
        amounts[Resource.CANDIDATE] = candidate
    return amounts


class MatrixRuntime:
    def __init__(self, pages, segments=None, *, ledger=None, tenancy=None):
        self.pages = pages
        if ledger is None:
            ledger = getattr(pages, "_ledger", None)
        self.ledger = ledger
        self.tenancy = tenancy
        self.segments = segments or ReusingSegmentManager(pages, ledger=ledger)
        if self.segments.pages is not pages:
            raise ValueError("Segment and execution page managers differ")
        self.transactions = ReusingTransactionManager(self.segments)
        self._quarantine_tickets = {}
        self._resident_tickets = {}

    def bind_resident(self, object_id, tenant):
        """Keep resident Host/HBM and manifest attribution until the root drops.

        Shared roots are charged logically per holder; the physical ledger
        separately deduplicates pages. Physical pools are preallocated globally.
        """
        if self.tenancy is None or object_id in self._resident_tickets:
            return
        root = self.segments.active[object_id]
        size = sum(self.pages.nbytes_of(ref) for _, ref in root.table.items())
        kind = Resource.HOST if self.pages.host_backed else Resource.HBM
        self._resident_tickets[object_id] = self.tenancy.admit(
            tenant,
            {kind: size, Resource.METADATA: sum(1 for _ in root.table.items()) * 8},
        )

    def release_resident(self, object_id):
        if self.ledger is not None and self.ledger.has_live_reservations(object_id):
            return
        ticket = self._resident_tickets.pop(object_id, None)
        if ticket is not None:
            ticket.release()
        if self.tenancy is not None:
            self.tenancy._objects.pop(object_id, None)
        if self.ledger is not None:
            self.ledger.unbind_tenant(object_id)

    def admission(
        self, access, request_id, *, tenant_id=None, object_id=None, source=None
    ):
        """Admit staging, candidate and second-buffer bytes before allocation."""
        if self.tenancy is None:
            return None
        tenant = tenant_id or self.tenancy.tenant_for_request(request_id)
        if object_id is not None:
            self.bind_resident(object_id, tenant)
        amounts = _step_bytes(access)
        if source is not None:
            second = sum(self.pages.nbytes_of(ref) for _, ref in source.table.items())
            if second:
                amounts[Resource.DOUBLE_BUFFER] = second
        ticket = self.tenancy.admit(tenant, amounts, request_id=request_id)
        if object_id is not None:
            self.tenancy.bind_object(object_id, tenant)
            if self.ledger is not None:
                self.ledger.bind_tenant(object_id, tenant)
        return ticket

    def quarantine_bytes(self):
        """Actual bytes held in quarantine, keyed by attributed object."""
        result = {}
        for source in (
            self.pages.quarantine_bytes(),
            self.segments.quarantined_bytes(),
            {}
            if self.pages.replicas is None
            else self.pages.replicas.quarantine_bytes(),
        ):
            for object_id, nbytes in source.items():
                result[object_id] = result.get(object_id, 0) + nbytes
        return result

    def sync_quarantine(self):
        """Charge quarantined bytes to their tenant and refund collected ones."""
        if self.tenancy is None:
            return
        current = self.quarantine_bytes()
        for object_id, nbytes in current.items():
            ticket = self._quarantine_tickets.get(object_id)
            if ticket is not None and ticket.nbytes == nbytes:
                continue
            tenant = (
                self.tenancy.default_tenant
                if object_id is None
                else self.tenancy.tenant_for_object(object_id)
            )
            replacement = self.tenancy.charge(tenant, {Resource.QUARANTINE: nbytes})
            self._quarantine_tickets[object_id] = replacement
            if ticket is not None:
                ticket.release()
        for object_id in tuple(self._quarantine_tickets):
            if object_id not in current:
                self._quarantine_tickets.pop(object_id).release()

    def collect(self):
        """Finish pending releases, then refund every quarantine charge."""
        self.segments.collect()
        for object_id in tuple(self._resident_tickets):
            if object_id not in self.segments.active:
                self.release_resident(object_id)
        self.sync_quarantine()

    def execute(self, object_id, adapter, request, *, request_id=None):
        contract = adapter.contract
        with self.segments.snapshot(
            object_id, consumer=contract.compatibility
        ) as source:
            plan = adapter.plan(source.descriptors, request)
            target = dict(source.descriptors)
            if plan.update is not None:
                target.update({d.matrix_id: d for d in plan.update.descriptors})
            plan.access.validate(source.descriptors, target)
            if plan.access.mode not in contract.modes:
                raise ValueError("Adapter did not declare this execution capability")
            ticket = self.admission(
                plan.access,
                request_id,
                object_id=object_id,
                # Only a commit holds a second buffer: the source snapshot stays
                # pinned while the candidate pages are written.
                source=source if plan.update is not None else None,
            )
            try:
                if plan.access.mode == ExecutionMode.TILED:
                    if plan.access.scratch_bytes > self.pages.scratch_capacity:
                        raise MemoryError("TILED execution exceeds its scratch budget")
                    if (
                        plan.access.window_bytes + plan.access.scratch_bytes
                        > self.pages.max_bytes
                    ):
                        raise MemoryError(
                            "TILED window and scratch exceed the managed byte budget"
                        )
                    # Compatibility is checked again when acquiring the writer snapshot.
                    require_compatible(
                        self.segments.policy,
                        source.compatibility,
                        contract.compatibility,
                    )
                    return self._run_tiled(
                        object_id, adapter, request, source, plan, request_id=request_id
                    )
                if plan.access.mode != ExecutionMode.FULL_WORKING_SET:
                    raise ValueError("This executor only supports full working sets")
                if plan.access.scratch_bytes > self.pages.scratch_capacity:
                    raise MemoryError(
                        "Full-working-set execution exceeds its scratch budget"
                    )
                # Compatibility is checked again when acquiring the writer snapshot.
                require_compatible(
                    self.segments.policy,
                    source.compatibility,
                    contract.compatibility,
                )
                if plan.update is None:
                    return self._run(
                        object_id,
                        adapter,
                        request,
                        source,
                        plan.access,
                        request_id=request_id,
                    )
                with self.transactions.begin(
                    object_id,
                    plan.update,
                    consumer=contract.compatibility,
                    request_id=request_id,
                ) as transaction:
                    if transaction.base is not source:
                        raise RuntimeError("Plan base changed before write admission")
                    result = self._run(
                        object_id,
                        adapter,
                        request,
                        source,
                        plan.access,
                        transaction,
                        request_id=request_id,
                    )
                    transaction.commit()
                    return result
            finally:
                if ticket is not None:
                    ticket.release()
                self.sync_quarantine()

    def _run(
        self,
        object_id,
        adapter,
        request,
        source,
        access,
        transaction=None,
        *,
        request_id=None,
    ):
        bindings = MatrixBindings(
            self.segments,
            source,
            access,
            transaction,
            object_id=object_id,
            request_id=request_id,
        )
        try:
            return adapter.execute(bindings, request)
        finally:
            bindings.close()

    def _run_tiled(self, object_id, adapter, request, source, plan, *, request_id=None):
        """Drive stages through one or two preallocated physical DMA lanes."""
        access = plan.access
        if not hasattr(adapter, "execute_stage"):
            raise ValueError("Adapter does not implement staged (TILED) execution")
        self.last_window_peak = 0

        def run_stages(transaction=None):
            self.last_window_peak = _drive_stages(
                self,
                source,
                access,
                transaction,
                adapter,
                request,
                object_id,
                request_id,
            )

        if plan.update is None:
            run_stages()
            return None
        with self.transactions.begin(
            object_id,
            plan.update,
            consumer=adapter.contract.compatibility,
            request_id=request_id,
        ) as transaction:
            if transaction.base is not source:
                raise RuntimeError("Plan base changed before write admission")
            run_stages(transaction)
            transaction.commit()
            return None
