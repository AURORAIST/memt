"""Run trusted adapters through declared regions and bounded scratch leases."""

from contextlib import ExitStack

import torch

from memt_stack.inference.runtime.matrix.compatibility import require_compatible
from memt_stack.inference.runtime.matrix.coverage import covers
from memt_stack.inference.runtime.matrix.plans import ExecutionMode
from memt_stack.inference.runtime.matrix.resolution import resolve_refs
from memt_stack.inference.runtime.matrix.reuse import (
    ReusingSegmentManager,
    ReusingTransactionManager,
)
from memt_stack.inference.runtime.matrix.window import WindowBindings
from memt_stack.inference.runtime.tenancy import Resource


def _step_bytes(access):
    """Bytes one execution admits before it allocates any page."""
    amounts = {Resource.STAGING: access.scratch_bytes + access.window_bytes}
    candidate = sum(region.shape[0] * region.shape[1] * 4 for region in access.writes)
    if candidate:
        amounts[Resource.CANDIDATE] = candidate
    return amounts


class _ImmediateCompletion:
    def query(self):
        return True


class _DeferredCompletion:
    def __init__(self):
        self.event = None

    def set(self, event):
        if self.event is None:
            self.event = event

    def query(self):
        return self.event is not None and self.event.query()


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


class MatrixBindings:
    def __init__(
        self,
        segments,
        snapshot,
        access,
        transaction=None,
        *,
        completion=None,
        object_id=None,
        request_id=None,
    ):
        self.segments, self.snapshot = segments, snapshot
        self.access, self.transaction = access, transaction
        self.completion = completion
        self._attribution = (object_id, request_id)
        self._stack = ExitStack()
        self._allocated = 0

    def read(self, region):
        if not covers(self.access.reads, region):
            raise ValueError("Adapter read exceeds its declared set")
        count = region.shape[0] * region.shape[1] * 4
        if self._allocated + count > self.access.scratch_bytes:
            raise MemoryError("Adapter exceeded its declared scratch requirement")
        output = self._stack.enter_context(
            self.segments.pages.scratch(region.shape, attribution=self._attribution)
        )
        self._allocated += count
        self.segments.read_into(
            self.snapshot, region, output, attribution=self._attribution
        )
        return output

    def write(self, region, value):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot write")
        self.transaction.write(region, value)

    def write_sparse(self, matrix_id, coordinates, values):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot write")
        self.transaction.write_sparse(matrix_id, coordinates, values)

    def read_page_table(self, keys, device):
        return self._address_tensor(keys, device, write=False)

    def write_page_table(self, keys, device):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot provide write pages")
        return self._address_tensor(keys, device, write=True)

    def _address_tensor(self, keys, device, *, write, out=None):
        pages = self.segments.pages
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device.type == "cuda" and device == pages.device:
            table = self.transaction.owned if write else self.snapshot.table
            refs = self._resolve_refs(table, keys)
            # Retain current refs, not cached logical IDs, through completion.
            self._stack.enter_context(
                pages.pinned_addresses(
                    refs, completion=self.completion, attribution=self._attribution
                )
            )
            return pages.address_tensor(refs, out=out)
        result = torch.tensor(
            self._addresses(keys, write=write), dtype=torch.int64, device=device
        )
        return result if out is None else out.copy_(result)

    def _addresses(self, keys, *, write):
        table = self.transaction.owned if write else self.snapshot.table
        refs = self._resolve_refs(table, keys)
        return self._stack.enter_context(
            self.segments.pages.pinned_addresses(
                refs, completion=self.completion, attribution=self._attribution
            )
        )

    def _resolve_refs(self, table, keys):
        cache = getattr(self.segments, "page_resolutions", None)
        return resolve_refs(table, keys) if cache is None else cache.resolve(table, keys)

    def close(self):
        self._stack.close()


class MatrixBatchBindings:
    """Combine independent object bindings into one padded execution batch."""

    def __init__(self, readers, writers=None):
        self.readers, self.writers = tuple(readers), writers

    def read_page_table(self, keys, device):
        return self._page_table(self.readers, keys, device, write=False)

    def write_page_table(self, keys, device):
        if self.writers is None:
            raise RuntimeError("Read-only execution cannot provide write pages")
        return self._page_table(self.writers, keys, device, write=True)

    def _page_table(self, bindings, keys, device, *, write):
        if torch.device(device).type == "cuda":
            if len(bindings) == 1 and bindings[0] is not None:
                return (
                    bindings[0]
                    ._address_tensor(keys, device, write=write)
                    .view(1, len(keys))
                )
            # One output allocation, as in the old upload path. Padding writes
            # zeroes on device; non-padding rows copy the pool's metadata there.
            result = torch.empty(
                (len(bindings), len(keys)), dtype=torch.int64, device=device
            )
            for index, binding in enumerate(bindings):
                if binding is None:
                    result[index].zero_()
                else:
                    binding._address_tensor(
                        keys, device, write=write, out=result[index]
                    )
            return result
        addresses = []
        for binding in bindings:
            if binding is None:
                addresses.extend([0] * len(keys))
            else:
                addresses.extend(binding._addresses(keys, write=write))
        return torch.tensor(addresses, dtype=torch.int64, device=device).view(
            len(bindings), len(keys)
        )

    def mark_written(self, keys):
        if self.writers is None:
            raise RuntimeError("Read-only execution cannot mark writes")
        for binding in dict.fromkeys(x for x in self.writers if x is not None):
            transaction = binding.transaction
            transaction.mark_written_many(
                transaction.descriptors[key.matrix_id].region for key in keys
            )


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
            _DeferredCompletion() if runtime.pages.device.type == "cuda" else None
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
            event = _ImmediateCompletion()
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
