"""Single-ready-sample D0 service dispatch over actual managed state windows.

SGLang owns the ready-batch decision. This provider deliberately does not claim
cross-request fairness: exactly one already admitted sample is eligible here.
Model projections and temporary tensors outside DevicePool are not charged.
"""
from ..state_coordination import Operation, Owner
from .matrix_memory_window_provider import MatrixMemoryWindowProvider, WindowRequest
from .native_window_authority import NativeWindowAuthority, native_scope


class NativeDispatch:
    def __init__(self, coordinator, step, request, prepared, binding, sessions,
                 *, write_operation=None, pipeline_depth=1, retain_output=False):
        self.coordinator = coordinator
        self.step = step
        self.request = request
        self.prepared = prepared
        self.binding = binding
        self.sessions = sessions
        self.write_operation = write_operation
        self.pipeline_depth = pipeline_depth
        self.retain_output = retain_output
        self._sequence = 0
        self.query_provider = None

    def _revalidate(self, reader):
        r, b, sessions = self.request, self.binding, self.sessions
        if (self.step._closed or self.step._failed
                or sessions.requests.get(r.rid) is not self.prepared
                or self.prepared.complete
                or sessions.incarnations.get(r.session) != self.prepared.incarnation
                or reader.snapshot.closed
                or reader.object_id != b.slot_id):
            return False
        record = sessions.states.inspect(b.handle)
        if (record.external_slot is None
                or record.external_slot.slot_id != b.slot_id
                or record.external_slot.generation != b.slot_generation
                or record.content_version != b.content_version
                or self.step.pool._slot(b.slot_id).manifest_id != reader.snapshot.manifest_id
                or record.tenant_id not in self.coordinator.physical.tenants):
            return False
        if r.operation == "commit":
            txn = sessions.transactions.get(r.session)
            if txn is None or txn.candidate != b.write_handle:
                return False
            target = sessions.states.inspect(b.write_handle)
            return (target.pending == self.write_operation
                    and target.external_slot is not None
                    and target.external_slot.slot_id == b.write_slot_id
                    and target.external_slot.generation == b.write_slot_generation
                    and target.tenant_id == record.tenant_id)
        return sessions.sessions.get(r.session) == b.handle

    def _operation(self, reader, coordinates, work, *, provider, transaction):
        if not self._revalidate(reader):
            raise RuntimeError("Native request binding is stale")
        record = self.sessions.states.inspect(self.binding.handle)
        owner = Owner(
            record.tenant_id, self.request.session, str(self.prepared.incarnation),
            transaction, self.step.pool.runtime.runtime_id, provider,
            str(self.binding.handle.state_id), self.request.rid,
        )
        seq = self._sequence
        self._sequence += 1
        return Operation(owner, f"{self.request.rid}:{seq}", reader.snapshot.manifest_id,
                         native_scope(coordinates), work, seq)

    def authorize_update(self, writer, plan, coordinates):
        reader = self.step._readers[self.step._source]
        rt = self.step.pool.runtime
        residency = rt.device_residency._residency_authority
        if residency is not None:
            residency.assert_tracked()
        cuda = rt.device_pool.device.startswith("cuda")
        counts = [0] * 8
        input_versions = set()
        for coordinate in coordinates:
            tile = plan.tile(coordinate)
            inputs = sum(p.byte_length for p in tile.input_pages)
            input_versions.update(p.page_version_id for p in tile.input_pages)
            output = tile.output_bytes
            work = (tile.output.size, inputs if cuda else 0, output if cuda else 0,
                    0 if cuda else inputs + output, 0, output, 0, 0)
            for i, n in enumerate(work):
                counts[i] += n
        op = self._operation(reader, coordinates, tuple(counts),
                             provider="native-update", transaction=writer.transaction.transaction_id)
        if self.coordinator.choose((op,)) != op:
            raise RuntimeError("Native update not selected")
        return NativeWindowAuthority(
            self.coordinator, op, revalidate=lambda candidate: candidate == op and self._revalidate(reader),
            residency=residency, input_versions=input_versions,
            pipeline_depth=self.pipeline_depth, retain_output=self.retain_output,
        )

    def group_operation(self, writer, plan, coordinates, sequence):
        """Build one group-eligible native update Operation for a layer subset.

        The caller must already have selected a GrantGroup with this Operation.
        Work is the logical layer-summary cost used for deficit accounting; it
        is not a physical byte claim.
        """
        reader = self.step._readers[self.step._source]
        if not self._revalidate(reader):
            raise RuntimeError("Native request binding is stale")
        record = self.sessions.states.inspect(self.binding.handle)
        cuda = self.step.pool.runtime.device_pool.device.startswith("cuda")
        counts = [0] * 8
        for coordinate in coordinates:
            tile = plan.tile(coordinate)
            inputs = sum(p.byte_length for p in tile.input_pages)
            output = tile.output_bytes
            work = (tile.output.size, inputs if cuda else 0, output if cuda else 0,
                    0 if cuda else inputs + output, 0, output, 0, 0)
            for i, n in enumerate(work):
                counts[i] += n
        owner = Owner(
            record.tenant_id, self.request.session, str(self.prepared.incarnation),
            writer.transaction.transaction_id, self.step.pool.runtime.runtime_id,
            "native-update", str(self.binding.handle.state_id), self.request.rid,
        )
        return Operation(owner, f"{self.request.rid}:group:{sequence}",
                         reader.snapshot.manifest_id, native_scope(coordinates),
                         tuple(counts), sequence)

    def group_authority(self, operation, group):
        """Bind one selected group lane to a fresh WindowAuthority."""
        reader = self.step._readers[self.step._source]
        rt = self.step.pool.runtime
        residency = rt.device_residency._residency_authority
        if residency is not None:
            residency.assert_tracked()
        return NativeWindowAuthority(
            self.coordinator, operation, group=group,
            revalidate=lambda candidate: candidate == operation and self._revalidate(reader),
            residency=residency, pipeline_depth=self.pipeline_depth,
            retain_output=self.retain_output,
        )

    def query_head(self, reader, matrix_id, callback, stream):
        if self.request.operation != "query":
            raise ValueError("Query dispatch requires a query request")
        backend = self.step.pool
        rt = backend.runtime
        head = backend._heads[matrix_id]
        coordinate = (head.start // (head.rows * head.columns),)
        elements = head.rows * head.columns
        nbytes = 4 * elements
        cuda = rt.device_pool.device.startswith("cuda")
        residency = rt.device_residency._residency_authority
        if residency is not None:
            from dataclasses import replace

            from memt_stack.inference.runtime.tenancy import TenantQuotaError
            from memt_stack.matrix_memory.errors import DeviceOutOfMemory

            if not self._revalidate(reader):
                raise RuntimeError("Native request binding is stale")
            handle = backend._slot(reader.object_id).handle
            with rt._metadata_lock:
                version = handle._resolve_page_version(coordinate, reader.snapshot)
            tenant = self.sessions.states.inspect(self.binding.handle).tenant_id
            while True:
                try:
                    rt.device_residency.prefetch(version)
                    cached = True
                    break
                except (TenantQuotaError, DeviceOutOfMemory) as exc:
                    if not residency.reclaim_one(
                        tenant, protect=(version.page_version_id,),
                        own_only=isinstance(exc, TenantQuotaError),
                    ):
                        cached = False
                        break
            if cached:
                op = self._operation(
                    reader, (coordinate,), (elements, 0, 0, 0, 0, 0, 0, 0),
                    provider="native-query-resident", transaction=f"query:{self.request.rid}",
                )
                op = replace(op, scope=version.page_version_id)
                return residency.read(
                    op, version, lambda view: callback(view.reshape(head.rows, head.columns)),
                    stream=stream,
                    revalidate=lambda candidate: candidate == op and self._revalidate(reader),
                )
        if self.query_provider is None:
            self.query_provider = MatrixMemoryWindowProvider(
                rt, self.coordinator, provider_id="native-query", residency=residency,
            )
        provider = self.query_provider
        op = self._operation(
            reader, (coordinate,), (elements, nbytes if cuda else 0, 0,
                                    0 if cuda else nbytes, 0, 0, 0, 0),
            provider=provider.provider_id, transaction=f"query:{self.request.rid}",
        )

        def execute(selected, io):
            handle = backend._slot(reader.object_id).handle
            with handle.lease_page(coordinate, snapshot=reader.snapshot,
                                   owner="coordinated-query") as page:
                payload = page.read().tobytes(order="C")
            if len(payload) != nbytes:
                raise RuntimeError("Query page payload differs from declared geometry")
            io.write(payload)
            del payload

            def kernel(lease, active_stream):
                callback(lease.view("float32", (head.rows, head.columns), 0))

            io.compute(elements, kernel, stream=stream)

        return provider.run(
            (WindowRequest(op, nbytes, rt.device_pool.alignment),), execute,
            revalidate=lambda candidate: candidate == op and self._revalidate(reader),
        )

    def close(self):
        if self.query_provider is not None and self.query_provider._buffer is not None:
            self.query_provider.close_failed_window()
