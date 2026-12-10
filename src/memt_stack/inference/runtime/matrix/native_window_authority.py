"""Grant-bound protected single/double-slot execution.

All managed window and pinned staging allocations are reserved before start.
One Grant owns the in-flight events of a single transaction subset. Resident
inputs remain immutable. Unknown completion freezes every affected claim.
"""
from memt_stack.inference.runtime.tenancy import TenantQuotaError
from memt_stack.matrix_memory.errors import DeviceOutOfMemory

from ..state_coordination import AllocationKey, PreparedReceipt, RetirementReceipt


def native_scope(coordinates):
    return repr(tuple(sorted(tuple(q) for q in coordinates)))


class NativeWindowAuthority:
    def __init__(self, coordinator, operation, *, revalidate, residency=None, input_versions=(),
                 pipeline_depth=1, retain_output=False, group=None):
        if group is not None and group.coordinator is not coordinator:
            raise ValueError("foreign native grant group")
        self.group = group
        self.authorization = coordinator if group is None else group
        self.authorization.validate_selection(operation)
        if not callable(revalidate):
            raise TypeError("snapshot revalidation callback required")
        if type(pipeline_depth) is not int or pipeline_depth not in (1, 2, 4):
            raise ValueError("invalid coordinated pipeline depth")
        self.coordinator = coordinator
        self.operation = operation
        self.revalidate = revalidate
        self.pipeline_depth = pipeline_depth
        # 分配的窗口数可大于调度深度：多流图需要至少两批同时在飞来产生重叠。
        self.window_slots = pipeline_depth
        self.retain_output = retain_output
        self._outputs = {}
        self.grant = self.receipt = None
        self._bound = self._done = False
        self._prepared_inputs = None
        self._event = 0
        self._pending = {}
        self._resources = {}
        self.windows = []
        self.residency = residency
        self.input_versions = frozenset(input_versions)

    def validate_source(self, tx, snapshot, coordinates):
        op = self.operation
        if (self._bound or self._done or op.owner.transaction != tx.transaction_id
                or (tx.backing_tenant is not None and tx.backing_tenant != op.owner.tenant)
                or op.snapshot != snapshot.manifest_id
                or op.scope != native_scope(coordinates)):
            raise ValueError("native grant binding mismatch")
        self._bound = True

    def _allocate_window(self, tx, nbytes, alignment):
        from memt_stack.matrix_memory.planning.batch.completion import ProtectedWindow

        p, op = self.coordinator.physical, self.operation
        claim = p.reserve(op.owner, "hbm", nbytes)
        p.begin_prepare(claim)
        try:
            window = ProtectedWindow(tx.runtime, nbytes, alignment=alignment, optional=True)
        except DeviceOutOfMemory:
            p.cancel(claim, confirmed_no_allocation=True)
            raise
        except BaseException:
            p.uncertain(claim)
            raise
        buf = window.buffer
        pool = window.pool
        key = AllocationKey("hbm", pool.pool_id, buf.allocation_id, buf.generation)
        self._resources[claim] = (key, window)
        self.windows.append(window)
        if not pool.has_allocation(key.extent, key.generation):
            p.uncertain(claim)
            raise RuntimeError("native allocation missing")
        p.materialize(PreparedReceipt(claim, op.owner, key, buf.byte_length))
        return claim, window

    def _retire_resource(self, claim, *, selected=False):
        key, resource = self._resources[claim]
        p = self.coordinator.physical
        if selected:
            p.request_retirement(claim)
        resource.close()
        if key.pool == "hbm":
            if resource.pool.has_allocation(key.extent, key.generation):
                raise RuntimeError("native window retirement unconfirmed")
        elif not resource._closed or resource._slots or resource.active_bytes:
            raise RuntimeError("staging retirement unconfirmed")
        p.retire(RetirementReceipt(claim, self.operation.owner, key, True))
        del self._resources[claim]

    def _prepare_staging(self, execution, max_input, max_inputs, max_output, stream, *, slots=2):
        """Reserve each actual staging pool before allocating either one."""
        p, op = self.coordinator.physical, self.operation
        rt = execution.runtime
        if not rt.device_pool.device.startswith("cuda"):
            return False
        sizes = (("inputs", slots * max_input * max_inputs), ("outputs", slots * max_output))
        sizes = tuple((name, size) for name, size in sizes if size)
        total = sum(size for _, size in sizes)
        if total > rt.budget.pinned_bytes or total + p.snapshot()["pinned"] > p._pinned_cap:
            return False
        claims = []
        try:
            for name, size in sizes:
                claims.append((name, size, p.reserve(op.owner, "host", size, pinned=True)))
        except TenantQuotaError:
            for _, _, claim in claims:
                p.cancel(claim)
            return False
        except BaseException:
            for _, _, claim in claims:
                p.cancel(claim)
            raise
        for _, _, claim in claims:
            p.begin_prepare(claim)
        try:
            if not execution.open_staging(max_input, max_inputs, max_output, stream, slots=slots):
                # open_staging guarantees that all partial pools were closed.
                for _, _, claim in claims:
                    p.cancel(claim, confirmed_no_allocation=True)
                return False
            for name, size, claim in claims:
                pool = getattr(execution, name)
                key = AllocationKey("host", rt.runtime_id, str(id(pool)), claim)
                self._resources[claim] = (key, pool)
                if not pool.pin_memory or pool.capacity_bytes != size:
                    raise RuntimeError("staging allocation evidence mismatch")
                p.materialize(PreparedReceipt(claim, op.owner, key, pool.capacity_bytes))
            return True
        except BaseException:
            for _, _, claim in claims:
                p.uncertain(claim)
            raise

    def prepare_execution(self, tx, coordinates, nbytes, alignment, execution, *,
                          depth, max_input, max_inputs, max_output, stream):
        """Legacy single-Grant path; prepare physical extents before authorization."""
        if self.group is not None:
            raise RuntimeError("group windows require joint preparation")
        result = self.prepare_resources(
            tx, coordinates, nbytes, alignment, execution, depth=depth,
            max_input=max_input, max_inputs=max_inputs, max_output=max_output, stream=stream,
        )
        windows, inputs, outputs, valid = self.authorization_binding()
        c = self.coordinator
        self.grant = c.authorize(self.operation, windows, revalidated=valid,
                                 resident_inputs=inputs, candidate_outputs=outputs)
        c.start(self.grant)
        return result

    def prepare_resources(self, tx, coordinates, nbytes, alignment, execution, *,
                          depth, max_input, max_inputs, max_output, stream):
        """Prepare actual physical resources, without granting or launching work.

        Currently restricted to the existing single selection path. The caller
        must compensate through abort on any preparation or authorization error.
        """
        c, op = self.coordinator, self.operation
        if self.group is not None:
            raise RuntimeError("group windows require joint preparation")
        c.validate_selection(op)
        pool = tx.runtime.device_pool
        if (not self._bound or self._done or op.owner.transaction != tx.transaction_id
                or op.scope != native_scope(coordinates) or self.windows
                or (self.residency is None and pool.stats().allocated_bytes)
                or (tx.runtime.retain_backed_outputs and not self.retain_output)
                or (self.retain_output and self.residency is None)
                or c.physical.budgets.get("hbm") != pool.capacity_bytes):
            raise ValueError("coordinated native window requires bound scope and tracked pool")
        if self.residency is not None:
            self.residency.assert_tracked()
        while True:
            try:
                _, first = self._allocate_window(tx, nbytes, alignment)
                break
            except (TenantQuotaError, DeviceOutOfMemory) as exc:
                if self.residency is None or not self.residency.reclaim_one(
                    op.owner.tenant, protect=self.input_versions,
                    own_only=isinstance(exc, TenantQuotaError),
                ):
                    raise
        execution.windows.append(first)
        actual_depth = 1
        fallback = None
        if depth == 2 and self.pipeline_depth == 2:
            try:
                claim, second = self._allocate_window(tx, nbytes, alignment)
            except (TenantQuotaError, DeviceOutOfMemory):
                fallback = "second slot entitlement/allocation"
            else:
                execution.windows.append(second)
                if self._prepare_staging(execution, max_input, max_inputs, max_output, stream):
                    actual_depth = 2
                else:
                    self._retire_resource(claim, selected=True)
                    execution.windows.pop()
                    self.windows.pop()
                    fallback = "pinned staging entitlement/allocation"
        if self.retain_output:
            # CompletionReservation returns an unordered frozenset. Reserve
            # optional output extents in deterministic coordinate order.
            # Required windows and staging already own their entitlements;
            # never evict another page to retain a speculative output.
            import numpy as np

            ledger = c.physical
            for coordinate in sorted(tuple(q) for q in coordinates):
                # Leave claim slots for a subsequent two-window/two-staging
                # grant; optional retention must not exhaust claim metadata.
                if len(ledger._claims) >= ledger._max_claims - 4:
                    break
                size = tx.descriptor.page_valid_region(coordinate).size * np.dtype(tx.descriptor.dtype).itemsize
                record = self.residency.prepare_output(op, tx, coordinate, size, alignment)
                if record is not None:
                    self._outputs[coordinate] = record
            # An explicit map, even empty, prevents unaccounted allocation.
            for window in self.windows:
                window.authorized_outputs = {
                    coordinate: record.buffer for coordinate, record in self._outputs.items()
                }
        resident_inputs = ()
        if self.residency is not None:
            resident_inputs = tuple(
                (vid, record.claim)
                for vid, record in sorted(self.residency._resident.items())
                if vid in self.input_versions and record.owner.tenant == op.owner.tenant
            )
        versions = frozenset(vid for vid, _ in resident_inputs)
        for window in self.windows:
            window.authorized_input_versions = versions
        self._prepared_inputs = resident_inputs
        return actual_depth, fallback

    def prepare_group_window(self, tx, coordinates, nbytes, alignment):
        """One required cold window; the group caller audits the entire pool.

        No reclaim here. Both required windows must fit before optional
        candidates are prepared or either lane can launch.
        """
        if self.group is None:
            raise RuntimeError("native group selection required")
        op = self.operation
        self.group.validate_selection(op)
        pool = tx.runtime.device_pool
        if (not self._bound or self._done
                or self._prepared_inputs is not None
                or op.owner.transaction != tx.transaction_id
                or op.owner.worker_epoch != tx.runtime.runtime_id
                or op.scope != native_scope(coordinates)
                or self.residency is not tx.runtime.device_residency._residency_authority
                or self.coordinator.physical.budgets.get("hbm") != pool.capacity_bytes):
            raise ValueError("group native window binding mismatch")
        # A group lane may keep up to pipeline_depth Pages in flight. All
        # windows share the same authorized input/output sets.
        windows = []
        for _ in range(self.window_slots):
            try:
                _, window = self._allocate_window(tx, nbytes, alignment)
            except (TenantQuotaError, DeviceOutOfMemory):
                # Deep pipelines degrade to the windows the pool can hold.
                if not windows:
                    raise
                break
            window.authorized_input_versions = frozenset()
            window.authorized_outputs = {}
            windows.append(window)
        self._prepared_inputs = ()
        return windows[0]

    def bind_group_inputs(self, used_claims):
        """Bind only exact same-tenant resident versions, once across the group."""
        if self.group is None or self._prepared_inputs != () or self.grant is not None:
            raise RuntimeError("group inputs require prepared window")
        self.group.validate_selection(self.operation)
        if self.residency is None:
            return
        tenant = self.operation.owner.tenant
        records = tuple(
            (vid, record.claim) for vid, record in sorted(self.residency._resident.items())
            if vid in self.input_versions and record.owner.tenant == tenant
            and record.claim not in used_claims
        )
        used_claims.update(claim for _, claim in records)
        self._prepared_inputs = records
        for window in self.windows:
            window.authorized_input_versions = frozenset(vid for vid, _ in records)

    def prepare_group_output(self, tx, coordinate, alignment):
        """Reserve optional candidates only after all required extents fit."""
        if not self.retain_output or self.residency is None:
            return
        if self.group is None or self.grant is not None or self._prepared_inputs is None:
            raise RuntimeError("candidate requires prepared group window")
        self.group.validate_selection(self.operation)
        if not tx.runtime.retain_backed_outputs:
            raise ValueError("runtime candidate retention is disabled")
        if coordinate in self._outputs:
            raise ValueError("duplicate group candidate coordinate")
        ledger = self.coordinator.physical
        if len(ledger._claims) >= ledger._max_claims - 4:
            return
        size = tx.descriptor.page_valid_region(coordinate).size * tx.descriptor.itemsize
        record = self.residency.prepare_output(
            self.operation, tx, coordinate, size, alignment, group=self.group,
        )
        if record is not None:
            self._outputs[coordinate] = record
            for window in self.windows:
                window.authorized_outputs[coordinate] = record.buffer

    def compensate_prepared(self):
        """Compensate pre-launch resources without abandoning other lanes."""
        errors = []
        for claim in tuple(self._resources):
            try:
                if self.coordinator.physical._claims[claim].state == "quarantine":
                    self._resources[claim][1].close()
                else:
                    self._retire_resource(claim, selected=True)
            except BaseException as exc:
                self.coordinator.physical.uncertain(claim)
                errors.append(exc)
        try:
            self._release_outputs()
        except BaseException as exc:
            errors.append(exc)
        if errors:
            raise BaseExceptionGroup("native preparation compensation failed", errors)
        self._done = True

    def authorization_binding(self):
        """Return the real claim identities and freshly revalidate the source.

        Shape matches GrantGroup.authorize bindings; this does not itself
        authorize, start, or change ownership of any claim.
        """
        if self._prepared_inputs is None or self.grant is not None or self._done:
            raise RuntimeError("native resources not awaiting authorization")
        self.authorization.validate_selection(self.operation)
        return (tuple(self._resources), self._prepared_inputs,
                tuple(r.claim for r in self._outputs.values()),
                self.revalidate(self.operation))

    def before_tile(self, tile, window):
        if self.grant is None or window not in self.windows or window in self._pending:
            raise RuntimeError("native tile has no usable grant")
        inputs = sum(p.byte_length for p in tile.input_pages)
        output = tile.output_bytes
        cuda = window.pool.device.startswith("cuda")
        work = (tile.output.size, inputs if cuda else 0, output if cuda else 0,
                0 if cuda else inputs + output, 0, output, 0, 0)
        seq = self._event
        if not self.authorization.submit(self.grant, seq, work):
            raise RuntimeError("duplicate native event")
        self._event += 1
        self._pending[window] = (seq, tile.coordinate, work, window.hot_input_bytes, inputs)

    def after_tile(self, window):
        if window not in self._pending or window.tile is not None:
            raise RuntimeError("unconfirmed native tile")
        seq, _, work, previous, total = self._pending[window]
        hot = window.hot_input_bytes - previous
        if not 0 <= hot <= total or (hot and self.residency is None):
            raise RuntimeError("invalid resident input traffic")
        actual = list(work)
        actual[1 if window.pool.device.startswith("cuda") else 3] -= hot
        self.authorization.confirm(self.grant, seq, tuple(actual))
        del self._pending[window]
        return total - hot

    def finish(self):
        if self._pending:
            raise RuntimeError("native tile still in flight")
        for window in self.windows:
            window.fence()
        self.authorization.finish(self.grant, fenced=True)

    def _release_outputs(self):
        # Handoff removes the extent from ResidencyAuthority._outputs;
        # release_output is then a no-op for that record. Continue draining
        # independent unused outputs even if one cleanup fails.
        errors = []
        for coordinate, record in tuple(self._outputs.items()):
            try:
                self.residency.release_output(record)
            except BaseException as exc:
                if record.claim in self.coordinator.physical._claims:
                    self.coordinator.physical.uncertain(record.claim)
                errors.append(exc)
            else:
                del self._outputs[coordinate]
        if errors:
            raise BaseExceptionGroup("candidate output cleanup failed", errors)

    def retire(self):
        for claim in tuple(self._resources):
            self._retire_resource(claim)
        self._release_outputs()
        self.receipt = self.authorization.settle(self.grant)
        self._done = True

    def abort(self):
        if self.group is not None:
            raise RuntimeError("group abort requires joint cleanup")
        if self._done:
            return
        c = self.coordinator
        state = c.snapshot()["state"]
        try:
            if self.grant is not None:
                if state == "authorized":
                    c.cancel(self.grant)
                    self.retire()
                elif state in ("started", "retiring"):
                    c.unknown(self.grant)
                    self._release_outputs()
                # Physical cleanup never implies retirement of unknown work.
            elif state == "selected" and not c.physical.frozen:
                for claim in tuple(self._resources):
                    self._retire_resource(claim, selected=True)
                self._release_outputs()
                c.abandon(self.operation)
        except BaseException:
            for claim in tuple(self._resources):
                c.physical.uncertain(claim)
            raise
        finally:
            self._done = True
