"""Opt-in D0 native layer grant, using the core's actual ProtectedWindow.

Caller must choose from the complete ready set before constructing this object.
Only cold, exclusive, single-slot state execution is supported. This accounts
managed HBM extents and logical work, not whole-model allocations or persistent
Host/SSD ownership. Unknown work freezes the coordinator; no implicit retry.
"""
from ..state_coordination import AllocationKey, PreparedReceipt, RetirementReceipt


def native_scope(coordinates):
    return repr(tuple(sorted(tuple(q) for q in coordinates)))


class NativeWindowAuthority:
    def __init__(self, coordinator, operation, *, revalidate, residency=None, input_versions=()):
        coordinator.validate_selection(operation)
        if not callable(revalidate):
            raise TypeError("snapshot revalidation callback required")
        self.coordinator = coordinator
        self.operation = operation
        self.revalidate = revalidate
        self.claim = self.key = self.window = self.grant = self.receipt = None
        self._bound = self._done = False
        self._event = 0
        self._pending = None
        self.residency = residency
        self.input_versions = frozenset(input_versions)
        self._authorized_versions = frozenset()
        self._last_hot_bytes = 0

    def validate_source(self, tx, snapshot, coordinates):
        op = self.operation
        if (self._bound or self._done or op.owner.transaction != tx.transaction_id
                or (tx.backing_tenant is not None and tx.backing_tenant != op.owner.tenant)
                or op.snapshot != snapshot.manifest_id
                or op.scope != native_scope(coordinates)):
            raise ValueError("native grant binding mismatch")
        self._bound = True

    def prepare(self, tx, coordinates, nbytes, alignment):
        from memt_stack.inference.runtime.tenancy import TenantQuotaError
        from memt_stack.matrix_memory.errors import DeviceOutOfMemory
        from memt_stack.matrix_memory.planning.completion import ProtectedWindow

        c, op = self.coordinator, self.operation
        c.validate_selection(op)
        pool = tx.runtime.device_pool
        if (not self._bound or self._done or op.owner.transaction != tx.transaction_id
                or op.scope != native_scope(coordinates) or self.window is not None
                or (self.residency is None and pool.stats().allocated_bytes)
                or tx.runtime.retain_backed_outputs
                or c.physical.budgets.get("hbm") != pool.capacity_bytes):
            raise ValueError("coordinated native window requires exclusive empty pool and bound scope")
        if self.residency is not None:
            self.residency.assert_tracked()
        # Preserve the full cold window. If resident usage or fragmentation
        # prevents preparation, evict before any GPU work and retry once.
        def allocate_window():
            self.claim = c.physical.reserve(op.owner, "hbm", nbytes)
            c.physical.begin_prepare(self.claim)
            try:
                self.window = ProtectedWindow(tx.runtime, nbytes, alignment=alignment, optional=True)
            except DeviceOutOfMemory:
                c.physical.cancel(self.claim, confirmed_no_allocation=True)
                self.claim = None
                raise
            except BaseException:
                c.physical.uncertain(self.claim)
                raise

        try:
            allocate_window()
        except (TenantQuotaError, DeviceOutOfMemory):
            if self.residency is None:
                raise
            self.residency.flush()
            allocate_window()
        buf = self.window.buffer
        self.key = AllocationKey("hbm", pool.pool_id, buf.allocation_id, buf.generation)
        if not pool.has_allocation(buf.allocation_id, buf.generation):
            c.physical.uncertain(self.claim)
            raise RuntimeError("native allocation missing")
        c.physical.materialize(PreparedReceipt(self.claim, op.owner, self.key, buf.byte_length))
        resident_inputs = ()
        if self.residency is not None:
            resident_inputs = tuple(
                (vid, record.claim)
                for vid, record in sorted(self.residency._resident.items())
                if vid in self.input_versions and record.owner.tenant == op.owner.tenant
            )
        self._authorized_versions = frozenset(vid for vid, _ in resident_inputs)
        self.window.authorized_input_versions = self._authorized_versions
        self.grant = c.authorize(op, (self.claim,), revalidated=self.revalidate(op),
                                 resident_inputs=resident_inputs)
        c.start(self.grant)
        return self.window

    def before_tile(self, tile):
        if self.grant is None or self._pending is not None:
            raise RuntimeError("native tile has no usable grant")
        # Semantic work units and logical payload traffic, not FLOPs or bus bytes.
        inputs = sum(p.byte_length for p in tile.input_pages)
        output = tile.output_bytes
        cuda = self.window.pool.device.startswith("cuda")
        work = (tile.output.size, inputs if cuda else 0, output if cuda else 0,
                0 if cuda else inputs + output, 0, output, 0, 0)
        if not self.coordinator.submit(self.grant, self._event, work):
            raise RuntimeError("duplicate native event")
        self._pending = work
        self._last_hot_bytes = self.window.hot_input_bytes

    def after_tile(self, tile):
        if self._pending is None or self.window.tile is not None:
            raise RuntimeError("unconfirmed native tile")
        hot = self.window.hot_input_bytes - self._last_hot_bytes
        total = sum(p.byte_length for p in tile.input_pages)
        if not 0 <= hot <= total or (hot and self.residency is None):
            raise RuntimeError("invalid resident input traffic")
        actual = list(self._pending)
        actual[1 if self.window.pool.device.startswith("cuda") else 3] -= hot
        self.coordinator.confirm(self.grant, self._event, tuple(actual))
        self._pending = None
        self._event += 1

    def finish(self):
        if self._pending is not None:
            raise RuntimeError("native tile still in flight")
        self.window.fence()
        self.coordinator.finish(self.grant, fenced=True)

    def _release(self):
        self.window.close()
        pool = self.window.pool
        if pool.has_allocation(self.key.extent, self.key.generation):
            raise RuntimeError("native window retirement unconfirmed")
        self.coordinator.physical.retire(
            RetirementReceipt(self.claim, self.operation.owner, self.key, True)
        )
        self.claim = None

    def retire(self):
        self._release()
        self.receipt = self.coordinator.settle(self.grant)
        self._done = True

    def abort(self):
        if self._done:
            return
        c = self.coordinator
        state = c.snapshot()["state"]
        try:
            if self.grant is not None:
                if state == "authorized":
                    c.cancel(self.grant)
                    self._release()
                    c.settle(self.grant)
                elif state in ("started", "retiring"):
                    c.unknown(self.grant)
                # Unknown claims remain charged even if core cleanup frees the extent.
            elif state == "selected":
                if self.claim is not None:
                    if c.physical.frozen:
                        return
                    c.physical.request_retirement(self.claim)
                    self._release()
                c.abandon(self.operation)
        except BaseException:
            if self.claim is not None:
                c.physical.uncertain(self.claim)
            raise
        finally:
            self._done = True
