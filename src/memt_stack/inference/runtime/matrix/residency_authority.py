"""U4.1b synchronous resident PageVersion ownership.

Use the existing GMMR PageResidencyManager, not a parallel cache. Each
physical replica has one entitlement claim from allocation to confirmed
retirement. GPU execution authorization is still separate (U4.1c).
"""
from dataclasses import dataclass

from memt_stack.matrix_memory.errors import DeviceOutOfMemory

from ..state_coordination import AllocationKey, Operation, Owner, PreparedReceipt, RetirementReceipt


@dataclass
class _Resident:
    claim: int
    owner: Owner
    buffer: object
    key: AllocationKey


class ResidencyAuthority:
    def __init__(self, runtime, coordinator):
        self.runtime = runtime
        self.coordinator = coordinator
        self.pool = runtime.device_pool
        self.ledger = coordinator.physical
        if (self.ledger.budgets.get("hbm") != self.pool.capacity_bytes
                or runtime._backing_limits is None
                or set(runtime._backing_limits) != self.ledger.tenants):
            raise ValueError("resident authority requires matching HBM and backing identities")
        self._resident = {}
        self._failed = {}

    def allocate(self, version, payload, allocate):
        vid = version.page_version_id
        if vid in self._resident or vid in self._failed:
            raise RuntimeError("duplicate resident version ownership")
        if self.coordinator.frozen or self.coordinator.snapshot()["state"] != "idle":
            raise RuntimeError("resident fill requires an idle coordinator")
        tenant = self.runtime.disk_store.tenant_for_page(vid)
        if tenant not in self.ledger.tenants:
            raise ValueError("PageVersion has no trusted backing tenant")
        # Version identity is stable across same-tenant clones. Charge physical
        # residency to the backing owner, not a transient requesting session.
        owner = Owner(tenant, "residency", "1", "immutable-page",
                      self.runtime.runtime_id, "page-residency",
                      vid, vid)
        claim = self.ledger.reserve(owner, "hbm", int(payload.nbytes), role="resident")
        self.ledger.begin_prepare(claim)
        try:
            buffer = allocate()
        except DeviceOutOfMemory:
            self.ledger.cancel(claim, confirmed_no_allocation=True)
            raise
        except BaseException:
            self.ledger.uncertain(claim)
            raise
        key = AllocationKey("hbm", self.pool.pool_id, buffer.allocation_id, buffer.generation)
        record = _Resident(claim, owner, buffer, key)
        # Keep an owning reference before any operation that can fail.
        self._failed[vid] = record
        try:
            if not self.pool.has_allocation(key.extent, key.generation):
                raise RuntimeError("resident extent missing")
            self.ledger.materialize(PreparedReceipt(claim, owner, key, buffer.byte_length))
            # Separate upload service from later read service. Preparation
            # allocated real bytes, but the transfer itself has not yet run.
            cuda = self.pool.device.startswith("cuda")
            size = buffer.byte_length
            work = (0, size if cuda else 0, 0, 0 if cuda else size, 0, 0, 0, 0)
            op = Operation(owner, f"upload:{claim}", vid, vid, work, claim)
            coordinator = self.coordinator
            coordinator.choose((op,))
            grant = coordinator.authorize_resident(op, claim, version_id=vid, revalidated=True)
            coordinator.start(grant)
            try:
                coordinator.submit(grant, 0, work)
                buffer.write(payload)
                coordinator.confirm(grant, 0, work)
                coordinator.finish(grant, fenced=True)
                coordinator.settle(grant)
            except BaseException:
                if coordinator.snapshot()["state"] in ("started", "retiring"):
                    coordinator.unknown(grant)
                raise
            self._resident[vid] = record
            del self._failed[vid]
            return buffer
        except BaseException:
            self.ledger.uncertain(claim)
            # Never refund unknown upload work or drop the only buffer owner.
            raise

    def assert_tracked(self):
        accounted = sum(record.buffer.byte_length for record in self._resident.values())
        active = self.ledger.snapshot()["pools"]["hbm"]["active"]
        if self._failed or accounted != active or accounted != self.pool.stats().allocated_bytes:
            raise RuntimeError("untracked or uncertain resident HBM allocation")

    def flush(self):
        """Conservative transition back to the existing cold-update provider."""
        self.assert_tracked()
        manager = self.runtime.device_residency
        for vid, _ in manager._lru_snapshot():
            manager.evict(vid)
        self.assert_tracked()
        if self._resident:
            raise RuntimeError("resident flush incomplete")

    def read(self, op, version, callback, *, stream=None, revalidate):
        """Use the real manager lease while one resident Grant is active."""
        vid = version.page_version_id
        record = self._resident[vid]
        if (record.owner.tenant != op.owner.tenant
                or not self.pool.has_allocation(record.key.extent, record.key.generation)):
            raise RuntimeError("resident extent identity mismatch")
        manager = self.runtime.device_residency
        lease = manager.try_lease_valid(version, owner="coordinated-resident-query")
        if lease is None:
            raise RuntimeError("resident page disappeared before grant")
        c = self.coordinator
        grant = None
        try:
            c.choose((op,))
            try:
                grant = c.authorize_resident(op, record.claim, version_id=vid,
                                             revalidated=revalidate(op))
            except BaseException:
                c.abandon(op)
                raise
            c.start(grant)
            c.submit(grant, 0, op.upper)
            with lease.use_on(stream):
                callback(lease.view())
            lease.close(wait=True)
            manager.reap(wait=True)
            if self.pool.has_lease(lease._device_lease.lease_id):
                raise RuntimeError("resident read fence unconfirmed")
            c.confirm(grant, 0, op.upper)
            c.finish(grant, fenced=True)
            return c.settle(grant)
        except BaseException:
            if grant is not None:
                state = c.snapshot()["state"]
                if state in ("started", "retiring"):
                    c.unknown(grant)
                elif state == "authorized":
                    c.cancel(grant)
                    c.settle(grant)
            raise
        finally:
            # Manager retains any deferred physical lease on failed fencing.
            lease.close(wait=True)
            manager.reap(wait=True)

    def retire(self, version_id, buffer):
        record = self._resident[version_id]
        if record.buffer is not buffer:
            raise RuntimeError("wrong resident extent")
        if self.pool.has_allocation(record.key.extent, record.key.generation):
            raise RuntimeError("resident extent retirement not confirmed")
        self.ledger.request_retirement(record.claim)
        self.ledger.retire(RetirementReceipt(record.claim, record.owner, record.key, True))
        del self._resident[version_id]

    def close_failed_uploads(self):
        """Fence physical resources; unknown claims remain quarantined.

        Recovery must rebuild coordination before the worker accepts work.
        """
        if not self.ledger.frozen:
            raise RuntimeError("no quarantined residency")
        self.pool._synchronize_device_after_event_error()
        for vid, record in tuple(self._failed.items()):
            record.buffer.close()
            self.pool.reap(wait=True)
            if self.pool.has_allocation(record.key.extent, record.key.generation):
                raise RuntimeError("failed resident extent remains owned")
            del self._failed[vid]
