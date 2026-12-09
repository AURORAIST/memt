"""U4.1b synchronous resident PageVersion ownership.

Use the existing GMMR PageResidencyManager, not a parallel cache. Each
physical replica has one entitlement claim from allocation to confirmed
retirement. GPU execution authorization is still separate (U4.1c).
"""
from dataclasses import dataclass

from memt_stack.matrix_memory.errors import DeviceOutOfMemory

from ..state_coordination import AllocationKey, Owner, PreparedReceipt, RetirementReceipt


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
            buffer.write(payload)
            self._resident[vid] = record
            del self._failed[vid]
            return buffer
        except BaseException:
            self.ledger.uncertain(claim)
            # Never refund unknown upload work or drop the only buffer owner.
            raise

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
