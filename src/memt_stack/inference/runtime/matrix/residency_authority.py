"""U4.1b synchronous resident PageVersion ownership.

Use the existing GMMR PageResidencyManager, not a parallel cache. Each
physical replica has one entitlement claim from allocation to confirmed
retirement. GPU execution authorization is still separate (U4.1c).
"""
from dataclasses import dataclass

from memt_stack.inference.runtime.tenancy import TenantQuotaError
from memt_stack.matrix_memory.errors import DeviceOutOfMemory

from ..state_coordination import AllocationKey, Operation, Owner, PreparedReceipt, RetirementReceipt


@dataclass
class _Resident:
    claim: int
    owner: Owner
    buffer: object
    key: AllocationKey


def audit_prepared_windows(runtime, ledger, prepared_windows, expected, claims):
    """Extend a quiescent residency inventory with exact prepared windows.

    Caller holds the manager, ledger and allocator locks. Only unbound,
    unleased HBM windows are accepted; never infer identity from byte totals.
    """
    pool = runtime.device_pool
    for claim_id, key, window, owner in prepared_windows:
        buffer = window.buffer
        claim = ledger._claims.get(claim_id)
        allocation = pool._allocations.get(key.extent)
        if (window.runtime is not runtime or window.pool is not pool
                or window.tile is not None or window.lease is not None
                or buffer.closed or buffer.pool_id != pool.pool_id
                or key.pool != "hbm" or key.epoch != pool.pool_id
                or key.extent != buffer.allocation_id
                or key.generation != buffer.generation
                or allocation is None or allocation.generation != buffer.generation
                or allocation.length != buffer.byte_length
                or allocation.offset != buffer.offset
                or claim is None or claim.owner != owner or claim.role != "window"
                or claim.pool != "hbm" or claim.state != "active"
                or claim.grant is not None or claim.holders
                or claim.nbytes != buffer.byte_length or claim.allocation != key
                or ledger._allocations.get(key) != claim_id
                or claim_id in claims or key.extent in expected):
            raise RuntimeError("untracked or uncertain prepared HBM allocation")
        claims.add(claim_id)
        expected[key.extent] = buffer.byte_length


def assert_hbm_inventory(runtime, ledger, expected, claims):
    pool = runtime.device_pool
    if (set(expected) != set(pool._allocations)
            or claims != {key for key, claim in ledger._claims.items()
                          if claim.pool == "hbm"}
            or sum(expected.values()) != pool.stats().allocated_bytes):
        raise RuntimeError("untracked or uncertain resident HBM allocation")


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
        self._outputs = {}
        self._candidates = {}
        self._borrow_lease_manager = None

    def attach_borrow_lease_manager(self, manager):
        """Attach MemT's lease authority before borrower reads are admitted."""
        if not callable(getattr(manager, "begin_access", None)) or not callable(
            getattr(manager, "end_access", None)
        ):
            raise TypeError("borrow lease manager must expose begin_access/end_access")
        if getattr(manager, "registry", None) is None:
            raise ValueError("borrow lease manager must share the tenant resource registry")
        if self._borrow_lease_manager is not None and self._borrow_lease_manager is not manager:
            raise ValueError("a different borrow lease manager is already attached")
        self._borrow_lease_manager = manager
        return manager

    def prepare_output(self, op, tx, coordinate, size, alignment, *, group=None):
        """Optional output extent reserved before the current Grant starts."""
        if group is not None and group.coordinator is not self.coordinator:
            raise ValueError("foreign candidate group")
        (self.coordinator if group is None else group).validate_selection(op)
        if op.owner.transaction != tx.transaction_id or op.owner.tenant != tx.backing_tenant:
            raise RuntimeError("candidate transaction owner mismatch")
        p = self.ledger
        try:
            claim = p.reserve(op.owner, "hbm", size, role="candidate")
        except TenantQuotaError:
            return None
        p.begin_prepare(claim)
        try:
            buf = self.pool.allocate(size, owner="coordinated-candidate", alignment=alignment)
        except DeviceOutOfMemory:
            p.cancel(claim, confirmed_no_allocation=True)
            return None
        except BaseException:
            p.uncertain(claim)
            raise
        key = AllocationKey("hbm", self.pool.pool_id, buf.allocation_id, buf.generation)
        record = _Resident(claim, op.owner, buf, key)
        self._outputs[buf.allocation_id] = (tuple(coordinate), record)
        try:
            if not self.pool.has_allocation(key.extent, key.generation):
                raise RuntimeError("candidate allocation missing")
            p.materialize(PreparedReceipt(claim, op.owner, key, buf.byte_length))
        except BaseException:
            p.uncertain(claim)
            raise
        return record

    def validate_candidate(self, key, buffer):
        entry = self._outputs.get(buffer.allocation_id)
        if entry is None:
            return False
        coord, record = entry
        return (record.buffer is buffer and coord == key.coordinate
                and record.owner.transaction == key.transaction_id
                and self.coordinator.candidate_is_authorized(record.claim, record.owner))

    def retained(self, key, buffer):
        coord, record = self._outputs.pop(buffer.allocation_id)
        if coord != key.coordinate or buffer.generation != record.key.generation:
            self.ledger.uncertain(record.claim)
            raise RuntimeError("candidate handoff mismatch")
        record.buffer = buffer
        self._candidates[key] = record

    def release_output(self, record):
        """Unused output is cold-retired after all submitted work fences."""
        if record.buffer.allocation_id not in self._outputs:
            return  # manager now owns it
        claim = self.ledger._claims[record.claim]
        if claim.grant is not None and claim.state != "quarantine":
            raise RuntimeError("output still grant-bound")
        record.buffer.close()
        self.pool.reap(wait=True)
        if self.pool.has_allocation(record.key.extent, record.key.generation):
            raise RuntimeError("output retirement unconfirmed")
        if claim.state != "quarantine":
            self.ledger.request_retirement(record.claim)
            self.ledger.retire(RetirementReceipt(record.claim, record.owner, record.key, True))
        del self._outputs[record.buffer.allocation_id]

    def discard_candidate(self, key, buffer):
        record = self._candidates[key]
        if record.buffer is not buffer or self.pool.has_allocation(record.key.extent, record.key.generation):
            raise RuntimeError("candidate retirement unconfirmed")
        claim = self.ledger._claims[record.claim]
        if claim.state != "quarantine":
            self.ledger.request_retirement(record.claim)
            self.ledger.retire(RetirementReceipt(record.claim, record.owner, record.key, True))
        del self._candidates[key]

    def adopt(self, key, page, buffer):
        record = self._candidates[key]
        vid = page.page_version_id
        if (record.buffer is not buffer or vid in self._resident
                or self.runtime.disk_store.tenant_for_page(vid) != record.owner.tenant
                or not self.pool.has_allocation(record.key.extent, record.key.generation)):
            raise RuntimeError("candidate publication identity mismatch")
        owner = Owner(record.owner.tenant, "residency", "1", "immutable-page",
                      self.runtime.runtime_id, "page-residency", vid, vid)
        self.ledger.adopt_candidate(record.claim, record.owner, owner)
        record.owner = owner
        self._resident[vid] = record
        del self._candidates[key]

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

    def assert_tracked(self, *, prepared_windows=(), prepared_outputs=()):
        """At a pre-launch boundary, match identities, not just total bytes.

        No concurrent allocations are permitted by the worker's execution
        lock. Acquire manager, physical ledger and allocator locks in order.
        """
        manager = self.runtime.device_residency
        with manager._lock, self.ledger._lock, self.pool._lock:
            def fail():
                raise RuntimeError("untracked or uncertain resident HBM allocation")

            if self._failed or self.ledger.frozen:
                fail()
            prepared_outputs = tuple(prepared_outputs)
            output_ids = [record.buffer.allocation_id for _, record in prepared_outputs]
            if len(set(output_ids)) != len(output_ids) or set(output_ids) != set(self._outputs):
                fail()
            if (set(self._resident) != set(manager._records)
                    or set(self._candidates) != set(manager._backed_candidates)):
                fail()
            expected = {}
            claims = set()
            for role, records, physical in (
                ("resident", self._resident, manager._records),
                ("candidate", self._candidates, manager._backed_candidates),
            ):
                for identity, record in records.items():
                    buffer = record.buffer
                    claim = self.ledger._claims.get(record.claim)
                    allocation = self.pool._allocations.get(record.key.extent)
                    if (physical[identity].buffer is not buffer
                            or buffer.closed or buffer.pool_id != self.pool.pool_id
                            or record.key.pool != "hbm" or record.key.epoch != self.pool.pool_id
                            or record.key.extent != buffer.allocation_id
                            or record.key.generation != buffer.generation
                            or allocation is None or allocation.generation != buffer.generation
                            or allocation.length != buffer.byte_length
                            or allocation.offset != buffer.offset
                            or claim is None or claim.owner != record.owner
                            or claim.role != role or claim.pool != "hbm"
                            or claim.state != "active" or claim.grant is not None
                            or claim.holders or claim.nbytes != buffer.byte_length
                            or claim.allocation != record.key
                            or self.ledger._allocations.get(record.key) != record.claim
                            or record.claim in claims or record.key.extent in expected):
                        fail()
                    claims.add(record.claim)
                    expected[record.key.extent] = buffer.byte_length
            for coordinate, record in prepared_outputs:
                buffer, key = record.buffer, record.key
                entry = self._outputs.get(buffer.allocation_id)
                claim = self.ledger._claims.get(record.claim)
                allocation = self.pool._allocations.get(key.extent)
                if (entry is None or entry[0] != coordinate or entry[1] is not record
                        or buffer.closed or buffer.pool_id != self.pool.pool_id
                        or key.pool != "hbm" or key.epoch != self.pool.pool_id
                        or key.extent != buffer.allocation_id or key.generation != buffer.generation
                        or allocation is None or allocation.generation != buffer.generation
                        or allocation.length != buffer.byte_length or allocation.offset != buffer.offset
                        or claim is None or claim.owner != record.owner or claim.role != "candidate"
                        or claim.pool != "hbm" or claim.state != "active" or claim.grant is not None
                        or claim.holders or claim.nbytes != buffer.byte_length or claim.allocation != key
                        or self.ledger._allocations.get(key) != record.claim
                        or record.claim in claims or key.extent in expected):
                    fail()
                claims.add(record.claim)
                expected[key.extent] = buffer.byte_length
            audit_prepared_windows(self.runtime, self.ledger, prepared_windows, expected, claims)
            assert_hbm_inventory(self.runtime, self.ledger, expected, claims)

    @staticmethod
    def resource_id_for(record):
        """Stable, generation-qualified identity for one physical HBM extent."""
        key = record.key
        return f"hbm/{key.epoch}/{key.extent}/{key.generation}"

    def resident_inventory(self):
        """Return exact resident PageVersion-to-extent ownership evidence."""
        self.assert_tracked()
        manager = self.runtime.device_residency
        with manager._lock, self.ledger._lock, self.pool._lock:
            inventory = []
            for version_id, resident in sorted(self._resident.items()):
                replica = manager._records.get(version_id)
                claim = self.ledger._claims.get(resident.claim)
                if replica is None or claim is None:
                    raise RuntimeError("resident ownership inventory is incomplete")
                allocation = self.pool._allocations.get(resident.key.extent)
                if (
                    allocation is None
                    or allocation.generation != resident.key.generation
                    or allocation.length != resident.buffer.byte_length
                    or replica.buffer is not resident.buffer
                ):
                    raise RuntimeError("resident physical extent identity changed")
                inventory.append({
                    "resource_id": self.resource_id_for(resident),
                    "page_version_id": version_id,
                    "tenant_id": resident.owner.tenant,
                    "tier": "hbm",
                    "nbytes": resident.buffer.byte_length,
                    "generation": resident.key.generation,
                    "active": replica.active_leases > 0,
                    "locked": bool(claim.holders or claim.grant is not None),
                    "in_flight": bool(claim.grant is not None),
                    "state_unknown": claim.state != "active" or self.ledger.frozen,
                    "last_access_ns": 0,
                    "access_count": 0,
                    "rebuild_cost_ns": None,
                })
            return tuple(inventory)

    def reclaim_selected(
        self, page_version_id, *, resource_id, tenant_id, generation
    ):
        """Retire exactly one planner-selected extent after fresh identity checks."""
        self.assert_tracked()
        if self.coordinator.snapshot()["state"] not in ("idle", "selected"):
            raise RuntimeError("selected reclaim requires a pre-launch boundary")
        manager = self.runtime.device_residency
        with manager._lock, self.ledger._lock, self.pool._lock:
            resident = self._resident.get(page_version_id)
            replica = manager._records.get(page_version_id)
            if resident is None or replica is None:
                raise RuntimeError("selected PageVersion is no longer resident")
            claim = self.ledger._claims.get(resident.claim)
            if (
                resident.owner.tenant != tenant_id
                or self.resource_id_for(resident) != resource_id
                or resident.key.generation != generation
                or replica.info.page_version_id != page_version_id
                or replica.buffer is not resident.buffer
                or claim is None
                or claim.state != "active"
                or claim.grant is not None
                or claim.holders
                or replica.active_leases
                or not self.pool.has_allocation(
                    resident.key.extent, resident.key.generation
                )
            ):
                raise RuntimeError("selected resident page changed or is protected")
            manager.evict(page_version_id)
            if (
                page_version_id in manager._records
                or page_version_id in self._resident
                or self.pool.has_allocation(
                    resident.key.extent, resident.key.generation
                )
                or resident.key in self.ledger._allocations
                or resident.claim in self.ledger._claims
            ):
                raise RuntimeError("physical page retirement was not confirmed")
        self.assert_tracked()
        return {
            "resource_id": resource_id,
            "page_version_id": page_version_id,
            "tenant_id": tenant_id,
            "nbytes": resident.buffer.byte_length,
            "generation": generation,
            "physical_release_confirmed": True,
        }

    def reclaim_one(self, tenant, *, protect=(), own_only=True):
        """Retire one unleased extent before launch; prefer unrelated inputs."""
        self.assert_tracked()
        if self.coordinator.snapshot()["state"] not in ("idle", "selected"):
            raise RuntimeError("reclaim requires a pre-launch boundary")
        manager = self.runtime.device_residency
        protected = frozenset(protect)
        with manager._lock:
            candidates = []
            for vid, _ in manager._lru_snapshot():
                record = manager._records[vid]
                owner = self._resident[vid]
                claim = self.ledger._claims[owner.claim]
                if (record.active_leases or claim.state != "active"
                        or claim.grant is not None or claim.holders):
                    continue
                peer = owner.owner.tenant != tenant
                if peer and own_only:
                    continue
                candidates.append(((vid in protected, peer, 0), vid, None))
            for key, owner in self._candidates.items():
                claim = self.ledger._claims[owner.claim]
                if (claim.state != "active" or claim.grant is not None or claim.holders
                        or owner.owner.tenant != tenant):
                    continue
                with self.pool._lock:
                    if not manager._candidate_reclaimable_locked(manager._backed_candidates[key]):
                        continue
                candidates.append(((False, False, 1), None, key))
            if not candidates:
                return False
            _, vid, key = min(candidates, key=lambda row: row[0])
            if key is None:
                manager.evict(vid)
            else:
                manager._release_candidate_locked(key, wait=True, reclaimed=True)
        self.assert_tracked()
        return True

    def flush(self):
        """Conservative transition back to the existing cold-update provider."""
        self.assert_tracked()
        manager = self.runtime.device_residency
        for vid, _ in manager._lru_snapshot():
            manager.evict(vid)
        for key in tuple(self._candidates):
            manager._discard_backed_candidate(key, wait=True)
        self.assert_tracked()
        if self._resident or self._candidates:
            raise RuntimeError("resident flush incomplete")

    def read(
        self, op, version, callback, *, stream=None, revalidate,
        borrow_lease_id=None, preselected=False,
    ):
        """Use a fenced GMMR page lease for owner or explicitly borrowed reads."""
        vid = version.page_version_id
        record = self._resident[vid]
        if not self.pool.has_allocation(record.key.extent, record.key.generation):
            raise RuntimeError("resident extent identity mismatch")

        borrowed = record.owner.tenant != op.owner.tenant
        borrow_manager = None
        if borrowed:
            if borrow_lease_id is None or self._borrow_lease_manager is None:
                raise RuntimeError("cross-tenant resident read requires an active borrow lease")
            borrow_manager = self._borrow_lease_manager
            borrow_manager.begin_access(
                borrow_lease_id,
                resource_id=self.resource_id_for(record),
                owner_tenant_id=record.owner.tenant,
                borrower_tenant_id=op.owner.tenant,
            )
        elif borrow_lease_id is not None:
            raise RuntimeError("owner read must not present a borrower lease")

        manager = self.runtime.device_residency
        try:
            lease = manager.try_lease_valid(
                version, owner="coordinated-resident-query"
            )
        except BaseException:
            if borrowed:
                borrow_manager.end_access(borrow_lease_id)
            raise
        if lease is None:
            if borrowed:
                borrow_manager.end_access(borrow_lease_id)
            raise RuntimeError("resident page disappeared before grant")

        c = self.coordinator
        grant = None
        try:
            if preselected:
                c.validate_selection(op)
            else:
                c.choose((op,))
            try:
                grant = c.authorize_resident(
                    op,
                    record.claim,
                    version_id=vid,
                    revalidated=revalidate(op),
                    borrow_lease_id=borrow_lease_id if borrowed else None,
                )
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
            # Do not release the MemT access fence if GMMR cannot prove that
            # the underlying DeviceLease and its asynchronous uses are drained.
            lease.close(wait=True)
            manager.reap(wait=True)
            if self.pool.has_lease(lease._device_lease.lease_id):
                raise RuntimeError("borrowed resident read fence unconfirmed")
            if borrowed:
                borrow_manager.end_access(borrow_lease_id)

    def retire(self, version_id, buffer):
        record = self._resident[version_id]
        if record.buffer is not buffer:
            raise RuntimeError("wrong resident extent")
        if self.pool.has_allocation(record.key.extent, record.key.generation):
            raise RuntimeError("resident extent retirement not confirmed")
        # Physically drained quarantined claims remain charged until recovery.
        if self.ledger._claims[record.claim].state != "quarantine":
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
