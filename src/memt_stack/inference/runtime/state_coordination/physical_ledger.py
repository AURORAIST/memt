"""Physical commitments backed by one TenantPool entitlement ticket each."""

from dataclasses import dataclass, field
from threading import RLock
from time import monotonic_ns
from types import MappingProxyType

from ..tenancy import TenantPool, TenantQuotaError
from .identifiers import AllocationKey, Owner, ReaderLease, identity, integer


@dataclass
class _Claim:
    owner: Owner
    pool: str
    nbytes: int
    pinned: bool
    role: str
    ticket: object
    state: str = "reserved"
    allocation: AllocationKey | None = None
    holders: set = field(default_factory=set)
    readers: dict = field(default_factory=dict)
    grant: int | None = None
    started_ns: int = 0


class PhysicalLedger:
    """One TenantPool ticket per physical commitment; roles/holders are views.

    Budget is managed extent capacity, not process RSS or device-wide memory.
    Pinned is a subset of host. Provider must give exact extent bytes. Unknown
    preparation/retirement freezes admission and keeps the commitment charged.
    """
    def __init__(self, budgets, quotas, *, pinned_bytes=0, max_claims=4096,
                 max_holders=4096, max_readers=16384, clock=monotonic_ns, lock=None):
        budgets = dict(budgets)
        quotas = tuple(quotas)
        if not quotas or any(k not in ("hbm", "host", "ssd") for k in budgets):
            raise ValueError("strict ledger needs physical budgets and explicit quotas")
        if any(k not in budgets for q in quotas for k, _ in q.reserved):
            raise ValueError("quota outside physical budgets")
        for n in budgets.values():
            integer(n)
        self._pinned_cap = integer(pinned_bytes)
        if self._pinned_cap > budgets.get("host", 0):
            raise ValueError("pinned exceeds host budget")
        self._pool = TenantPool(budgets, quotas=quotas)
        self.tenants = frozenset(q.tenant_id for q in quotas)
        self.budgets = MappingProxyType(dict(budgets))
        self._lock = lock or RLock()
        self._clock = clock
        self._claims = {}
        self._backing_tickets = set()
        self._allocations = {}
        self._next = 0
        self._max_claims = integer(max_claims, 1)
        self._max_holders = integer(max_holders, 1)
        self._max_readers = integer(max_readers, 1)
        self._reader_index = {}
        self._closed_ns = {p: 0 for p in budgets}
        self.frozen = False

    def reserve(self, owner, pool, nbytes, *, role="window", pinned=False):
        integer(nbytes, 1)
        identity(role)
        if type(pinned) is not bool or pool not in self.budgets or (pinned and pool != "host"):
            raise ValueError("invalid pool or pinned subset")
        with self._lock:
            if not isinstance(owner, Owner) or owner.tenant not in self.tenants:
                raise ValueError("unregistered owner")
            if self.frozen or len(self._claims) >= self._max_claims:
                raise RuntimeError("physical ledger blocked")
            if pinned and sum(c.nbytes for c in self._claims.values() if c.pinned) + nbytes > self._pinned_cap:
                raise RuntimeError("pinned subset exhausted")
            ticket = self._pool.admit(owner.tenant, {pool: nbytes})
            self._next += 1
            self._claims[self._next] = _Claim(owner, pool, nbytes, pinned, role, ticket)
            return self._next

    def admit_backing(self, tenant, pool, nbytes):
        """One U2 entitlement for allocator-owned Host/SSD payload.

        The storage allocator supplies physical lifetime evidence. These
        tickets are distinct from the exact-extent execution claims.
        """
        integer(nbytes, 1)
        with self._lock:
            if tenant not in self.tenants or pool not in ("host", "ssd") or pool not in self.budgets:
                raise RuntimeError("backing admission blocked")
            if self.frozen:
                # A read-only diagnostic can bypass an optional Host cache
                # fill after a failed grant. Never allocate a new ticket.
                if pool == "host":
                    return None
                raise RuntimeError("backing admission blocked")
            try:
                ticket = self._pool.admit(tenant, {pool: nbytes})
            except TenantQuotaError:
                return None
            self._backing_tickets.add(ticket)
            return ticket

    def return_backing(self, ticket, nbytes=None):
        with self._lock:
            if ticket not in self._backing_tickets:
                raise RuntimeError("unknown backing ticket")
            pool = next(iter(ticket.amounts))
            if nbytes is None:
                ticket.release()
            else:
                self._pool.return_bytes(ticket, {pool: nbytes})
            if ticket.released:
                self._backing_tickets.remove(ticket)

    def freeze_backing(self):
        with self._lock:
            self.frozen = True

    def begin_prepare(self, claim):
        with self._lock:
            c = self._claims[claim]
            if self.frozen or c.state != "reserved":
                raise RuntimeError("not preparable")
            c.state = "preparing"

    def materialize(self, receipt):
        claim, allocation, actual_bytes = receipt.claim, receipt.allocation, receipt.actual_bytes
        with self._lock:
            c = self._claims[claim]
            if receipt.owner != c.owner:
                raise RuntimeError("wrong preparation owner")
            if c.state != "preparing":
                raise RuntimeError("not preparing")
            if (allocation.pool != c.pool or actual_bytes != c.nbytes
                    or type(actual_bytes) is not int or allocation in self._allocations):
                self.uncertain(claim)
                raise RuntimeError("allocation evidence mismatch")
            c.allocation = allocation
            c.started_ns = self._clock()
            c.state = "active"
            self._allocations[allocation] = claim

    def cancel(self, claim, *, confirmed_no_allocation=False):
        with self._lock:
            c = self._claims[claim]
            if c.state != "reserved" and not (c.state == "preparing" and confirmed_no_allocation is True):
                raise RuntimeError("cannot cancel materialized or uncertain allocation")
            c.ticket.release()
            del self._claims[claim]

    def hold(self, claim, holder):
        with self._lock:
            c = self._claims[claim]
            if (c.state != "active" or c.grant is not None or c.role == "window"
                    or c.owner.tenant != holder.tenant):
                raise RuntimeError("invalid holder")
            if holder not in c.holders and sum(len(x.holders) for x in self._claims.values()) >= self._max_holders:
                raise RuntimeError("holder budget exhausted")
            c.holders.add(holder)

    def unhold(self, claim, holder):
        with self._lock:
            self._claims[claim].holders.remove(holder)

    def change_role(self, claim, role):
        identity(role)
        with self._lock:
            c = self._claims[claim]
            if c.state != "active" or c.grant is not None or c.readers or c.role == "window":
                raise RuntimeError("protected or nonactive allocation")
            c.role = role

    def adopt_candidate(self, claim, old_owner, new_owner):
        """Rebind a fenced candidate without releasing/re-admitting its ticket."""
        with self._lock:
            c = self._claims[claim]
            if (self.frozen or c.role != "candidate" or c.state != "active"
                    or c.pool != "hbm" or c.owner != old_owner
                    or c.grant is not None or c.holders or c.readers
                    or new_owner.tenant != old_owner.tenant
                    or new_owner.worker_epoch != old_owner.worker_epoch
                    or old_owner.provider != "native-update"
                    or new_owner.provider != "page-residency"):
                raise RuntimeError("invalid candidate ownership transfer")
            c.owner = new_owner
            c.role = "resident"

    def request_retirement(self, claim):
        with self._lock:
            c = self._claims[claim]
            if c.state != "active" or c.holders or c.readers or c.grant is not None:
                raise RuntimeError("allocation still in use")
            c.state = "retiring"

    def uncertain(self, claim):
        with self._lock:
            c = self._claims[claim]
            if c.state == "reserved":
                raise RuntimeError("no external operation")
            c.state = "quarantine"
            self.frozen = True

    def retire(self, receipt):
        with self._lock:
            c = self._claims[receipt.claim]
            if (c.state not in ("retiring", "quarantine") or c.grant is not None or c.holders
                    or c.readers or c.owner != receipt.owner or c.allocation is None
                    or c.allocation != receipt.allocation or receipt.confirmed is not True):
                raise RuntimeError("no matching confirmed retirement")
            elapsed = self._clock() - c.started_ns
            if elapsed < 0:
                raise RuntimeError("nonmonotonic clock")
            c.ticket.release()
            self._closed_ns[c.pool] += c.nbytes * elapsed
            del self._allocations[c.allocation]
            del self._claims[receipt.claim]

    def register_readers(self, leases):
        """Atomically register bounded read leases for active immutable Residents."""
        leases = tuple(leases)
        if not leases:
            return ()
        if any(not isinstance(x, ReaderLease) for x in leases):
            raise TypeError("ReaderLease records required")
        ids = [x.lease_id for x in leases]
        if len(set(ids)) != len(ids):
            raise RuntimeError("duplicate reader lease in batch")
        with self._lock:
            if self.frozen:
                raise RuntimeError("physical ledger blocked")
            if any(x in self._reader_index for x in ids):
                raise RuntimeError("reader lease already registered")
            if len(self._reader_index) + len(leases) > self._max_readers:
                raise RuntimeError("reader lease budget exhausted")
            additions = {}
            for lease in leases:
                claim = self._claims.get(lease.claim)
                if (
                    claim is None or claim.state != "active"
                    or claim.role != "resident" or claim.pool != "hbm"
                    or claim.grant is not None or claim.holders
                    or claim.owner.tenant != lease.owner.tenant
                    or claim.owner.worker_epoch != lease.owner.worker_epoch
                    or claim.owner.provider != "page-residency"
                    or claim.owner.state_incarnation != lease.version_id
                ):
                    raise RuntimeError("invalid resident reader binding")
                additions.setdefault(lease.claim, []).append(lease)
            for claim_id, group in additions.items():
                if len(self._claims[claim_id].readers) + len(group) > self._max_readers:
                    raise RuntimeError("resident reader budget exhausted")
            for lease in leases:
                self._claims[lease.claim].readers[lease.lease_id] = (lease, "AUTHORIZED")
                self._reader_index[lease.lease_id] = lease.claim
            return leases

    def activate_reader(self, lease_id):
        with self._lock:
            claim_id = self._reader_index.get(lease_id)
            if claim_id is None:
                raise RuntimeError("unknown reader lease")
            claim = self._claims[claim_id]
            lease, state = claim.readers[lease_id]
            if state != "AUTHORIZED":
                raise RuntimeError("reader lease is not authorized")
            claim.readers[lease_id] = (lease, "ACTIVE")
            return lease

    def release_reader(self, lease_id, *, before_start=False, fence_confirmed=False):
        with self._lock:
            claim_id = self._reader_index.get(lease_id)
            if claim_id is None:
                raise RuntimeError("unknown reader lease")
            claim = self._claims[claim_id]
            lease, state = claim.readers[lease_id]
            if state == "AUTHORIZED":
                if before_start is not True:
                    raise RuntimeError("pre-start release requires cancellation proof")
            elif state == "ACTIVE":
                if fence_confirmed is not True:
                    raise RuntimeError("active reader requires confirmed fence")
            else:
                raise RuntimeError("reader lease cannot be released")
            del claim.readers[lease_id]
            del self._reader_index[lease_id]
            return lease

    def mark_reader_unknown(self, lease_id):
        with self._lock:
            claim_id = self._reader_index.get(lease_id)
            if claim_id is None:
                raise RuntimeError("unknown reader lease")
            claim = self._claims[claim_id]
            lease, state = claim.readers[lease_id]
            if state != "ACTIVE":
                raise RuntimeError("only active reader can become unknown")
            claim.readers[lease_id] = (lease, "UNKNOWN")
            claim.state = "quarantine"
            self.frozen = True

    def snapshot(self):
        with self._lock:
            pools = {p: dict(active=0, reserved=0, quarantine=0,
                             physical_byte_ns=self._closed_ns[p]) for p in self.budgets}
            roles, holders, readers = {}, {}, {}
            now = self._clock()
            for c in self._claims.values():
                kind = ("reserved" if c.state in ("reserved", "preparing") else
                        "quarantine" if c.state == "quarantine" else "active")
                pools[c.pool][kind] += c.nbytes
                if c.allocation is not None:
                    pools[c.pool]["physical_byte_ns"] += c.nbytes * (now - c.started_ns)
                    key = (c.pool, c.role)
                    roles[key] = roles.get(key, 0) + c.nbytes
                    for h in c.holders:
                        key = (h, c.pool)
                        holders[key] = holders.get(key, 0) + c.nbytes
                readers_key = (c.pool, c.role, c.owner.tenant)
                readers[readers_key] = readers.get(readers_key, 0) + len(c.readers)
            backing = {p: 0 for p in self.budgets}
            for ticket in self._backing_tickets:
                for pool, nbytes in ticket.amounts.items():
                    backing[pool] += nbytes
            return dict(pools=pools, roles=roles, holders=holders, readers=readers, backing_commitments=backing,
                        pinned=sum(c.nbytes for c in self._claims.values() if c.pinned),
                        entitlement=self._pool.snapshot(), frozen=self.frozen,
                        capacity_known=not self.frozen)
