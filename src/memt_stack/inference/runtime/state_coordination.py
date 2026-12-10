"""Strict D0 state accounting and single-grant coordination (U2-B/C/D).

Provider evidence is a trusted, internal contract, not GPU/IO verification here.
Do not run alongside legacy physical charges for the same allocations. U3 must
wire authoritative allocation, completion and readiness evidence to this API.
"""
from dataclasses import dataclass, field
from threading import RLock
from time import monotonic_ns
from types import MappingProxyType

from .tenancy import TenantPool, TenantQuotaError


def integer(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError("invalid integer quantity")
    return n


def identity(*parts):
    if any(not isinstance(x, str) or not x for x in parts):
        raise ValueError("nonempty identity required")


@dataclass(frozen=True)
class Owner:
    tenant: str
    session: str
    incarnation: str
    transaction: str
    worker_epoch: str
    provider: str
    state_incarnation: str
    request: str

    def __post_init__(self):
        identity(self.tenant, self.session, self.incarnation, self.transaction,
                 self.worker_epoch, self.provider, self.state_incarnation, self.request)


@dataclass(frozen=True)
class AllocationKey:
    pool: str
    epoch: str
    extent: str
    generation: int

    def __post_init__(self):
        identity(self.pool, self.epoch, self.extent)
        integer(self.generation, 1)


@dataclass(frozen=True)
class PreparedReceipt:
    claim: int
    owner: Owner
    allocation: AllocationKey
    actual_bytes: int


@dataclass(frozen=True)
class RetirementReceipt:
    claim: int
    owner: Owner
    allocation: AllocationKey
    confirmed: bool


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
    grant: int | None = None
    started_ns: int = 0


class PhysicalLedger:
    """One TenantPool ticket per physical commitment; roles/holders are views.

    Budget is managed extent capacity, not process RSS or device-wide memory.
    Pinned is a subset of host. Provider must give exact extent bytes. Unknown
    preparation/retirement freezes admission and keeps the commitment charged.
    """
    def __init__(self, budgets, quotas, *, pinned_bytes=0, max_claims=4096,
                 max_holders=4096, clock=monotonic_ns, lock=None):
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
            if nbytes is None:
                ticket.release()
            else:
                self._pool.return_bytes(ticket, {next(iter(ticket.amounts)): nbytes})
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
            if c.state != "active" or c.grant is not None or c.role == "window":
                raise RuntimeError("protected or nonactive allocation")
            c.role = role

    def adopt_candidate(self, claim, old_owner, new_owner):
        """Rebind a fenced candidate without releasing/re-admitting its ticket."""
        with self._lock:
            c = self._claims[claim]
            if (self.frozen or c.role != "candidate" or c.state != "active"
                    or c.pool != "hbm" or c.owner != old_owner
                    or c.grant is not None or c.holders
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
            if c.state != "active" or c.holders or c.grant is not None:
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
                    or c.owner != receipt.owner or c.allocation is None
                    or c.allocation != receipt.allocation or receipt.confirmed is not True):
                raise RuntimeError("no matching confirmed retirement")
            elapsed = self._clock() - c.started_ns
            if elapsed < 0:
                raise RuntimeError("nonmonotonic clock")
            c.ticket.release()
            self._closed_ns[c.pool] += c.nbytes * elapsed
            del self._allocations[c.allocation]
            del self._claims[receipt.claim]

    def snapshot(self):
        with self._lock:
            pools = {p: dict(active=0, reserved=0, quarantine=0,
                             physical_byte_ns=self._closed_ns[p]) for p in self.budgets}
            roles, holders = {}, {}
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
            backing = {p: 0 for p in self.budgets}
            for ticket in self._backing_tickets:
                for pool, nbytes in ticket.amounts.items():
                    backing[pool] += nbytes
            return dict(pools=pools, roles=roles, holders=holders, backing_commitments=backing,
                        pinned=sum(c.nbytes for c in self._claims.values() if c.pinned),
                        entitlement=self._pool.snapshot(), frozen=self.frozen,
                        capacity_known=not self.frozen)


# Raw counts, not elapsed time. Provider supplies confirmed work only.
WORK = ("gpu_work", "h2d", "d2h", "host_copy", "ssd_read", "ssd_write", "commit", "cleanup")
ZERO = (0,) * len(WORK)


def vector(values):
    values = tuple(values)
    if len(values) != len(WORK):
        raise ValueError("invalid work vector")
    return tuple(integer(x) for x in values)


@dataclass(frozen=True)
class CostProfile:
    profile_id: str
    weights: tuple
    scale: int = 1

    def __post_init__(self):
        identity(self.profile_id)
        object.__setattr__(self, "weights", vector(self.weights))
        if not all(self.weights):
            raise ValueError("every work dimension needs a positive weight")
        integer(self.scale, 1)

    def cost(self, work):
        return sum((w * n + self.scale - 1) // self.scale
                   for w, n in zip(self.weights, vector(work)))


@dataclass(frozen=True)
class Operation:
    owner: Owner
    operation_id: str
    snapshot: str
    scope: str
    upper: tuple
    sequence: int

    def __post_init__(self):
        identity(self.operation_id, self.snapshot, self.scope)
        object.__setattr__(self, "upper", vector(self.upper))
        integer(self.sequence)


@dataclass(frozen=True)
class Grant:
    grant_id: int
    operation: Operation
    claims: tuple
    upper_credits: int
    profile_id: str
    resident_claims: tuple = ()
    candidate_claims: tuple = ()


@dataclass(frozen=True)
class CostReceipt:
    grant_id: int
    owner: Owner
    profile_id: str
    work: tuple
    credits: int
    over_bound: bool
    cancelled: bool


class ServiceLedger:
    """Bounded event table for a single grant; one aggregate settlement."""
    def __init__(self, profile, *, max_events=4096):
        self.profile = profile
        self.max_events = integer(max_events, 1)
        self.events = {}
        self.submitted = ZERO
        self.grant = None
        self.totals = {}
        self.raw = {}
        self.unknown = False

    def open(self, grant):
        if self.grant is not None:
            raise RuntimeError("ledger busy")
        self.grant = grant
        self.events = {}
        self.submitted = ZERO
        self.unknown = False

    def submit(self, seq, upper):
        integer(seq)
        upper = vector(upper)
        if self.grant is None or self.unknown:
            raise RuntimeError("no usable grant")
        if seq in self.events:
            if self.events[seq][0] != upper:
                raise RuntimeError("conflicting submit")
            return False
        if len(self.events) >= self.max_events:
            raise RuntimeError("event budget exhausted")
        total = tuple(a + b for a, b in zip(self.submitted, upper))
        if any(a > b for a, b in zip(total, self.grant.operation.upper)):
            raise RuntimeError("submit exceeds grant work bound")
        self.events[seq] = (upper, None)
        self.submitted = total
        return True

    def confirm(self, seq, actual):
        actual = vector(actual)
        upper, previous = self.events[seq]
        if previous is not None and previous != actual:
            self.unknown = True
            raise RuntimeError("conflicting completion")
        self.events[seq] = (upper, actual)

    def receipt(self, cancelled):
        if self.grant is None or self.unknown or any(x[1] is None for x in self.events.values()):
            raise RuntimeError("unconfirmed work")
        work = tuple(sum(e[1][i] for e in self.events.values()) for i in range(len(WORK)))
        over = any(any(a > b for a, b in zip(actual, upper)) for upper, actual in self.events.values())
        over |= any(a > b for a, b in zip(work, self.grant.operation.upper))
        g = self.grant
        return CostReceipt(g.grant_id, g.operation.owner, g.profile_id, work,
                           self.profile.cost(work), over, cancelled)

    def settle(self, receipt):
        if receipt != self.receipt(receipt.cancelled):
            raise RuntimeError("invalid settlement")
        tenant = receipt.owner.tenant
        self.totals[tenant] = self.totals.get(tenant, 0) + receipt.credits
        self.raw[tenant] = tuple(a + b for a, b in zip(self.raw.get(tenant, ZERO), receipt.work))
        self.grant = None
        self.events = {}
        self.submitted = ZERO


class StateCoordinator:
    """Coordinate legacy single grants and bounded independent GrantBatch lanes.

    Readiness/snapshot facts come from a trusted caller. No locks are held across
    provider IO; unknown work fails closed and recovery is not implicit.
    """
    def __init__(self, budgets, quotas, profile, *, quantum, max_cost, pinned_bytes=0,
                 max_events=4096, max_candidates=4096, max_zero=8):
        self._lock = RLock()
        self.physical = PhysicalLedger(budgets, quotas, pinned_bytes=pinned_bytes, lock=self._lock)
        self._service = ServiceLedger(profile, max_events=max_events)
        self.quantum = integer(quantum, 1)
        self.max_cost = integer(max_cost, 1)
        self.max_candidates = integer(max_candidates, 1)
        self.max_zero = integer(max_zero, 1)
        self.deficit = dict.fromkeys(self.physical.tenants, 0)
        self.active = set()
        self._zero = dict.fromkeys(self.physical.tenants, 0)
        self._selected = None
        self._grant = None
        self._next = 0
        self._state = "idle"
        self._cancelled = False
        self._group = None
        self._batch = None
        self._reserved_credits = dict.fromkeys(self.physical.tenants, 0)
        self.frozen = False

    def choose_batch(self, operations, *, limit=8):
        """Select independent operations and reserve their upper-bound credits."""
        with self._lock:
            if self._state != "idle" or self.frozen or self.physical.frozen:
                raise RuntimeError("coordinator blocked")
            limit = integer(limit, 1)
            if limit > 8:
                raise ValueError("batch limit exceeds hard maximum")
            ops = []
            for op in operations:
                if len(ops) >= self.max_candidates:
                    raise RuntimeError("candidate budget exhausted")
                if not isinstance(op, Operation) or op.owner.tenant not in self.deficit:
                    raise ValueError("unknown or invalid operation")
                cost = self._service.profile.cost(op.upper)
                if not 1 <= cost <= self.max_cost:
                    raise ValueError("invalid operation work bound")
                ops.append(op)
            if len({op.operation_id for op in ops}) != len(ops):
                raise ValueError("duplicate batch operation")
            if len({op.owner for op in ops}) != len(ops):
                raise ValueError("duplicate batch owner")
            active = {op.owner.tenant for op in ops}
            for tenant in self.active - active:
                self.deficit[tenant] = min(0, self.deficit[tenant])
            self.active = active
            if not active:
                return None
            effective = {
                tenant: self.deficit[tenant] - self._reserved_credits[tenant]
                for tenant in active
            }
            maximum = max(effective.values())
            if maximum <= 0:
                quanta = 1 + (-maximum) // self.quantum
                for tenant in active:
                    self.deficit[tenant] += quanta * self.quantum
            selected, remaining = [], list(ops)
            selected_by_tenant = dict.fromkeys(active, 0)
            while remaining and len(selected) < limit:
                eligible = []
                for candidate in remaining:
                    effective_deficit = (
                        self.deficit[candidate.owner.tenant]
                        - self._reserved_credits[candidate.owner.tenant]
                    )
                    upper_cost = self._service.profile.cost(candidate.upper)
                    # Preserve legacy DRR's one-operation overshoot, but never
                    # let a second in-flight upper bound reuse that overshoot.
                    if (effective_deficit > 0 if selected_by_tenant[candidate.owner.tenant] == 0
                            else effective_deficit >= upper_cost):
                        eligible.append(candidate)
                if not eligible:
                    break
                op = min(eligible, key=lambda item: (
                    item.sequence, item.owner.tenant, item.operation_id
                ))
                self._reserved_credits[op.owner.tenant] += self._service.profile.cost(op.upper)
                selected_by_tenant[op.owner.tenant] += 1
                selected.append(op)
                remaining.remove(op)
            if not selected:
                return None
            self._batch = GrantBatch(self, selected)
            self._state = "batch"
            return self._batch

    def choose_group(self, operations):
        """Explicit opt-in: at most two independent native-update selections.

        The caller supplies the complete eligible set; positive effective
        deficit is required for each selection, with no second refill.
        No provider IO runs under this lock.
        """
        with self._lock:
            if self._state != "idle" or self.frozen or self.physical.frozen:
                raise RuntimeError("coordinator blocked")
            ops = []
            for op in operations:
                if len(ops) >= self.max_candidates:
                    raise RuntimeError("candidate budget exhausted")
                if op.owner.provider != "native-update":
                    raise ValueError("group accepts only native updates")
                ops.append(op)
            if len({op.operation_id for op in ops}) != len(ops):
                raise ValueError("duplicate group operation")
            if len({op.owner.worker_epoch for op in ops}) > 1:
                raise ValueError("group requires one worker epoch")
            first = self.choose(ops)
            if first is None:
                return None
            effective = dict(self.deficit)
            effective[first.owner.tenant] -= self._service.profile.cost(first.upper)
            remaining = [op for op in ops
                         if op.owner.transaction != first.owner.transaction
                         and (op.owner.tenant, op.owner.session) !=
                             (first.owner.tenant, first.owner.session)
                         and effective[op.owner.tenant] > 0]
            second = min(remaining, key=lambda op: (op.sequence, op.owner.tenant, op.operation_id),
                         default=None)
            self._group = GrantGroup(self, (first,) if second is None else (first, second))
            self._selected = None
            self._state = "group"
            return self._group

    def choose(self, operations):
        with self._lock:
            if self.frozen or self.physical.frozen or self._state != "idle":
                raise RuntimeError("coordinator blocked")
            ops = []
            for op in operations:
                if len(ops) >= self.max_candidates:
                    raise RuntimeError("candidate budget exhausted")
                if op.owner.tenant not in self.deficit:
                    raise ValueError("unknown tenant")
                upper = self._service.profile.cost(op.upper)
                if not 1 <= upper <= self.max_cost:
                    raise ValueError("invalid operation work bound")
                ops.append(op)
            active = {o.owner.tenant for o in ops}
            for t in self.active - active:
                self.deficit[t] = min(0, self.deficit[t])
            self.active = active
            if not active:
                return None
            m = max(self.deficit[t] for t in active)
            if m <= 0:
                k = 1 + (-m) // self.quantum
                for t in active:
                    self.deficit[t] += k * self.quantum
            self._selected = min((o for o in ops if self.deficit[o.owner.tenant] > 0),
                                 key=lambda o: (o.sequence, o.owner.tenant, o.operation_id))
            self._state = "selected"
            return self._selected

    def validate_selection(self, op):
        with self._lock:
            if self._state != "selected" or self._selected != op or self.frozen or self.physical.frozen:
                raise RuntimeError("operation is not the current usable selection")

    def abandon(self, op):
        with self._lock:
            if self._state != "selected" or self._selected != op:
                raise RuntimeError("not selected")
            if any(c.owner == op.owner and c.role == "window"
                   for c in self.physical._claims.values()):
                raise RuntimeError("compensate prepared windows before abandoning")
            t = op.owner.tenant
            self._zero[t] += 1
            if self._zero[t] >= self.max_zero:
                self.frozen = True
            self._selected = None
            self._state = "idle"

    def _validate_prepared(self, op, claims, resident_inputs, candidate_outputs):
        claims = tuple(claims)
        if len(set(claims)) != len(claims):
            raise ValueError("duplicate claim")
        for key in claims:
            c = self.physical._claims[key]
            if (c.owner != op.owner or c.state != "active" or c.role != "window"
                    or c.grant is not None or c.holders):
                raise RuntimeError("invalid prepared window")
        resident_inputs = tuple(resident_inputs)
        resident_claims = tuple(key for _, key in resident_inputs)
        if resident_inputs and op.owner.provider != "native-update":
            raise RuntimeError("only native update may bind resident inputs")
        candidate_outputs = tuple(candidate_outputs)
        all_claims = claims + resident_claims + candidate_outputs
        if len(set(all_claims)) != len(all_claims):
            raise ValueError("duplicate grant claim")
        if candidate_outputs and op.owner.provider != "native-update":
            raise RuntimeError("only native update may bind candidate outputs")
        for key in candidate_outputs:
            c = self.physical._claims[key]
            if (c.owner != op.owner or c.state != "active" or c.role != "candidate"
                    or c.pool != "hbm" or c.grant is not None or c.holders):
                raise RuntimeError("invalid candidate output")
        for version_id, key in resident_inputs:
            c = self.physical._claims[key]
            if (c.state != "active" or c.role != "resident" or c.pool != "hbm"
                    or c.grant is not None or c.holders
                    or c.owner.tenant != op.owner.tenant
                    or c.owner.worker_epoch != op.owner.worker_epoch
                    or c.owner.provider != "page-residency"
                    or c.owner.state_incarnation != version_id):
                raise RuntimeError("invalid update resident input")
        if op.upper[0] and not any(self.physical._claims[k].pool == "hbm" for k in claims):
            raise RuntimeError("GPU work requires a prepared HBM window")
        return all_claims, resident_claims, candidate_outputs

    def authorize(self, op, claims, *, revalidated, resident_inputs=(), candidate_outputs=()):
        with self._lock:
            if (self._state != "selected" or self._selected != op or revalidated is not True
                    or self.physical.frozen or self.frozen):
                raise RuntimeError("selection not valid")
            all_claims, resident_claims, candidate_outputs = self._validate_prepared(
                op, claims, resident_inputs, candidate_outputs,
            )
            self._next += 1
            g = Grant(self._next, op, all_claims, self._service.profile.cost(op.upper),
                      self._service.profile.profile_id, resident_claims, candidate_outputs)
            self._service.open(g)
            for key in all_claims:
                self.physical._claims[key].grant = g.grant_id
            self._grant = g
            self._state = "authorized"
            self._cancelled = False
            return g

    def candidate_is_authorized(self, claim_id, owner):
        """Check exact live candidate ownership in the single or group path.

        A started lane may drain previously submitted work after cancellation;
        an authorized, retiring, settled or unknown lane may not hand off a
        candidate. This check never changes physical ownership.
        """
        with self._lock:
            claim = self.physical._claims.get(claim_id)
            if (claim is None or claim.owner != owner or claim.pool != "hbm"
                    or claim.role != "candidate" or claim.state != "active"
                    or claim.grant is None):
                return False
            if self._state == "started":
                grants = (self._grant,)
            elif self._state == "group" and self._group is not None:
                grants = tuple(lane.grant for lane in self._group._lanes.values()
                               if lane.state == "started")
            elif self._state == "batch" and self._batch is not None:
                grants = tuple(lane.grant for lane in self._batch._lanes.values()
                               if lane.state == "started")
            else:
                return False
            return any(g is not None and g.grant_id == claim.grant
                       and g.operation.owner == owner and claim_id in g.candidate_claims
                       for g in grants)

    def authorize_resident(
        self, op, claim, *, version_id, revalidated, borrow_lease_id=None
    ):
        """Authorize one immutable resident read through the trusted adapter.

        Cross-tenant query access is accepted only when the trusted residency
        adapter supplies a nonempty borrow lease ID after validating the
        corresponding MemT lease and fencing the physical page use.
        """
        with self._lock:
            self.validate_selection(op)
            c = self.physical._claims[claim]
            delegated = (
                isinstance(borrow_lease_id, str) and bool(borrow_lease_id)
            )
            tenant_mismatch = c.owner.tenant != op.owner.tenant
            if (revalidated is not True or c.state != "active" or c.role != "resident"
                    or c.pool != "hbm" or c.grant is not None or c.holders
                    or (tenant_mismatch and (
                        not delegated or op.owner.provider != "native-query-resident"
                    ))
                    or (not tenant_mismatch and borrow_lease_id is not None)
                    or c.owner.worker_epoch != op.owner.worker_epoch
                    or c.owner.state_incarnation != version_id
                    or c.owner.provider != "page-residency"
                    or op.scope != version_id):
                raise RuntimeError("invalid resident grant binding")
            if op.owner.provider == "page-residency":
                if (op.owner != c.owner or any(op.upper[i] for i in (0, 2, 4, 5, 6, 7))
                        or op.upper[1] + op.upper[3] != c.nbytes):
                    raise RuntimeError("invalid resident upload bound")
            elif op.owner.provider == "native-query-resident":
                if not op.upper[0] or any(op.upper[1:]):
                    raise RuntimeError("resident query may charge only compute")
            else:
                raise RuntimeError("resident grant provider not supported")
            self._next += 1
            g = Grant(self._next, op, (claim,), self._service.profile.cost(op.upper),
                      self._service.profile.profile_id, (claim,))
            self._service.open(g)
            c.grant = g.grant_id
            self._grant = g
            self._state = "authorized"
            self._cancelled = False
            return g

    def _check(self, g, *states):
        if g is not self._grant or self._state not in states:
            raise RuntimeError("stale grant or invalid transition")

    def start(self, g):
        with self._lock:
            self._check(g, "authorized")
            if self.frozen or self.physical.frozen:
                raise RuntimeError("coordinator blocked")
            self._state = "started"

    def cancel(self, g):
        with self._lock:
            self._check(g, "authorized", "started")
            self._cancelled = True
            if self._state == "authorized":
                self._finish(g)
                return True  # no work could have started
            return False  # caller must still fence all submitted work

    def submit(self, g, seq, upper, *, cleanup=False):
        with self._lock:
            self._check(g, "started")
            if self.physical.frozen or self._service.unknown or ((self._cancelled or self.frozen) and cleanup is not True):
                raise RuntimeError("no further ordinary work")
            return self._service.submit(seq, upper)

    def confirm(self, g, seq, actual):
        with self._lock:
            self._check(g, "started")
            try:
                self._service.confirm(seq, actual)
                bound, confirmed = self._service.events[seq]
                if any(a > b for a, b in zip(confirmed, bound)):
                    self.frozen = True
            except BaseException:
                self.unknown(g)
                raise

    def unknown(self, g):
        with self._lock:
            self._check(g, "started", "retiring")
            self._service.unknown = True
            self.frozen = True
            for key in g.claims:
                if key in self.physical._claims:
                    self.physical.uncertain(key)

    def finish(self, g, *, fenced):
        with self._lock:
            self._check(g, "started")
            if fenced is not True:
                self.unknown(g)
                raise RuntimeError("completion not confirmed")
            self._finish(g)

    def _finish(self, g):
        receipt = self._service.receipt(self._cancelled)
        for key in g.claims:
            c = self.physical._claims[key]
            if c.state != "active" or c.holders or c.grant != g.grant_id:
                raise RuntimeError("window cannot retire")
        for key in g.claims:
            c = self.physical._claims[key]
            c.grant = None
            if key not in g.resident_claims and key not in g.candidate_claims:
                self.physical.request_retirement(key)
        self._state = "retiring"
        if receipt.over_bound:
            self.frozen = True

    def settle(self, g):
        with self._lock:
            self._check(g, "retiring")
            for key in g.claims:
                if key in g.resident_claims:
                    c = self.physical._claims.get(key)
                    if c is None or c.state != "active" or c.grant is not None:
                        raise RuntimeError("resident grant not safely detached")
                elif key in g.candidate_claims:
                    candidate = self.physical._claims.get(key)
                    if candidate is not None and (candidate.state != "active"
                            or candidate.role != "candidate" or candidate.grant is not None):
                        raise RuntimeError("candidate grant not safely detached")
                elif key in self.physical._claims:
                    raise RuntimeError("window not actually retired")
            receipt = self._service.receipt(self._cancelled)
            self._service.settle(receipt)
            t = g.operation.owner.tenant
            self.deficit[t] -= receipt.credits
            self._zero[t] = 0 if receipt.credits else self._zero[t] + 1
            if receipt.over_bound or self._zero[t] >= self.max_zero:
                self.frozen = True
            self._grant = self._selected = None
            self._state = "idle"
            return receipt

    def backing_snapshot(self, runtime):
        """Compare real backing occupancy to coordination commitments.

        Keep provider I/O outside the coordinator lock. Global observations
        are diagnostic, not invented tenant allocations or admission tickets.
        """
        actual = runtime.backing_accounting()
        accounting = self.physical.snapshot()
        return {
            "observed": actual,
            "entitlements": accounting,
            "tenant_backing_enforced": runtime.disk_store._backing_authority is self.physical,
            "allocator_hard_limits_enforced": actual["tenants"] is not None,
        }

    def snapshot(self):
        with self._lock:
            effective = {
                tenant: value - self._reserved_credits[tenant]
                for tenant, value in self.deficit.items()
            }
            if self._grant is not None:
                effective[self._grant.operation.owner.tenant] -= self._grant.upper_credits
            groups = {}
            unknown = self._service.unknown
            if self._batch is not None:
                unknown |= any(lane.service.unknown for lane in self._batch._lanes.values())
            if self._group is not None:
                for op, lane in self._group._lanes.items():
                    effective[op.owner.tenant] -= self._service.profile.cost(op.upper)
                    groups[op.operation_id] = {
                        "grant_id": None if lane.grant is None else lane.grant.grant_id,
                        "state": lane.state, "pending_events": dict(lane.service.events),
                        "cancelled": lane.cancelled,
                    }
                    unknown |= lane.service.unknown
            return dict(deficit=dict(self.deficit), effective=effective, active=frozenset(self.active),
                        service=dict(self._service.totals), raw=dict(self._service.raw),
                        pending_events=dict(self._service.events), unknown=unknown,
                        state=self._state, frozen=self.frozen or self.physical.frozen,
                        reserved_credits=dict(self._reserved_credits),
                        batch={} if self._batch is None else self._batch.snapshot(),
                        group=groups)


class GrantBatch:
    """Bounded independent DRR lanes with per-grant service accounting."""

    def __init__(self, coordinator, operations):
        self.coordinator = coordinator
        self.operations = tuple(operations)
        self._lanes = {}
        for op in self.operations:
            service = ServiceLedger(coordinator._service.profile,
                                    max_events=coordinator._service.max_events)
            service.totals = coordinator._service.totals
            service.raw = coordinator._service.raw
            self._lanes[op] = _GrantLane(service)

    def _check_batch(self):
        if self.coordinator._batch is not self:
            raise RuntimeError("stale grant batch")

    def _lane(self, grant, *states):
        self._check_batch()
        lane = self._lanes.get(grant.operation)
        if lane is None or lane.grant is not grant or lane.state not in states:
            raise RuntimeError("stale batch grant or invalid transition")
        return lane

    def validate_selection(self, op):
        with self.coordinator._lock:
            self._check_batch()
            if (self.coordinator.frozen or self.coordinator.physical.frozen
                    or op not in self._lanes or self._lanes[op].state != "selected"):
                raise RuntimeError("operation is not a usable batch selection")

    def authorize(self, bindings):
        c = self.coordinator
        with c._lock:
            self._check_batch()
            if set(bindings) != set(self._lanes):
                raise ValueError("batch authorization requires every selected operation")
            plans, used = {}, set()
            for op, lane in self._lanes.items():
                self.validate_selection(op)
                windows, inputs, outputs, revalidated = bindings[op]
                if revalidated is not True or lane.grant is not None:
                    raise RuntimeError("selection not valid")
                claims, residents, candidates = c._validate_prepared(op, windows, inputs, outputs)
                if used.intersection(claims):
                    raise RuntimeError("batch lanes cannot share a physical claim")
                used.update(claims)
                plans[op] = (claims, residents, candidates)
            owners = {op.owner for op in self._lanes}
            if any(claim.owner in owners and claim.role in ("window", "candidate")
                   and key not in used for key, claim in c.physical._claims.items()):
                raise RuntimeError("unbound batch prepared claim")
            grants = []
            for op, lane in self._lanes.items():
                claims, residents, candidates = plans[op]
                c._next += 1
                grant = Grant(c._next, op, claims, lane.service.profile.cost(op.upper),
                              lane.service.profile.profile_id, residents, candidates)
                lane.service.open(grant)
                for key in claims:
                    c.physical._claims[key].grant = grant.grant_id
                lane.grant, lane.state = grant, "authorized"
                grants.append(grant)
            return tuple(grants)

    def abandon(self):
        c = self.coordinator
        with c._lock:
            self._check_batch()
            if any(lane.state != "selected" for lane in self._lanes.values()):
                raise RuntimeError("batch already authorized")
            owners = {op.owner for op in self._lanes}
            if any(claim.owner in owners and claim.role in ("window", "candidate")
                   for claim in c.physical._claims.values()):
                raise RuntimeError("compensate batch prepared claims before abandoning")
            for op in self._lanes:
                tenant = op.owner.tenant
                c._reserved_credits[tenant] -= c._service.profile.cost(op.upper)
                c._zero[tenant] += 1
                if c._zero[tenant] >= c.max_zero:
                    c.frozen = True
            self._lanes.clear()
            self._close_if_empty()

    def start(self, grant):
        c = self.coordinator
        with c._lock:
            lane = self._lane(grant, "authorized")
            if c.frozen or c.physical.frozen:
                raise RuntimeError("coordinator blocked")
            lane.state = "started"

    def cancel(self, grant):
        c = self.coordinator
        with c._lock:
            lane = self._lane(grant, "authorized", "started")
            lane.cancelled = True
            if lane.state == "authorized":
                self._finish(grant, lane)
                return True
            return False

    def submit(self, grant, seq, upper, *, cleanup=False):
        c = self.coordinator
        with c._lock:
            lane = self._lane(grant, "started")
            if c.physical.frozen or lane.service.unknown or (
                (lane.cancelled or c.frozen) and cleanup is not True
            ):
                raise RuntimeError("no further ordinary batch work")
            return lane.service.submit(seq, upper)

    def confirm(self, grant, seq, actual):
        c = self.coordinator
        with c._lock:
            lane = self._lane(grant, "started")
            try:
                lane.service.confirm(seq, actual)
                bound, confirmed = lane.service.events[seq]
                if any(a > b for a, b in zip(confirmed, bound)):
                    c.frozen = True
            except BaseException:
                self.unknown(grant)
                raise

    def unknown(self, grant):
        c = self.coordinator
        with c._lock:
            lane = self._lane(grant, "started")
            lane.service.unknown = True
            c.frozen = True
            for key in grant.claims:
                if key in c.physical._claims:
                    c.physical.uncertain(key)
            lane.state = "unknown"

    def _finish(self, grant, lane):
        c = self.coordinator
        receipt = lane.service.receipt(lane.cancelled)
        for key in grant.claims:
            claim = c.physical._claims[key]
            if claim.state != "active" or claim.holders or claim.grant != grant.grant_id:
                raise RuntimeError("batch claim cannot retire")
        for key in grant.claims:
            claim = c.physical._claims[key]
            claim.grant = None
            if key not in grant.resident_claims and key not in grant.candidate_claims:
                c.physical.request_retirement(key)
        lane.state = "retiring"
        if receipt.over_bound:
            c.frozen = True

    def finish(self, grant, *, fenced):
        c = self.coordinator
        with c._lock:
            lane = self._lane(grant, "started")
            if fenced is not True:
                self.unknown(grant)
                raise RuntimeError("batch completion not confirmed")
            self._finish(grant, lane)

    def settle(self, grant):
        c = self.coordinator
        with c._lock:
            lane = self._lane(grant, "retiring")
            for key in grant.claims:
                claim = c.physical._claims.get(key)
                if key in grant.resident_claims:
                    if claim is None or claim.state != "active" or claim.grant is not None:
                        raise RuntimeError("batch resident claim not detached")
                elif key in grant.candidate_claims:
                    if claim is not None and (claim.state != "active" or claim.role != "candidate"
                                              or claim.grant is not None):
                        raise RuntimeError("batch candidate claim not detached")
                elif claim is not None:
                    raise RuntimeError("batch window not retired")
            receipt = lane.service.receipt(lane.cancelled)
            lane.service.settle(receipt)
            tenant = grant.operation.owner.tenant
            c._reserved_credits[tenant] -= grant.upper_credits
            c.deficit[tenant] -= receipt.credits
            c._zero[tenant] = 0 if receipt.credits else c._zero[tenant] + 1
            if receipt.over_bound or c._zero[tenant] >= c.max_zero:
                c.frozen = True
            lane.state = "settled"
            del self._lanes[grant.operation]
            self._close_if_empty()
            return receipt

    def _close_if_empty(self):
        if not self._lanes:
            self.coordinator._batch = None
            self.coordinator._state = "idle"

    def snapshot(self):
        with self.coordinator._lock:
            self._check_batch()
            return {op.operation_id: {
                "grant_id": None if lane.grant is None else lane.grant.grant_id,
                "state": lane.state,
                "pending_events": dict(lane.service.events),
                "cancelled": lane.cancelled,
            } for op, lane in self._lanes.items()}


@dataclass
class _GrantLane:
    service: ServiceLedger
    grant: Grant | None = None
    state: str = "selected"
    cancelled: bool = False


class GrantGroup:
    """Bounded multi-transaction authorization on the existing coordinator.

    A group is explicit and excludes the legacy single-grant API until every
    lane settles. Providers must prepare each lane's actual independent
    extents before authorization. This is a state machine, not a DMA executor.
    Unknown work conservatively quarantines all still-live lanes.
    """

    def __init__(self, coordinator, operations):
        self.coordinator = coordinator
        self.operations = tuple(operations)
        self._lanes = {}
        for op in self.operations:
            service = ServiceLedger(coordinator._service.profile,
                                    max_events=coordinator._service.max_events)
            # Independent event tables, one aggregate tenant accounting map.
            service.totals = coordinator._service.totals
            service.raw = coordinator._service.raw
            self._lanes[op] = _GrantLane(service)

    def _check_group(self):
        c = self.coordinator
        if c._group is not self or c._state != "group":
            raise RuntimeError("stale grant group")

    def _lane(self, grant, *states):
        self._check_group()
        lane = self._lanes.get(grant.operation)
        if lane is None or lane.grant is not grant or lane.state not in states:
            raise RuntimeError("stale group grant or invalid transition")
        return lane

    def validate_selection(self, op):
        c = self.coordinator
        with c._lock:
            self._check_group()
            if (c.frozen or c.physical.frozen or op not in self._lanes
                    or self._lanes[op].state != "selected"):
                raise RuntimeError("operation is not a usable group selection")

    def authorize(self, bindings):
        """All-or-nothing authorization; no claim mutation before validation.

        bindings maps every selected Operation to
        (window claims, resident input pairs, candidate claims, revalidated).
        Resident sharing across lanes is deliberately forbidden in this SPI.
        """
        c = self.coordinator
        with c._lock:
            self._check_group()
            if set(bindings) != set(self._lanes):
                raise ValueError("group authorization requires every selected operation")
            plans = {}
            used = set()
            for op, lane in self._lanes.items():
                self.validate_selection(op)
                windows, inputs, outputs, revalidated = bindings[op]
                if revalidated is not True or lane.grant is not None:
                    raise RuntimeError("selection not valid")
                claims, residents, candidates = c._validate_prepared(op, windows, inputs, outputs)
                if used.intersection(claims):
                    raise RuntimeError("group lanes cannot share a physical claim")
                used.update(claims)
                plans[op] = (claims, residents, candidates)
            # Reject orphan prepared resources for selected owners; an abort
            # must account for all allocations associated with these owners.
            owners = {op.owner for op in self._lanes}
            if any(claim.owner in owners and claim.role in ("window", "candidate")
                   and key not in used for key, claim in c.physical._claims.items()):
                raise RuntimeError("unbound group prepared claim")
            grants = []
            for op, lane in self._lanes.items():
                claims, residents, candidates = plans[op]
                c._next += 1
                g = Grant(c._next, op, claims, lane.service.profile.cost(op.upper),
                          lane.service.profile.profile_id, residents, candidates)
                lane.service.open(g)
                for key in claims:
                    c.physical._claims[key].grant = g.grant_id
                lane.grant = g
                lane.state = "authorized"
                grants.append(g)
            return tuple(grants)

    def start(self):
        c = self.coordinator
        with c._lock:
            self._check_group()
            if (c.frozen or c.physical.frozen or not self._lanes
                    or any(lane.state != "authorized" for lane in self._lanes.values())):
                raise RuntimeError("group not fully authorized")
            for lane in self._lanes.values():
                lane.state = "started"

    def abandon(self):
        """Before authorization only, after all prepared extents compensate."""
        c = self.coordinator
        with c._lock:
            self._check_group()
            if any(lane.state != "selected" for lane in self._lanes.values()):
                raise RuntimeError("group already authorized")
            owners = {op.owner for op in self._lanes}
            if any(claim.owner in owners and claim.role in ("window", "candidate")
                   for claim in c.physical._claims.values()):
                raise RuntimeError("compensate group prepared claims before abandoning")
            for op in self._lanes:
                self._charge_zero(op.owner.tenant)
            self._lanes.clear()
            self._close()

    def _charge_zero(self, tenant):
        c = self.coordinator
        c._zero[tenant] += 1
        if c._zero[tenant] >= c.max_zero:
            c.frozen = True

    def _close(self):
        self.coordinator._group = None
        self.coordinator._state = "idle"

    def cancel(self, g):
        c = self.coordinator
        with c._lock:
            lane = self._lane(g, "authorized", "started")
            lane.cancelled = True
            if lane.state == "authorized":
                self._finish(g, lane)
                return True
            return False

    def submit(self, g, seq, upper, *, cleanup=False):
        c = self.coordinator
        with c._lock:
            lane = self._lane(g, "started")
            if (c.physical.frozen or lane.service.unknown
                    or ((lane.cancelled or c.frozen) and cleanup is not True)):
                raise RuntimeError("no further ordinary group work")
            return lane.service.submit(seq, upper)

    def confirm(self, g, seq, actual):
        c = self.coordinator
        with c._lock:
            lane = self._lane(g, "started")
            try:
                lane.service.confirm(seq, actual)
                bound, confirmed = lane.service.events[seq]
                if any(a > b for a, b in zip(confirmed, bound)):
                    c.frozen = True
            except BaseException:
                self.unknown(g)
                raise

    def unknown(self, g):
        c = self.coordinator
        with c._lock:
            self._lane(g, "started", "retiring")
            c.frozen = True
            for lane in self._lanes.values():
                lane.service.unknown = True
                lane.state = "unknown"
                if lane.grant is not None:
                    for key in lane.grant.claims:
                        if key in c.physical._claims:
                            c.physical.uncertain(key)

    def finish(self, g, *, fenced):
        c = self.coordinator
        with c._lock:
            lane = self._lane(g, "started")
            if fenced is not True:
                self.unknown(g)
                raise RuntimeError("group completion not confirmed")
            self._finish(g, lane)

    def _finish(self, g, lane):
        c = self.coordinator
        receipt = lane.service.receipt(lane.cancelled)
        for key in g.claims:
            claim = c.physical._claims[key]
            if claim.state != "active" or claim.holders or claim.grant != g.grant_id:
                raise RuntimeError("group claim cannot retire")
        for key in g.claims:
            claim = c.physical._claims[key]
            claim.grant = None
            if key not in g.resident_claims and key not in g.candidate_claims:
                c.physical.request_retirement(key)
        lane.state = "retiring"
        if receipt.over_bound:
            c.frozen = True

    def settle(self, g):
        c = self.coordinator
        with c._lock:
            lane = self._lane(g, "retiring")
            for key in g.claims:
                claim = c.physical._claims.get(key)
                if key in g.resident_claims:
                    if claim is None or claim.state != "active" or claim.grant is not None:
                        raise RuntimeError("resident group claim not safely detached")
                elif key in g.candidate_claims:
                    if claim is not None and (claim.state != "active"
                            or claim.role != "candidate" or claim.grant is not None):
                        raise RuntimeError("candidate group claim not safely detached")
                elif claim is not None:
                    raise RuntimeError("group window not actually retired")
            receipt = lane.service.receipt(lane.cancelled)
            lane.service.settle(receipt)
            tenant = g.operation.owner.tenant
            c.deficit[tenant] -= receipt.credits
            if receipt.credits:
                c._zero[tenant] = 0
            else:
                self._charge_zero(tenant)
            if receipt.over_bound:
                c.frozen = True
            del self._lanes[g.operation]
            if not self._lanes:
                self._close()
            return receipt
