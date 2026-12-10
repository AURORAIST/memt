"""Physical commitments backed by one TenantPool entitlement ticket each."""

from dataclasses import dataclass, field
from threading import RLock
from time import monotonic_ns
from types import MappingProxyType

from ..tenancy import TenantPool, TenantQuotaError
from .identifiers import AllocationKey, Owner, identity, integer

try:
    from memt_stack.matrix_memory.telemetry import ResourceRecorder
except ImportError:  # pragma: no cover - 兼容裁剪安装
    ResourceRecorder = None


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
                 max_holders=4096, clock=monotonic_ns, lock=None, recorder=None):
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
        # 统一资源事件记录器：只观测分配/释放/隔离，不影响准入与调度。
        if recorder is None and ResourceRecorder is not None:
            recorder = ResourceRecorder(clock=clock)
        self.telemetry = recorder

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
            self._record_backing(ticket, tenant, pool, nbytes)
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
                self._record_backing_return(ticket, pool, None)
            elif nbytes is not None:
                self._record_backing_return(ticket, pool, nbytes)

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
            self._record_allocation(c, claim, allocation)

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
            self._record_release(c, claim, "quarantine")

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
            self._record_release(c, receipt.claim, "freed")

    # -- 统一资源事件（只观测） ------------------------------------------
    def _record_allocation(self, c, claim, allocation):
        if self.telemetry is None:
            return
        try:
            self.telemetry.allocation(
                c.pool, c.role, claim, c.nbytes,
                tenant=c.owner.tenant, session=c.owner.session,
                transaction=c.owner.transaction,
                detail=(("role", c.role), ("pinned", str(c.pinned).lower()),
                        ("allocation", f"{allocation.pool}:{allocation.epoch}:"
                                       f"{allocation.generation}")),
            )
        except Exception:
            # 观测失败不得改变准入/调度路径。
            return

    def _record_release(self, c, claim, status):
        if self.telemetry is None or c.allocation is None:
            return
        try:
            self.telemetry.release(
                c.pool, claim, status=status, nbytes=c.nbytes,
                tenant=c.owner.tenant, session=c.owner.session,
                transaction=c.owner.transaction,
                detail=(("role", c.role),),
            )
        except Exception:
            return

    def _record_backing(self, ticket, tenant, pool, nbytes):
        if self.telemetry is None:
            return
        try:
            self.telemetry.allocation(
                pool, "backing", f"backing-{id(ticket)}", nbytes, tenant=tenant,
            )
        except Exception:
            return

    def _record_backing_return(self, ticket, pool, nbytes):
        if self.telemetry is None:
            return
        try:
            identity_key = f"backing-{id(ticket)}"
            if nbytes is None:
                self.telemetry.release(pool, identity_key)
            else:
                self.telemetry.shrink(pool, identity_key, nbytes)
        except Exception:
            return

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
