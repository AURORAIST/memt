"""Per-tenant guarantees, bounded borrowing, aging and cost attribution.

One shared byte budget is partitioned into per-tenant ``reserved`` amounts plus
a shared remainder. A tenant always fits inside its reservation because only the
remainder is borrowable; anything above the reservation is a bounded, optional
borrow that is rejected before allocation when it would overshoot. Aging is
scoped to one tenant at a time so a large tenant's cold data can never flush a
small tenant's hot data.
"""

import math
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from memt_stack.inference.protocol import CapacityError


class Resource(StrEnum):
    HBM = "hbm"
    HOST = "host"
    SSD = "ssd"
    STAGING = "staging"
    CANDIDATE = "candidate"
    DOUBLE_BUFFER = "double_buffer"
    METADATA = "metadata"
    QUARANTINE = "quarantine"


class TenantQuotaError(CapacityError):
    """Admission refused before any resource is allocated."""

    def __init__(self, tenant_id, reason, resource=None):
        super().__init__(f"Tenant {tenant_id!r} refused: {reason}")
        self.tenant_id = tenant_id
        self.reason = reason
        self.resource = resource


@dataclass(frozen=True)
class TenantQuota:
    tenant_id: str
    reserved: tuple[tuple[str, int], ...] = ()
    borrow_limit_bytes: int = 0
    borrow_timeout_seconds: float | None = None

    def __post_init__(self):
        if not isinstance(self.tenant_id, str) or not self.tenant_id:
            raise ValueError("Tenants require a nonempty identity")
        values = []
        for entry in self.reserved:
            pair = tuple(entry)
            if len(pair) != 2:
                raise ValueError("Reservations require a resource and a byte count")
            name, nbytes = pair
            resource = Resource(name) if name in set(Resource) else None
            if resource is None or type(nbytes) is not int or nbytes < 0:
                raise ValueError("Reservations require a known resource and bytes")
            values.append((resource.value, nbytes))
        values.sort()
        if len({name for name, _ in values}) != len(values):
            raise ValueError("Duplicate reserved resource")
        object.__setattr__(self, "reserved", tuple(values))
        if type(self.borrow_limit_bytes) is not int or self.borrow_limit_bytes < 0:
            raise ValueError("Borrow limits must be a nonnegative integer")
        timeout = self.borrow_timeout_seconds
        if timeout is not None and (type(timeout) not in (int, float)
                                    or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Borrow timeouts must be positive seconds or None")

    def reserved_for(self, resource):
        return dict(self.reserved).get(Resource(resource).value, 0)


class ResourceTicket:
    """A held admission; releasing it returns every byte it charged."""

    __slots__ = (
        "tenant_id",
        "request_id",
        "session_id",
        "amounts",
        "shared",
        "acquired_at",
        "released",
        "_pool",
    )

    def __init__(self, pool, tenant_id, request_id, session_id, amounts, shared):
        self._pool = pool
        self.tenant_id = tenant_id
        self.request_id = request_id
        self.session_id = session_id
        self.amounts = MappingProxyType(dict(amounts))
        # Historical marginal charge, not the current ownership of shared bytes.
        self.shared = MappingProxyType(dict(shared))
        self.acquired_at = pool.clock()
        self.released = False

    @property
    def nbytes(self):
        return sum(self.amounts.values())

    @property
    def borrowed(self):
        return sum(self.shared.values())

    def release(self):
        self._pool.release(self)


@dataclass
class TenantSession:
    session_id: str
    tenant_id: str
    last_active: float
    resident: ResourceTicket | None = None


def _normalize(amounts):
    values = {}
    for name, nbytes in dict(amounts).items():
        resource = Resource(name)
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError("Resource amounts must be nonnegative integers")
        if nbytes:
            values[resource.value] = values.get(resource.value, 0) + nbytes
    return values


class TenantPool:
    def __init__(self, budgets, *, quotas=(), clock=None, default_tenant=None):
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._budgets = {}
        for name, nbytes in dict(budgets).items():
            resource = Resource(name)
            if nbytes is not None and (type(nbytes) is not int or nbytes < 0):
                raise ValueError("Budgets must be nonnegative integers or None")
            self._budgets[resource.value] = nbytes
        self._quotas = {}
        self._reserved_total = {}
        self._usage = {}
        self._shared_used = {}
        self._borrowed_since = {}
        self._sessions = {}
        self._requests = {}
        self._objects = {}
        self._tickets = set()
        self.default_tenant = default_tenant or "_default"
        for quota in quotas:
            self.register_tenant(quota)
        self._open = not self._quotas

    # -- identity ---------------------------------------------------------
    @property
    def clock(self):
        return self._clock

    def register_tenant(self, quota):
        if not isinstance(quota, TenantQuota):
            raise TypeError("Tenant quotas must be TenantQuota instances")
        with self._lock:
            if quota.tenant_id in self._quotas:
                raise ValueError(f"Tenant {quota.tenant_id!r} is already registered")
            if self._tickets or self._sessions or self._requests or self._objects:
                raise RuntimeError("Tenant registration requires an idle, unbound pool")
            proposed = dict(self._reserved_total)
            for name, nbytes in quota.reserved:
                total = proposed.get(name, 0) + nbytes
                budget = self._budgets.get(name)
                if budget is not None and total > budget:
                    raise ValueError(
                        f"Reservations for {name} exceed the shared budget"
                    )
                proposed[name] = total
            self._reserved_total = proposed
            self._quotas[quota.tenant_id] = quota
            self._open = False
        return quota

    def bind_session(self, session_id, tenant_id, *, resident=None):
        """Attach a session to a tenant and charge its resident bytes."""
        amounts = _normalize(resident or {})
        with self._lock:
            if session_id in self._sessions:
                raise ValueError(f"Session {session_id!r} is already bound")
            self._require_tenant(tenant_id)
            session = TenantSession(session_id, tenant_id, self._clock())
            if amounts:
                session.resident = self.admit(
                    tenant_id, amounts, session_id=session_id
                )
            self._sessions[session_id] = session
        return session

    def bind_request(self, request_id, tenant_id):
        with self._lock:
            self._require_tenant(tenant_id)
            self._requests[request_id] = tenant_id
        return request_id

    def tenant_for_session(self, session_id):
        session = self._sessions.get(session_id)
        return self.default_tenant if session is None else session.tenant_id

    def tenant_for_request(self, request_id):
        return self._requests.get(request_id, self.default_tenant)

    def bind_object(self, object_id, tenant_id):
        """Attribute an existing memory object to a tenant."""
        with self._lock:
            self._require_tenant(tenant_id)
            self._objects[object_id] = tenant_id
        return object_id

    def tenant_for_object(self, object_id):
        return self._objects.get(object_id, self.default_tenant)

    def touch(self, session_id):
        with self._lock:
            session = self._sessions[session_id]
            session.last_active = self._clock()

    def _require_tenant(self, tenant_id):
        if self._open:
            return
        if tenant_id not in self._quotas:
            raise TenantQuotaError(tenant_id, "unknown tenant")

    # -- admission --------------------------------------------------------
    def admit(self, tenant_id, amounts, *, request_id=None, session_id=None):
        """Reserve bytes now; raise ``TenantQuotaError`` before any allocation."""
        values = _normalize(amounts)
        with self._lock:
            if not self._open:
                self._require_tenant(tenant_id)
            for name, nbytes in values.items():
                budget = self._budgets.get(name)
                live = sum(usage.get(name, 0) for usage in self._usage.values())
                if budget is not None and live + nbytes > budget:
                    raise TenantQuotaError(tenant_id, f"shared {name} pool exhausted (total budget)", name)
            usage = self._usage.setdefault(
                tenant_id, {name: 0 for name in self._budgets}
            )
            quota = self._quotas.get(tenant_id)
            shared = {}
            if quota is not None and not self._open:
                borrowed_now = self._borrowed(tenant_id)
                for name, nbytes in values.items():
                    reserved = quota.reserved_for(name)
                    current = max(0, usage.get(name, 0) - reserved)
                    projected = max(0, usage.get(name, 0) + nbytes - reserved)
                    delta = projected - current
                    if not delta:
                        continue
                    self._require_shared(tenant_id, quota, name, delta, borrowed_now)
                    shared[name] = delta
                    borrowed_now += delta
            elif not self._open and quota is None:
                raise TenantQuotaError(tenant_id, "unknown tenant")
            return self._book(tenant_id, request_id, session_id, values, shared)

    def charge(self, tenant_id, amounts, *, request_id=None, session_id=None):
        """Charge bytes that are already allocated and cannot be refused.

        Used for quarantine, where refusing would not free the memory. The
        charge still moves the tenant above its limits, so every following
        admission is backpressured until the resource is collected.
        """
        values = _normalize(amounts)
        with self._lock:
            if not self._open:
                self._require_tenant(tenant_id)
            usage = self._usage.setdefault(
                tenant_id, {name: 0 for name in self._budgets}
            )
            quota = self._quotas.get(tenant_id)
            shared = {}
            if quota is not None and not self._open:
                for name, nbytes in values.items():
                    reserved = quota.reserved_for(name)
                    current = max(0, usage.get(name, 0) - reserved)
                    projected = max(0, usage.get(name, 0) + nbytes - reserved)
                    shared[name] = projected - current
            elif not self._open and quota is None:
                raise TenantQuotaError(tenant_id, "unknown tenant")
            return self._book(tenant_id, request_id, session_id, values, shared)

    def _book(self, tenant_id, request_id, session_id, values, shared):
        usage = self._usage[tenant_id]
        ticket = ResourceTicket(self, tenant_id, request_id, session_id, values, shared)
        before = self._borrowed(tenant_id)
        for name, nbytes in values.items():
            usage[name] = usage.get(name, 0) + nbytes
            if name in shared:
                self._shared_used[name] = self._shared_used.get(name, 0) + shared[name]
        if before == 0 and self._borrowed(tenant_id) > 0:
            self._borrowed_since[tenant_id] = ticket.acquired_at
        self._tickets.add(ticket)
        return ticket

    def _require_shared(self, tenant_id, quota, resource, delta, borrowed_now):
        budget = self._budgets.get(resource)
        capacity = None if budget is None else budget - self._reserved_total.get(
            resource, 0
        )
        if capacity is not None and self._shared_used.get(resource, 0) + delta > capacity:
            raise TenantQuotaError(
                tenant_id, f"shared {resource} pool exhausted", resource
            )
        if borrowed_now + delta > quota.borrow_limit_bytes:
            raise TenantQuotaError(tenant_id, "borrow limit exceeded", resource)
        timeout = quota.borrow_timeout_seconds
        if timeout is not None and self._overdue(tenant_id, timeout):
            raise TenantQuotaError(tenant_id, "borrow timeout exceeded", resource)

    def _borrowed(self, tenant_id):
        quota = self._quotas.get(tenant_id)
        if quota is None:
            return 0
        usage = self._usage.get(tenant_id, {})
        return sum(
            max(0, usage.get(name, 0) - quota.reserved_for(name))
            for name in usage
        )

    def _overdue(self, tenant_id, timeout):
        since = self._borrowed_since.get(tenant_id)
        return since is not None and self._clock() - since > timeout

    def release(self, ticket):
        self.return_bytes(ticket, dict(ticket.amounts))

    def return_bytes(self, ticket, amounts):
        """Return a proven unused subset of an active ticket without readmission."""
        values = _normalize(amounts)
        with self._lock:
            if ticket._pool is not self:
                raise RuntimeError("Resource ticket belongs to another pool")
            if ticket.released:
                raise RuntimeError("Resource ticket was already released")
            if ticket not in self._tickets:
                raise RuntimeError("Resource ticket is not active")
            usage = self._usage[ticket.tenant_id]
            quota = self._quotas.get(ticket.tenant_id)
            changes = {}
            # Borrowing belongs to aggregate tenant usage, not the ticket that
            # originally crossed its floor. Validate the entire release first.
            if any(n > ticket.amounts.get(name, 0) for name, n in values.items()):
                raise ValueError("cannot return more than ticket holds")
            for name, nbytes in values.items():
                before = usage.get(name, 0)
                after = before - nbytes
                if after < 0:
                    raise RuntimeError("Resource usage underflow")
                returned = 0
                if quota is not None:
                    floor = quota.reserved_for(name)
                    returned = max(0, before - floor) - max(0, after - floor)
                remaining = self._shared_used.get(name, 0) - returned
                if remaining < 0:
                    raise RuntimeError("Shared resource usage underflow")
                changes[name] = (after, remaining)
            for name, (after, remaining) in changes.items():
                usage[name] = after
                if quota is not None:
                    self._shared_used[name] = remaining
            if self._borrowed(ticket.tenant_id) == 0:
                self._borrowed_since.pop(ticket.tenant_id, None)
            remaining_amounts = {name: n - values.get(name, 0)
                                 for name, n in ticket.amounts.items()
                                 if n > values.get(name, 0)}
            ticket.amounts = MappingProxyType(remaining_amounts)
            if not remaining_amounts:
                ticket.released = True
                self._tickets.remove(ticket)

    # -- aging ------------------------------------------------------------
    def age(self, *, idle_timeout, now=None):
        """Release idle sessions per tenant; never evicts a hot session."""
        if type(idle_timeout) not in (int, float) or idle_timeout < 0:
            raise ValueError("Idle timeouts must be nonnegative seconds")
        now = self._clock() if now is None else now
        evicted = []
        with self._lock:
            idle = [s for s in self._sessions.values() if now - s.last_active >= idle_timeout]
            # Selection and ordering stay inside one tenant, so pressure from a
            # large tenant cannot choose a small tenant's sessions.
            for tenant_id in sorted({s.tenant_id for s in idle}):
                for session in sorted(
                    (s for s in idle if s.tenant_id == tenant_id),
                    key=lambda s: (s.last_active, s.session_id),
                ):
                    self._release_session(session)
                    evicted.append(session.session_id)
        return tuple(evicted)

    def release_session(self, session_id):
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            self._release_session(session)
            return True

    def _release_session(self, session):
        if session.resident is not None:
            session.resident.release()
            session.resident = None
        self._sessions.pop(session.session_id, None)

    # -- reporting --------------------------------------------------------
    def usage(self, tenant_id):
        with self._lock:
            return dict(self._usage.get(tenant_id, {}))

    def borrowed(self, tenant_id):
        with self._lock:
            return self._borrowed(tenant_id)

    def snapshot(self):
        with self._lock:
            by_tenant = {
                tenant_id: dict(usage) for tenant_id, usage in self._usage.items()
            }
            for tenant_id, quota in self._quotas.items():
                by_tenant.setdefault(
                    tenant_id, {name: 0 for name in self._budgets}
                )
            totals = {}
            for usage in by_tenant.values():
                for name, nbytes in usage.items():
                    totals[name] = totals.get(name, 0) + nbytes
            return {
                "by_tenant": by_tenant,
                "borrowed": {
                    tenant_id: self._borrowed(tenant_id) for tenant_id in by_tenant
                },
                "budgets": dict(self._budgets),
                "shared_used": dict(self._shared_used),
                "borrowed_since": dict(self._borrowed_since),
                "sessions": {
                    session_id: session.tenant_id
                    for session_id, session in self._sessions.items()
                },
                "totals": totals,
            }

