"""Service credits: bounded work vector, aggregate settlement, tenant totals."""

from dataclasses import dataclass

from .identifiers import Owner, identity, integer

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
