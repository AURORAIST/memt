"""Immutable identities and provider receipts shared by the ledgers."""

from dataclasses import dataclass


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
