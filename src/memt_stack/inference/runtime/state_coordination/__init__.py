"""Strict D0 state accounting and single-grant coordination (U2-B/C/D).

Provider evidence is a trusted, internal contract, not GPU/IO verification here.
Do not run alongside legacy physical charges for the same allocations. U3 must
wire authoritative allocation, completion and readiness evidence to this API.
"""

from .coordinator import StateCoordinator
from .group import GrantGroup
from .identifiers import (
    AllocationKey,
    Owner,
    PreparedReceipt,
    RetirementReceipt,
    ReaderLease,
    identity,
    integer,
)
from .physical_ledger import PhysicalLedger
from .service_ledger import (
    ZERO,
    CostProfile,
    CostReceipt,
    Grant,
    Operation,
    ServiceLedger,
    vector,
)

__all__ = [
    "AllocationKey",
    "CostProfile",
    "CostReceipt",
    "Grant",
    "GrantGroup",
    "Operation",
    "Owner",
    "PhysicalLedger",
    "PreparedReceipt",
    "RetirementReceipt",
    "ReaderLease",
    "ServiceLedger",
    "StateCoordinator",
    "ZERO",
    "identity",
    "integer",
    "vector",
]
