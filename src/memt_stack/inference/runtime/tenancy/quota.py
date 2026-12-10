"""Per-tenant quotas: reserved floors and bounded borrowing."""

import math
from dataclasses import dataclass
from enum import StrEnum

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


def normalize(amounts):
    """Merge resource amounts into canonical string keys."""
    values = {}
    for name, nbytes in dict(amounts).items():
        resource = Resource(name)
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError("Resource amounts must be nonnegative integers")
        if nbytes:
            values[resource.value] = values.get(resource.value, 0) + nbytes
    return values
