"""Logical state identities and distinct host/device physical lease types."""

from dataclasses import dataclass
from enum import StrEnum

from memt_stack.inference.protocol import SessionError


@dataclass(frozen=True, slots=True)
class StateHandle:
    """Worker-local logical identity; IDs are never reused in this process."""

    state_id: int


@dataclass(frozen=True, slots=True)
class PhysicalSlotLease:
    slot_id: int
    generation: int


@dataclass(frozen=True, slots=True)
class PhysicalHostSlotLease:
    slot_id: int
    generation: int


@dataclass
class StateRecord:
    handle: StateHandle
    gpu_slot: PhysicalSlotLease | None = None
    content_version: int = 0
    has_memory: bool = False
    host_slot: PhysicalHostSlotLease | None = None
    gpu_version: int | None = None
    host_version: int | None = None
    poisoned: bool = False
    operation_sequence: int = 0
    pending: "StateOperation | None" = None
    # A transaction candidate owns a write destination, not published content:
    # its GPU bytes are unspecified until the first successful commit write.
    destination: bool = False
    # Logical allocator token; external storage owns physical placement.
    external_slot: PhysicalSlotLease | None = None
    external_version: int | None = None
    # Clones retain published content identity; every successful write starts
    # a new identity independently of physical slot reuse or transaction IDs.
    content_origin: tuple[int, int] | None = None
    # Immutable logical ownership, independent of slot generation and content version.
    tenant_id: str | None = None

    @property
    def physical(self) -> PhysicalSlotLease:
        """Compatibility access requires a usable, current GPU copy."""
        if (
            self.gpu_slot is None
            or self.poisoned
            or self.pending is not None
            or self.gpu_version != self.content_version
        ):
            raise SessionError("State has no usable latest GPU copy")
        return self.gpu_slot


class ResidencyStatus(StrEnum):
    EMPTY = "empty"
    DESTINATION = "destination"
    GPU_ONLY = "gpu_only"
    HOST_ONLY = "host_only"
    EXTERNAL = "external"
    EXTERNAL_WRITE_PENDING = "external_write_pending"
    GPU_CLEAN = "gpu_clean"
    GPU_DIRTY = "gpu_dirty"
    H2D_PENDING = "h2d_pending"
    D2H_PENDING = "d2h_pending"
    GPU_WRITE_PENDING = "gpu_write_pending"
    HOST_WRITE_PENDING = "host_write_pending"
    POISONED = "poisoned"


class OperationKind(StrEnum):
    WRITE = "write"
    HOST_WRITE = "host_write"
    EXTERNAL_WRITE = "external_write"
    H2D = "h2d"
    D2H = "d2h"


@dataclass(frozen=True, slots=True)
class StateOperation:
    """One worker-local operation; captured leases are not allocator validation."""

    handle: StateHandle
    sequence: int
    kind: OperationKind
    content_version: int
    gpu_slot: PhysicalSlotLease | None
    host_slot: PhysicalHostSlotLease | None
    gpu_version: int | None
    host_version: int | None
    target: PhysicalSlotLease | PhysicalHostSlotLease | None = None
    external_slot: PhysicalSlotLease | None = None
    external_version: int | None = None
