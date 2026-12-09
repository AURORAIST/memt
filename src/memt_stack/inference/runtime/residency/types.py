"""Immutable admission requests and physical GPU bindings for one execution."""

from dataclasses import dataclass

from memt_stack.inference.protocol import CapacityError
from memt_stack.inference.runtime.state.types import PhysicalSlotLease, StateHandle


class ResidencyNotReady(CapacityError):
    """Admission must be retried before starting model execution."""


@dataclass(frozen=True, slots=True)
class ResidencyRequest:
    handle: StateHandle
    write: bool = False


@dataclass(frozen=True, slots=True)
class ResidentState:
    handle: StateHandle
    physical: PhysicalSlotLease
    content_version: int
    write: bool


@dataclass(frozen=True, slots=True)
class ResidencyLease:
    lease_id: int
    owner: object
    states: tuple[ResidentState, ...]
    graph: bool = False
