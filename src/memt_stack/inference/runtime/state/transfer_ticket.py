"""Transfer receipts retain metadata and tensor owners until confirmed completion."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.types import StateOperation, StateRecord


class TransferStatus(StrEnum):
    SUBMITTED = "submitted"
    COMPLETED = "completed"
    FAILED = "failed"
    QUARANTINED = "quarantined"


@dataclass(eq=False)
class TransferTicket:
    """Callers treat fields as read-only and finalize through the owning engine."""

    transfer_id: int
    engine_identity: object
    owner: object
    record: StateRecord
    operation: StateOperation
    source: Any
    source_lease: Any
    destination: Any
    destination_lease: Any
    buffers: tuple
    stream: Any
    dependencies: tuple
    event: Any = None
    drained: bool = False
    error: BaseException | None = None
    status: TransferStatus = TransferStatus.SUBMITTED


class TransferError(SessionError):
    def __init__(self, ticket: TransferTicket):
        self.ticket = ticket
        super().__init__(
            f"Transfer {ticket.transfer_id} {ticket.status}: {ticket.error}"
        )


# If completion cannot be proven (e.g. a broken CUDA context), GC must not free
# pinned buffers still potentially referenced by DMA. Recover through wait(),
# or retain these owners until process shutdown.
QUARANTINED_TICKETS: dict[int, TransferTicket] = {}
