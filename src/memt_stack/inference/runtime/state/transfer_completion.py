"""CUDA completion, generation checks and version publication for transfer tickets."""

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.transfer_ticket import (
    QUARANTINED_TICKETS,
    TransferError,
    TransferStatus,
    TransferTicket,
)
from memt_stack.inference.runtime.state.transitions import (
    complete_transfer,
    fail_transfer,
    validate_operation,
)


def quarantine(ticket: TransferTicket, error: Exception):
    if ticket.error is None:
        ticket.error = error
    elif ticket.error is not error:
        ticket.error.add_note(f"Transfer completion also failed: {error}")
    ticket.status = TransferStatus.QUARANTINED
    QUARANTINED_TICKETS[id(ticket)] = ticket


def _record_event(stream):
    event = torch.cuda.Event()
    event.record(stream)
    return event


def arm_fence(ticket: TransferTicket):
    """Fence even partially queued copies; a failed fence needs a stream drain."""
    try:
        ticket.event = _record_event(ticket.stream)
    except Exception as error:
        ticket.event = None
        ticket.error = ticket.error or error
        try:
            ticket.stream.synchronize()
            ticket.drained = True
        except Exception as drain_error:
            quarantine(ticket, drain_error)


def _terminal(ticket):
    if ticket.status == TransferStatus.COMPLETED:
        return True
    if ticket.status in (TransferStatus.FAILED, TransferStatus.QUARANTINED):
        raise TransferError(ticket) from ticket.error
    return False


def _finalize(ticket):
    try:
        ticket.source.validate_access(ticket.source_lease, owner=ticket.owner)
        ticket.destination.validate_access(ticket.destination_lease, owner=ticket.owner)
        validate_operation(ticket.record, ticket.operation)
        for buffer in ticket.buffers:
            if (
                ticket.source.storage.get(buffer.layer) is not buffer.source_owner
                or ticket.destination.storage.get(buffer.layer)
                is not buffer.destination_owner
            ):
                raise SessionError(
                    "Transfer pool buffers changed while DMA was pending"
                )
    except Exception as error:
        quarantine(ticket, error)
        raise TransferError(ticket) from error
    if ticket.error is None:
        complete_transfer(ticket.record, ticket.operation)
        if ticket.operation.kind.value == "h2d":
            ticket.destination.set_content_version(
                ticket.destination_lease, ticket.record.content_version
            )
        ticket.status = TransferStatus.COMPLETED
    else:
        fail_transfer(ticket.record, ticket.operation)
        if ticket.operation.kind.value == "h2d":
            ticket.destination.set_content_version(ticket.destination_lease, None)
        ticket.status = TransferStatus.FAILED
    ticket.destination.release_transfer(ticket.destination_lease, ticket.owner)
    ticket.source.release_transfer(ticket.source_lease, ticket.owner)
    QUARANTINED_TICKETS.pop(id(ticket), None)
    return _terminal(ticket)


def poll_ticket(ticket: TransferTicket) -> bool:
    if _terminal(ticket):
        return True
    try:
        ready = ticket.drained or ticket.event.query()
    except Exception as error:
        quarantine(ticket, error)
        raise TransferError(ticket) from error
    if not ready:
        return False
    return _finalize(ticket)


def wait_ticket(ticket: TransferTicket) -> bool:
    if ticket.status in (TransferStatus.COMPLETED, TransferStatus.FAILED):
        return _terminal(ticket)
    try:
        if ticket.status == TransferStatus.QUARANTINED:
            ticket.stream.synchronize()
            ticket.drained = True
        elif not ticket.drained:
            ticket.event.synchronize()
    except Exception as error:
        quarantine(ticket, error)
        raise TransferError(ticket) from error
    return _finalize(ticket)
