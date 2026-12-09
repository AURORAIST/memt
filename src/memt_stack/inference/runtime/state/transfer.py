"""Worker-local asynchronous H2D/D2H engine, independent of serving/admission.

Calls are serialized on the worker's control thread. The engine owns the DMA
stream; tickets retain both pools and buffers. Call poll/wait to publish versions
and use close() or a context manager to drain outstanding transfers.
"""

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.metrics import RuntimeMetrics
from memt_stack.inference.runtime.state.copy_validation import validate_copy
from memt_stack.inference.runtime.state.staging import copy_through_staging, validate_staging
from memt_stack.inference.runtime.state.transfer_completion import (
    arm_fence,
    poll_ticket,
    wait_ticket,
)
from memt_stack.inference.runtime.state.transfer_ticket import TransferStatus, TransferTicket
from memt_stack.inference.runtime.state.transitions import begin_transfer, cancel_operation
from memt_stack.inference.runtime.state.types import OperationKind


class StateTransferEngine:
    def __init__(self, device="cuda", *, staging=None, metrics=None):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("State transfers require a CUDA device")
        validate_staging(staging)
        self.device = torch.device(
            "cuda",
            device.index if device.index is not None else torch.cuda.current_device(),
        )
        self.staging = staging
        self.metrics = metrics or RuntimeMetrics()
        self.stream = torch.cuda.Stream(device=self.device)
        self._identity = object()
        self._next_id = 0
        self._pending: dict[int, TransferTicket] = {}
        self._closed = False

    @property
    def active_transfers(self):
        return len(self._pending)

    def pending_for(self, record):
        """Find a retained ticket after an interrupted submission."""
        return next((t for t in self._pending.values() if t.record is record), None)

    def submit_h2d(
        self,
        record,
        host_pool,
        device_pool,
        target,
        *,
        wait_events=(),
        consumer_stream=None,
    ):
        """Use a reserved target; fence prior uses and order the consumer stream.

        wait_events must cover prior uses on streams other than the caller's
        current stream. Post-launch errors are deferred to poll/wait.
        """
        return self._submit(
            record,
            OperationKind.H2D,
            host_pool,
            record.host_slot,
            device_pool,
            target,
            wait_events=wait_events,
            consumer_stream=consumer_stream,
        )

    def submit_d2h(self, record, device_pool, host_pool, target, *, wait_events=()):
        """Wait for the current stream plus supplied writer/last-use events."""
        return self._submit(
            record,
            OperationKind.D2H,
            device_pool,
            record.gpu_slot,
            host_pool,
            target,
            wait_events=wait_events,
        )

    @torch.no_grad()
    def _submit(
        self,
        record,
        kind,
        source,
        source_lease,
        destination,
        target,
        *,
        wait_events,
        consumer_stream=None,
    ):
        if self._closed:
            raise SessionError("Transfer engine is closed")
        h2d = kind == OperationKind.H2D
        devices = ("cpu", "cuda") if h2d else ("cuda", "cpu")
        buffers = validate_copy(
            source, source_lease, destination, target, devices=devices
        )
        gpu_pool = destination if h2d else source
        if next(iter(gpu_pool.storage.values())).device != self.device:
            raise ValueError("Transfer engine and GPU pool devices do not match")
        current = torch.cuda.current_stream(self.device)
        consumer = current if consumer_stream is None else consumer_stream
        if h2d and consumer.device != self.device:
            raise ValueError("Consumer stream must use the transfer engine device")
        dependencies = tuple(wait_events)
        for event in dependencies:
            if event.device is None or event.device != self.device:
                raise ValueError(
                    "Transfer dependencies must be recorded on the same GPU"
                )
        ready = torch.cuda.Event()
        ready.record(current)
        owner = object()
        source.acquire_transfer(source_lease, owner)
        try:
            destination.acquire_transfer(target, owner)
        except BaseException:
            source.release_transfer(source_lease, owner)
            raise
        try:
            operation = begin_transfer(record, kind, target)
        except BaseException:
            destination.release_transfer(target, owner)
            source.release_transfer(source_lease, owner)
            raise
        try:
            ticket = TransferTicket(
                self._next_id,
                self._identity,
                owner,
                record,
                operation,
                source,
                source_lease,
                destination,
                target,
                buffers,
                self.stream,
                (ready, *dependencies),
            )
            self._next_id += 1
            self._pending[ticket.transfer_id] = ticket
        except BaseException:
            cancel_operation(record, operation)
            destination.release_transfer(target, owner)
            source.release_transfer(source_lease, owner)
            raise
        interruption = None
        try:
            with torch.cuda.stream(self.stream):
                for event in ticket.dependencies:
                    self.stream.wait_event(event)
                for buffer in buffers:
                    source_view, destination_view = buffer.source, buffer.destination
                    if self.staging is None:
                        destination_view.copy_(source_view, non_blocking=True)
                    elif h2d:
                        copy_through_staging(
                            source_view,
                            destination_view,
                            self.staging,
                            to_host=False,
                        )
                    else:
                        copy_through_staging(
                            destination_view,
                            source_view,
                            self.staging,
                            to_host=True,
                        )
        except BaseException as error:
            # Post-launch failures are reported by poll/wait after fencing any
            # already queued work. A failed submit never loses its buffer owners.
            ticket.error = error
            if not isinstance(error, Exception):
                interruption = error
        finally:
            arm_fence(ticket)
        if interruption is not None:
            raise interruption
        if h2d and ticket.event is not None:
            consumer.wait_event(ticket.event)
        direction = "h2d" if h2d else "d2h"
        self.metrics.increment("memt_transfer_total", direction=direction)
        self.metrics.increment(
            "memt_transfer_bytes_total",
            sum(b.source.numel() * b.source.element_size() for b in buffers),
            direction=direction,
        )
        return ticket

    def _check(self, ticket):
        if (
            not isinstance(ticket, TransferTicket)
            or ticket.engine_identity is not self._identity
        ):
            raise SessionError("Transfer ticket belongs to another engine")

    def poll(self, ticket) -> bool:
        self._check(ticket)
        try:
            return poll_ticket(ticket)
        finally:
            self._retire(ticket)

    def wait(self, ticket) -> bool:
        self._check(ticket)
        try:
            return wait_ticket(ticket)
        finally:
            self._retire(ticket)

    def _retire(self, ticket):
        if ticket.status in (TransferStatus.COMPLETED, TransferStatus.FAILED):
            self._pending.pop(ticket.transfer_id, None)

    def close(self):
        errors = []
        for ticket in tuple(self._pending.values()):
            try:
                self.wait(ticket)
            except Exception as error:
                errors.append(error)
        self._closed = not self._pending
        if errors:
            raise errors[0]

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note(f"Transfer cleanup also failed: {cleanup}")

    def __del__(self):
        if getattr(self, "_pending", None):
            try:
                self.close()
            except Exception:
                # Completion failures retain owners in QUARANTINED_TICKETS.
                pass
