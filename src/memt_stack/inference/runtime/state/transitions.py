"""Pure write/transfer transitions; callers own buffers, fences and completion IO."""

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.types import (
    OperationKind,
    PhysicalHostSlotLease,
    PhysicalSlotLease,
    StateOperation,
    StateRecord,
)
from memt_stack.inference.runtime.state.versions import (
    require_gpu,
    require_idle,
    validate_lease,
    validate_record,
)


def _begin(record, kind, target=None):
    record.operation_sequence += 1
    operation = StateOperation(
        record.handle,
        record.operation_sequence,
        kind,
        record.content_version,
        record.gpu_slot,
        record.host_slot,
        record.gpu_version,
        record.host_version,
        target,
        external_slot=record.external_slot,
        external_version=record.external_version,
    )
    record.pending = operation
    return operation


def validate_operation(record: StateRecord, operation: StateOperation, *, kind=None):
    validate_record(record)
    if (
        type(operation) is not StateOperation
        or record.pending != operation
        or operation.handle != record.handle
        or operation.sequence != record.operation_sequence
        or operation.content_version != record.content_version
        or operation.gpu_slot != record.gpu_slot
        or operation.host_slot != record.host_slot
        or operation.gpu_version != record.gpu_version
        or operation.host_version != record.host_version
        or operation.external_slot != record.external_slot
        or operation.external_version != record.external_version
        or (kind is not None and operation.kind != kind)
    ):
        raise SessionError("Stale, mismatched or completed state operation")


def begin_write(record: StateRecord) -> StateOperation:
    require_gpu(record)
    return _begin(record, OperationKind.WRITE)


def assign_destination_slot(record: StateRecord, lease) -> None:
    """Bind a reserved GPU slot to a candidate; no payload is transferred."""
    require_idle(record)
    if not record.destination:
        raise SessionError("Only a destination candidate can adopt an empty slot")
    if (
        record.gpu_slot is not None
        or record.host_slot is not None
        or record.external_slot is not None
    ):
        raise SessionError("Destination candidate already owns a physical slot")
    validate_lease(lease, PhysicalSlotLease)
    record.gpu_slot, record.gpu_version = lease, record.content_version


def complete_write(record: StateRecord, operation: StateOperation, *, has_memory=True):
    validate_operation(record, operation, kind=OperationKind.WRITE)
    if type(has_memory) is not bool:
        raise ValueError("has_memory must be a boolean")
    record.content_version += 1
    record.content_origin = (record.handle.state_id, record.content_version)
    record.gpu_version = record.content_version
    record.has_memory = has_memory
    record.destination = False
    record.pending = None


def fail_write(record: StateRecord, operation: StateOperation):
    validate_operation(record, operation, kind=OperationKind.WRITE)
    record.gpu_version = None
    record.poisoned = True
    record.pending = None


def begin_transfer(record: StateRecord, kind: OperationKind, target) -> StateOperation:
    require_idle(record)
    if record.external_slot is not None:
        raise SessionError("External storage owns its own data transfers")
    if type(kind) is not OperationKind:
        raise SessionError("Expected a transfer operation kind")
    if kind == OperationKind.H2D:
        validate_lease(target, PhysicalSlotLease)
        source_version, existing = record.host_version, record.gpu_slot
    elif kind == OperationKind.D2H:
        validate_lease(target, PhysicalHostSlotLease)
        source_version, existing = record.gpu_version, record.host_slot
    else:
        raise SessionError("Expected H2D or D2H operation")
    if source_version != record.content_version:
        raise SessionError("Transfer source is not the latest copy")
    if existing is not None and existing != target:
        raise SessionError("Transfer cannot orphan an existing target lease")
    return _begin(record, kind, target)


def complete_transfer(record: StateRecord, operation: StateOperation):
    validate_operation(record, operation)
    if operation.kind == OperationKind.H2D:
        record.gpu_slot = operation.target
        record.gpu_version = record.content_version
    elif operation.kind == OperationKind.D2H:
        record.host_slot = operation.target
        record.host_version = record.content_version
    else:
        raise SessionError("Expected a transfer operation")
    record.pending = None


def fail_transfer(record: StateRecord, operation: StateOperation):
    validate_operation(record, operation)
    # Retain ownership of even a partially written target, but invalidate its
    # content. Only the source remains authoritative; callers handle cleanup.
    if operation.kind == OperationKind.H2D:
        record.gpu_slot, record.gpu_version = operation.target, None
    elif operation.kind == OperationKind.D2H:
        record.host_slot, record.host_version = operation.target, None
    else:
        raise SessionError("Expected a transfer operation")
    record.pending = None


def cancel_operation(record: StateRecord, operation: StateOperation):
    """Only before payload work starts; caller must prove no writes were issued."""
    validate_operation(record, operation)
    record.pending = None


def begin_external_write(record: StateRecord) -> StateOperation:
    require_idle(record)
    if record.external_slot is None:
        raise SessionError("External write requires an allocated external slot")
    return _begin(record, OperationKind.EXTERNAL_WRITE)


def complete_external_write(record, operation, *, has_memory):
    validate_operation(record, operation, kind=OperationKind.EXTERNAL_WRITE)
    if type(has_memory) is not bool:
        raise ValueError("has_memory must be a boolean")
    record.content_version += 1
    record.content_origin = (record.handle.state_id, record.content_version)
    record.external_version = record.content_version
    record.has_memory = has_memory
    record.destination = False
    record.pending = None


def fail_external_write(record, operation):
    validate_operation(record, operation, kind=OperationKind.EXTERNAL_WRITE)
    record.external_version = None
    record.poisoned = True
    record.pending = None


def drop_gpu_copy(record: StateRecord) -> PhysicalSlotLease | None:
    """Detach metadata only. Actual release must wait for caller-owned GPU uses."""
    require_idle(record)
    if record.host_version != record.content_version:
        raise SessionError("Cannot drop the only latest state copy")
    lease = record.gpu_slot
    record.gpu_slot, record.gpu_version = None, None
    return lease
