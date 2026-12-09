"""Pure metadata invariants and latest-copy classification; no tensor or IO code."""

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.types import (
    OperationKind,
    PhysicalHostSlotLease,
    PhysicalSlotLease,
    ResidencyStatus,
    StateHandle,
    StateOperation,
    StateRecord,
)


def validate_lease(lease, lease_type):
    if (
        type(lease) is not lease_type
        or type(lease.slot_id) is not int
        or lease.slot_id < 0
        or type(lease.generation) is not int
        or lease.generation < 1
    ):
        raise SessionError("Invalid physical lease metadata")


def validate_record(record: StateRecord) -> None:
    if (
        type(record.handle) is not StateHandle
        or type(record.handle.state_id) is not int
        or record.handle.state_id < 0
        or type(record.content_version) is not int
        or record.content_version < 0
        or type(record.operation_sequence) is not int
        or record.operation_sequence < 0
        or type(record.has_memory) is not bool
        or type(record.poisoned) is not bool
        or type(record.destination) is not bool
    ):
        raise SessionError("Invalid logical state metadata")
    if record.destination and (record.has_memory or record.host_version is not None):
        raise SessionError("A destination state cannot own confirmed content")
    if record.external_slot is not None:
        if record.gpu_slot is not None or record.host_slot is not None:
            raise SessionError("External state cannot also own GPU/Host slots")
        if record.destination and record.external_version is not None:
            raise SessionError("External destination cannot own confirmed content")
    for lease, version, kind in (
        (record.external_slot, record.external_version, PhysicalSlotLease),
        (record.gpu_slot, record.gpu_version, PhysicalSlotLease),
        (record.host_slot, record.host_version, PhysicalHostSlotLease),
    ):
        if lease is not None:
            validate_lease(lease, kind)
        if version is not None and (
            lease is None
            or type(version) is not int
            or not 0 <= version <= record.content_version
        ):
            raise SessionError("Invalid state copy version")
    if record.pending is not None:
        operation = record.pending
        if (
            type(operation) is not StateOperation
            or type(operation.kind) is not OperationKind
            or type(operation.sequence) is not int
            or operation.sequence < 1
            or operation.handle != record.handle
            or operation.sequence != record.operation_sequence
            or type(operation.content_version) is not int
            or operation.content_version != record.content_version
            or operation.gpu_slot != record.gpu_slot
            or operation.host_slot != record.host_slot
            or operation.gpu_version != record.gpu_version
            or operation.host_version != record.host_version
            or operation.external_slot != record.external_slot
            or operation.external_version != record.external_version
            or record.poisoned
        ):
            raise SessionError("Invalid pending state operation")
        if record.external_slot is not None and operation.kind != OperationKind.EXTERNAL_WRITE:
            raise SessionError("External state cannot enter native transfer/write paths")
        if operation.kind == OperationKind.EXTERNAL_WRITE:
            if (
                operation.target is not None
                or record.external_slot is None
                or (not record.destination and record.external_version != record.content_version)
            ):
                raise SessionError("Invalid pending external writer")
        elif operation.kind == OperationKind.WRITE:
            if (
                operation.target is not None
                or record.gpu_version != record.content_version
            ):
                raise SessionError("Invalid pending writer")
        elif operation.kind == OperationKind.HOST_WRITE:
            if operation.target is not None or record.host_slot is None:
                raise SessionError("Invalid pending Host writer")
        else:
            h2d = operation.kind == OperationKind.H2D
            validate_lease(
                operation.target, PhysicalSlotLease if h2d else PhysicalHostSlotLease
            )
            source = record.host_version if h2d else record.gpu_version
            target = record.gpu_slot if h2d else record.host_slot
            if source != record.content_version or (
                target is not None and operation.target != target
            ):
                raise SessionError("Invalid pending transfer")
    if record.poisoned:
        return
    if record.external_slot is not None:
        if not record.destination and record.external_version != record.content_version:
            raise SessionError("External state has no confirmed latest content")
        return
    if record.gpu_slot is None and record.host_slot is None:
        if record.has_memory or record.pending is not None:
            raise SessionError(
                "Unmaterialized state cannot contain memory or an operation"
            )
    elif (
        not record.destination
        and record.gpu_version != record.content_version
        and record.host_version != record.content_version
    ):
        raise SessionError("State has no confirmed latest copy")


def residency_status(record: StateRecord) -> ResidencyStatus:
    validate_record(record)
    if record.poisoned:
        return ResidencyStatus.POISONED
    if record.pending is not None:
        return {
            OperationKind.WRITE: ResidencyStatus.GPU_WRITE_PENDING,
            OperationKind.EXTERNAL_WRITE: ResidencyStatus.EXTERNAL_WRITE_PENDING,
            OperationKind.HOST_WRITE: ResidencyStatus.HOST_WRITE_PENDING,
            OperationKind.H2D: ResidencyStatus.H2D_PENDING,
            OperationKind.D2H: ResidencyStatus.D2H_PENDING,
        }[record.pending.kind]
    if record.external_slot is not None:
        return ResidencyStatus.DESTINATION if record.destination else ResidencyStatus.EXTERNAL
    if record.gpu_slot is None and record.host_slot is None:
        return ResidencyStatus.EMPTY
    if record.destination:
        return ResidencyStatus.DESTINATION
    if record.gpu_version == record.content_version:
        if record.host_slot is None:
            return ResidencyStatus.GPU_ONLY
        if record.host_version == record.content_version:
            return ResidencyStatus.GPU_CLEAN
        return ResidencyStatus.GPU_DIRTY
    return ResidencyStatus.HOST_ONLY


def require_idle(record: StateRecord) -> None:
    validate_record(record)
    if record.poisoned or record.pending is not None:
        raise SessionError("State is poisoned or has an unfinished operation")


def require_gpu(record: StateRecord) -> None:
    require_idle(record)
    if record.gpu_slot is None or record.gpu_version != record.content_version:
        raise SessionError("State requires a latest GPU copy; resolve never migrates")
