"""Host administrative writes use their own tokens and confirmation rules."""

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.transitions import _begin, validate_operation
from memt_stack.inference.runtime.state.types import OperationKind
from memt_stack.inference.runtime.state.versions import require_idle


def begin_host_write(record):
    require_idle(record)
    if record.host_slot is None:
        raise SessionError("Host write requires an allocated Host slot")
    return _begin(record, OperationKind.HOST_WRITE)


def complete_host_write(record, operation, *, has_memory):
    validate_operation(record, operation, kind=OperationKind.HOST_WRITE)
    if type(has_memory) is not bool:
        raise ValueError("has_memory must be a boolean")
    record.content_version += 1
    record.content_origin = (record.handle.state_id, record.content_version)
    record.host_version = record.content_version
    record.has_memory = has_memory
    # The first successful write turns a candidate into publishable content.
    record.destination = False
    record.pending = None


def fail_host_write(record, operation):
    validate_operation(record, operation, kind=OperationKind.HOST_WRITE)
    record.host_version = None
    record.poisoned = True
    record.pending = None
