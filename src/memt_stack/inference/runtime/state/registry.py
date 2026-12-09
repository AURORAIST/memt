"""Logical state ownership and content metadata, independent of physical pools."""

from functools import wraps
from threading import RLock

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.errors import raise_storage_error
from memt_stack.inference.runtime.state.host_transitions import (
    begin_host_write,
    complete_host_write,
    fail_host_write,
)
from memt_stack.inference.runtime.state.reclamation import StateReclaimer
from memt_stack.inference.runtime.state.storage import StateStorage
from memt_stack.inference.runtime.state.transitions import (
    assign_destination_slot,
    begin_external_write,
    begin_write,
    cancel_operation,
    complete_external_write,
    complete_write,
    fail_external_write,
    fail_write,
    validate_operation,
)
from memt_stack.inference.runtime.state.types import (
    OperationKind,
    StateHandle,
    StateOperation,
    StateRecord,
)
from memt_stack.inference.runtime.state.versions import (
    require_gpu,
    require_idle,
    validate_record,
)


def state_locked(method):
    """Serialize state metadata, residency decisions and physical lease changes."""

    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._state_lock:
            return method(self, *args, **kwargs)

    return locked


class StateRegistry:
    """Own logical states independently of their physical GPU slots.

    Allocation, reset and reclamation require WorkerControl's stream fence.
    Commit metadata advances at successful forward completion.
    """

    def __init__(self, pool: StatePool, *, host_pool=None):
        self._state_lock = RLock()
        self.pool = pool
        self.host_pool = host_pool
        self.external_storage = getattr(pool, "external_storage", False)
        if self.external_storage and host_pool is not None:
            raise ValueError("External storage cannot be combined with MemT HostStatePool")
        if host_pool is not None and pool.geometry != host_pool.geometry:
            raise ValueError("Host and GPU state geometries must match")
        self.records: dict[StateHandle, StateRecord] = {}
        self._next_state_id = 0
        self.storage = StateStorage(self)
        self.reclaimer = StateReclaimer(self)

    @state_locked
    def create_empty(self, *, materialize=True, tenant_id=None) -> StateHandle:
        self._validate_tenant(tenant_id)
        return self.storage.create_empty(materialize=materialize, tenant_id=tenant_id)

    def _validate_tenant(self, tenant_id):
        if tenant_id is None:
            return
        if not self.external_storage or not isinstance(tenant_id, str) or not tenant_id:
            raise SessionError("Tenant identity requires external state storage")
        runtime = getattr(self.pool.matrix_delegate, "runtime", None)
        limits = getattr(runtime, "_backing_limits", None)
        if limits is None or tenant_id not in limits:
            raise SessionError("Unregistered backing tenant")

    @state_locked
    def materialize(self, handle: StateHandle) -> None:
        """Give an EMPTY logical state its first physical home on demand."""
        self.storage.materialize(handle)

    @state_locked
    def inspect(self, handle: StateHandle) -> StateRecord:
        """Inspect metadata even when poisoned/pending, without returning usable payload."""
        record = self.records.get(handle)
        if record is None:
            raise SessionError("Unknown or released StateHandle")
        validate_record(record)
        if record.external_slot is not None:
            if not self.external_storage:
                raise SessionError("External state requires an external pool")
            self.pool.validate_slot(record.external_slot)
            if not record.destination and record.pending is None and not record.poisoned:
                self.pool.validate_content_version(record.external_slot, record.external_version)
        elif self.external_storage and (record.gpu_slot is not None or record.host_slot is not None):
            raise SessionError("External registry cannot own native state copies")
        if record.gpu_slot is not None:
            self.pool.validate_slot(record.gpu_slot)
            if (
                record.gpu_version is not None
                and not record.destination
                and record.pending is None
                and not record.poisoned
            ):
                self.pool.validate_content_version(record.gpu_slot, record.gpu_version)
        if record.host_slot is not None and self.host_pool is not None:
            self.host_pool.validate_slot(record.host_slot)
        return record

    @state_locked
    def resolve(self, handle: StateHandle) -> StateRecord:
        record = self.inspect(handle)
        if handle in self.reclaimer.retired:
            raise SessionError("State is retired")
        require_idle(record)
        if record.external_slot is not None:
            self.pool.validate_read(record.external_slot)
        if record.gpu_slot is not None:
            self.pool.validate_read(record.gpu_slot)
        return record

    @state_locked
    def clone(self, source: StateHandle) -> StateHandle:
        return self.storage.clone(source)

    @state_locked
    def create_destination(self, content_version: int, *, tenant_id=None) -> StateHandle:
        self._validate_tenant(tenant_id)
        return self.storage.create_destination(content_version, tenant_id=tenant_id)

    @state_locked
    def materialize_destination(self, handle: StateHandle) -> None:
        """Give a candidate its write destination before payload work starts."""
        record = self.inspect(handle)
        if not record.destination:
            self.storage.materialize(handle)
            return
        require_idle(record)
        if self.external_storage:
            if record.external_slot is None:
                record.external_slot = (self.pool.take_slot(tenant_id=record.tenant_id)
                                        if record.tenant_id is not None else self.pool.take_slot())
            return
        if self.host_pool is not None:
            # A Host-backed candidate imports into a Host destination, so an
            # empty snapshot never consumes a scarce device slot.
            if record.host_slot is None:
                record.host_slot = self.host_pool.take_slot()
            return
        if record.gpu_slot is not None:
            return
        assign_destination_slot(record, self.pool.take_slot())

    @state_locked
    def prepare_import(self, handle: StateHandle):
        """Return the writable snapshot target, allocating a Host home if needed."""
        record = self.inspect(handle)
        require_idle(record)
        if self.external_storage:
            self.materialize_destination(handle)
            self.pool.validate_access(record.external_slot)
            return self.pool, record.external_slot
        if self.host_pool is not None:
            if record.host_slot is None:
                record.host_slot = self.host_pool.take_slot()
            self.host_pool.validate_access(record.host_slot)
            return self.host_pool, record.host_slot
        if record.gpu_slot is None:
            if record.destination:
                assign_destination_slot(record, self.pool.take_slot())
            else:
                # An EMPTY published state imports into its first GPU home.
                self.storage.materialize(handle)
        return self.pool, record.gpu_slot

    @state_locked
    def release(self, handle: StateHandle) -> None:
        self.reclaimer.release(handle)

    @state_locked
    def begin_import(self, handle: StateHandle):
        if self.external_storage:
            self.materialize_destination(handle)
            return self.begin_write(handle)
        if self.host_pool is None:
            return self.begin_write(handle)
        record = self.resolve(handle)
        if record.host_slot is None:
            if not record.destination:
                raise SessionError("Host import requires an allocated Host slot")
            record.host_slot = self.host_pool.take_slot()
        self.host_pool.validate_access(record.host_slot)
        if record.gpu_slot is not None:
            self.pool.validate_access(record.gpu_slot)
        return begin_host_write(record)

    @state_locked
    def begin_write(self, handle: StateHandle, *, owner=None) -> StateOperation:
        record = self.resolve(handle)
        if self.external_storage:
            if record.external_slot is None:
                raise SessionError("External write requires an allocated external slot")
            self.pool.validate_access(record.external_slot, owner=owner)
            return begin_external_write(record)
        require_gpu(record)
        self.pool.validate_access(record.gpu_slot, owner=owner)
        return begin_write(record)

    @state_locked
    def validate_write(self, handle: StateHandle, operation: StateOperation) -> None:
        kind = OperationKind.EXTERNAL_WRITE if self.external_storage else OperationKind.WRITE
        validate_operation(self.inspect(handle), operation, kind=kind)

    @state_locked
    def cancel_write(self, handle: StateHandle, operation: StateOperation) -> None:
        self.validate_write(handle, operation)
        cancel_operation(self.inspect(handle), operation)

    @state_locked
    def fail_write(self, handle: StateHandle, operation: StateOperation) -> None:
        if operation.kind == OperationKind.EXTERNAL_WRITE:
            fail_external_write(self.inspect(handle), operation)
            return
        transition = (
            fail_host_write
            if operation.kind == OperationKind.HOST_WRITE
            else fail_write
        )
        record = self.inspect(handle)
        transition(record, operation)
        if record.gpu_slot is not None and operation.kind == OperationKind.WRITE:
            self.pool.set_content_version(record.gpu_slot, None)

    @state_locked
    def mark_commit_applied(
        self, handle: StateHandle, *, operation: StateOperation | None = None
    ) -> None:
        self.mark_imported(handle, has_memory=True, operation=operation)

    @state_locked
    def mark_imported(
        self,
        handle: StateHandle,
        *,
        has_memory: bool,
        operation: StateOperation | None = None,
    ) -> None:
        if type(has_memory) is not bool:
            raise ValueError("has_memory must be a boolean")
        # Compatibility acknowledgements may certify an already completed
        # administrative write. An in-flight write always needs its own token.
        if operation is None:
            self.materialize_destination(handle)
            operation = self.begin_import(handle)
        record = self.inspect(handle)
        if operation.kind == OperationKind.EXTERNAL_WRITE:
            validate_operation(record, operation, kind=OperationKind.EXTERNAL_WRITE)
            # Confirm backend metadata before advertising the new version.
            try:
                self.pool.set_content_version(record.external_slot, record.content_version + 1)
            except BaseException:
                fail_external_write(record, operation)
                raise
            complete_external_write(record, operation, has_memory=has_memory)
            return
        transition = (
            complete_host_write
            if operation.kind == OperationKind.HOST_WRITE
            else complete_write
        )
        transition(record, operation, has_memory=has_memory)
        if operation.kind == OperationKind.WRITE:
            self.pool.set_content_version(record.gpu_slot, record.content_version)

    @state_locked
    def reset(self, handle: StateHandle) -> None:
        record = self.resolve(handle)
        pool = self.pool if self.host_pool is None else self.host_pool
        if self.external_storage:
            self.materialize_destination(handle)
            lease = record.external_slot
        else:
            lease = record.physical if self.host_pool is None else record.host_slot
        operation = self.begin_import(handle)
        try:
            pool.zero_slot(lease)
        except BaseException as error:
            self.fail_write(handle, operation)
            raise_storage_error("State reset failed", error)
        self.mark_imported(handle, has_memory=False, operation=operation)
