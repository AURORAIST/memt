"""Pool selection, allocation and complete logical-state cloning."""

from memt_stack.inference.protocol import CapacityError, SessionError
from memt_stack.inference.runtime.state.copy import copy_device_to_host, copy_host_to_host
from memt_stack.inference.runtime.state.errors import raise_storage_error
from memt_stack.inference.runtime.state.types import StateHandle, StateRecord


class StateStorage:
    def __init__(self, registry):
        self.registry = registry

    def create_empty(self, *, materialize=True, tenant_id=None):
        registry = self.registry
        handle = StateHandle(registry._next_state_id)
        registry._next_state_id += 1
        record = StateRecord(handle, content_origin=(handle.state_id, 0), tenant_id=tenant_id)
        registry.records[handle] = record
        try:
            if materialize:
                self.materialize(handle)
        except BaseException as error:
            try:
                registry.reclaimer.retire(handle)
            except BaseException as cleanup:
                error.add_note(f"State cleanup remains owned: {cleanup}")
            raise
        return handle

    def materialize(self, handle):
        registry = self.registry
        record = registry.inspect(handle)
        if (
            record.gpu_slot is not None
            or record.host_slot is not None
            or record.external_slot is not None
        ):
            return
        registry.resolve(handle)
        if record.destination and registry.external_storage:
            registry.materialize_destination(handle)
            return
        pool = registry.host_pool if registry.host_pool is not None else registry.pool
        try:
            physical = (pool.take_slot(tenant_id=record.tenant_id)
                        if registry.external_storage and record.tenant_id is not None
                        else pool.take_slot())
        except CapacityError as error:
            raise CapacityError(
                f"Materialized state budget exhausted: all {pool.capacity} slots "
                "are in use; raise gpu_state_slots/host_state_capacity or lower "
                "max_sessions_per_rank"
            ) from error
        if registry.external_storage:
            record.external_slot = physical
            try:
                registry.pool.set_content_version(physical, record.content_version)
            except BaseException:
                record.poisoned = True
                raise
            record.external_version = record.content_version
        elif registry.host_pool is None:
            record.gpu_slot, record.gpu_version = physical, record.content_version
            registry.pool.set_content_version(physical, record.content_version)
        else:
            record.host_slot, record.host_version = physical, record.content_version

    def create_destination(self, content_version, *, tenant_id=None):
        """Allocate a candidate that owns only a future write destination.

        The first commit initializes it from Published without a bundle copy.
        Subsequent commits accumulate against its confirmed contents.
        """
        if type(content_version) is not int or content_version < 0:
            raise ValueError("Destination base version must be a non-negative int")
        handle = self.create_empty(materialize=False, tenant_id=tenant_id)
        record = self.registry.records[handle]
        record.content_version = content_version
        record.destination = True
        return handle

    def clone(self, source):
        registry = self.registry
        original = registry.resolve(source)
        if original.destination and registry.external_storage:
            raise SessionError("Cannot clone unconfirmed external destination")
        if (
            original.gpu_slot is None
            and original.host_slot is None
            and original.external_slot is None
        ):
            handle = registry.create_empty(materialize=False, tenant_id=original.tenant_id)
            registry.records[handle].content_version = original.content_version
            registry.records[handle].content_origin = original.content_origin or (
                original.handle.state_id,
                original.content_version,
            )
            return handle
        handle = registry.create_empty(tenant_id=original.tenant_id)
        try:
            destination = registry.resolve(handle)
            if registry.external_storage:
                registry.pool.copy_slot(
                    original.external_slot, destination.external_slot
                )
                try:
                    registry.pool.set_content_version(
                        destination.external_slot, original.content_version
                    )
                except BaseException:
                    destination.poisoned = True
                    raise
                destination.external_version = original.content_version
            elif registry.host_pool is None:
                registry.pool.copy_slot(original.physical, destination.physical)
                destination.gpu_version = original.content_version
                registry.pool.set_content_version(
                    destination.gpu_slot, original.content_version
                )
            elif original.host_version == original.content_version:
                copy_host_to_host(
                    registry.host_pool,
                    original.host_slot,
                    registry.host_pool,
                    destination.host_slot,
                )
                destination.host_version = original.content_version
            else:
                copy_device_to_host(
                    registry.pool,
                    original.physical,
                    registry.host_pool,
                    destination.host_slot,
                )
                destination.host_version = original.content_version
            destination.content_version = original.content_version
            destination.has_memory = original.has_memory
            destination.content_origin = original.content_origin or (
                original.handle.state_id,
                original.content_version,
            )
        except BaseException as error:
            try:
                registry.reclaimer.retire(handle)
            except BaseException as cleanup:
                error.add_note(f"State clone cleanup remains owned: {cleanup}")
            raise_storage_error("State clone failed", error)
        return handle
