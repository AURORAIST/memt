"""Retryable physical cleanup, including states detached by logical publication."""

import logging

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.state.errors import raise_storage_error

logger = logging.getLogger(__name__)


class StateReclaimer:
    def __init__(self, registry):
        self.registry = registry
        self.retired = set()

    def release(self, handle):
        registry = self.registry
        record = registry.inspect(handle)
        if record.pending is not None:
            raise SessionError("Cannot release a state with an unfinished operation")
        locations = (
            (registry.pool, "gpu_slot", "gpu_version"),
            (registry.pool, "external_slot", "external_version"),
            (registry.host_pool, "host_slot", "host_version"),
        )
        # Validate all ownership before starting any destructive work.
        for pool, slot_name, _ in locations:
            slot = getattr(record, slot_name)
            if slot is not None:
                if pool is None:
                    raise SessionError("Host-backed state requires host pool cleanup")
                pool.validate_access(slot)
        record.poisoned = True
        for pool, slot_name, version_name in locations:
            slot = getattr(record, slot_name)
            if slot is not None:
                try:
                    pool.return_slot(slot)
                except BaseException as error:
                    raise_storage_error(
                        "State reclamation failed; remaining leases are retained", error
                    )
                setattr(record, slot_name, None)
                setattr(record, version_name, None)
        del registry.records[handle]
        self.retired.discard(handle)

    def _in_use(self, handle):
        record = self.registry.inspect(handle)
        return record.pending is not None or any(
            lease is not None and pool._slots.in_use(lease)
            for pool, lease in (
                (self.registry.pool, record.gpu_slot),
                (self.registry.pool, record.external_slot),
                (self.registry.host_pool, record.host_slot),
            )
        )

    def retire(self, handle):
        self.retired.add(handle)
        if not self._in_use(handle):
            self.registry.release(handle)

    def poll(self, *, raise_errors=False):
        errors = []
        for handle in tuple(self.retired):
            try:
                if self._in_use(handle):
                    continue
                self.registry.release(handle)
            except Exception as error:
                errors.append(error)
                logger.warning(
                    "State %s remains owned pending reclamation: %s", handle, error
                )
        if errors and raise_errors:
            raise errors[0]
