"""Pure metadata fixtures shared by version and transition tests."""

from memt_stack.inference.runtime.state.types import (
    PhysicalHostSlotLease,
    PhysicalSlotLease,
    StateHandle,
    StateRecord,
)


def gpu_record(**options):
    values = dict(
        handle=StateHandle(1),
        gpu_slot=PhysicalSlotLease(2, 3),
        content_version=7,
        gpu_version=7,
        has_memory=True,
    )
    values.update(options)
    return StateRecord(**values)


def host_record(**options):
    values = dict(
        handle=StateHandle(1),
        host_slot=PhysicalHostSlotLease(4, 2),
        content_version=7,
        host_version=7,
        has_memory=True,
    )
    values.update(options)
    return StateRecord(**values)
