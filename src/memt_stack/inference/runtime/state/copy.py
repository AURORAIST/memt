"""Synchronous FP32 bundle copies, without logical publication or ownership changes.

Callers must retain both leases exclusively and establish any prior GPU stream
dependencies. Copies use the current CUDA stream and block until complete.
On execution failure, destination contents are unconfirmed; leases stay allocated.
Asynchronous transfer ownership and events belong to R3, not this module.
"""

import torch

from memt_stack.inference.runtime.state.copy_validation import validate_copy
from memt_stack.inference.runtime.state.device import StatePool
from memt_stack.inference.runtime.state.host import HostStatePool
from memt_stack.inference.runtime.state.staging import copy_through_staging
from memt_stack.inference.runtime.state.types import PhysicalHostSlotLease, PhysicalSlotLease


@torch.no_grad()
def _copy(
    source,
    source_lease,
    destination,
    destination_lease,
    *,
    devices,
    staging=None,
    to_host=False,
):
    buffers = validate_copy(
        source, source_lease, destination, destination_lease, devices=devices
    )
    owner = object()
    source.acquire_transfer(source_lease, owner)
    try:
        destination.acquire_transfer(destination_lease, owner)
    except BaseException:
        source.release_transfer(source_lease, owner)
        raise
    try:
        for buffer in buffers:
            source_view, destination_view = buffer.source, buffer.destination
            if staging is None:
                destination_view.copy_(source_view, non_blocking=False)
            elif to_host:
                copy_through_staging(
                    destination_view, source_view, staging, to_host=True
                )
            else:
                copy_through_staging(
                    source_view, destination_view, staging, to_host=False
                )
    except BaseException as error:
        error.add_note("State copy failed; destination contents are unconfirmed")
        raise
    finally:
        for pool in (source, destination):
            device = next(iter(pool.storage.values())).device
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
        destination.release_transfer(destination_lease, owner)
        source.release_transfer(source_lease, owner)


def copy_host_to_host(
    source: HostStatePool,
    source_lease: PhysicalHostSlotLease,
    destination: HostStatePool,
    destination_lease: PhysicalHostSlotLease,
) -> None:
    _copy(source, source_lease, destination, destination_lease, devices=("cpu", "cpu"))


def copy_device_to_host(
    source: StatePool,
    source_lease: PhysicalSlotLease,
    destination: HostStatePool,
    destination_lease: PhysicalHostSlotLease,
) -> None:
    _copy(
        source,
        source_lease,
        destination,
        destination_lease,
        devices=("cuda", "cpu"),
        staging=destination.staging,
        to_host=True,
    )


def copy_host_to_device(
    source: HostStatePool,
    source_lease: PhysicalHostSlotLease,
    destination: StatePool,
    destination_lease: PhysicalSlotLease,
) -> None:
    _copy(
        source,
        source_lease,
        destination,
        destination_lease,
        devices=("cpu", "cuda"),
        staging=source.staging,
        to_host=False,
    )
