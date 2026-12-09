"""Shared synchronous/asynchronous copy validation; never changes any payload."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CopyBuffer:
    layer: int
    source: torch.Tensor
    destination: torch.Tensor
    source_owner: object
    destination_owner: object


def _adjacent(first, second):
    return (
        first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
        and first.data_ptr() + first.numel() * first.element_size() == second.data_ptr()
    )


def _page_extents(pairs):
    """Merge heads only when both physical spans are contiguous and unpadded."""
    read_start = write_start = read_last = write_last = None
    size = 0
    for read, write in pairs:
        if read_last is not None and not (
            _adjacent(read_last, read) and _adjacent(write_last, write)
        ):
            yield (
                read_start.as_strided((size,), (1,)),
                write_start.as_strided((size,), (1,)),
            )
            read_start = write_start = None
            size = 0
        if read_start is None:
            read_start, write_start = read, write
        read_last, write_last = read, write
        size += read.numel()
    if read_start is not None:
        yield (
            read_start.as_strided((size,), (1,)),
            write_start.as_strided((size,), (1,)),
        )


def _validate_storage(pool, device_type):
    shapes = pool.geometry.layer_shapes
    if pool.storage.keys() != shapes.keys():
        raise ValueError("State copy requires the complete local layer set")
    devices = set()
    for layer, shape in shapes.items():
        tensor = pool.storage[layer]
        if getattr(pool, "state_layout", None) == "paged":
            if tensor.device.type != device_type or tensor.shape != (
                pool.capacity,
                *shape,
            ):
                raise ValueError("Paged pool geometry or device does not match")
            devices.add(tensor.device)
            continue
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.float32
            or tensor.device.type != device_type
            or tensor.layout != torch.strided
            or not tensor.is_contiguous()
            or tensor.shape != (pool.capacity, *shape)
        ):
            raise ValueError(
                "State copy requires exact FP32 pool shape, layout and device"
            )
        if device_type == "cpu" and tensor.is_pinned():
            # Inactive states belong in pageable DRAM; only staging is pinned.
            raise ValueError("Host state pools must use pageable backing")
        devices.add(tensor.device)
    if len(devices) != 1:
        raise ValueError("All local state layers must reside on the same device")


def validate_copy(
    source, source_lease, destination, destination_lease, *, devices, owner=None
):
    source.validate_access(source_lease, owner=owner)
    destination.validate_access(destination_lease, owner=owner)
    if source.geometry != destination.geometry:
        raise ValueError("State copy layer shapes do not match")
    _validate_storage(source, devices[0])
    _validate_storage(destination, devices[1])
    buffers = []
    paged = any(
        getattr(pool, "state_layout", None) == "paged" for pool in (source, destination)
    )
    for layer in source.geometry.layer_shapes:
        if paged:

            def views(pool, lease):
                if getattr(pool, "state_layout", None) == "paged":
                    return pool.page_views(layer, lease.slot_id)
                return tuple(pool.storage[layer][lease.slot_id][0].unbind(0))

            pairs = zip(
                views(source, source_lease),
                views(destination, destination_lease),
                strict=True,
            )
            pairs = _page_extents(pairs)
        else:
            pairs = (
                (
                    source.storage[layer][source_lease.slot_id],
                    destination.storage[layer][destination_lease.slot_id],
                ),
            )
        for read, write in pairs:
            buffers.append(
                CopyBuffer(
                    layer,
                    read,
                    write,
                    source.storage[layer],
                    destination.storage[layer],
                )
            )
    return tuple(buffers)
