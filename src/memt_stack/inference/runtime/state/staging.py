"""Bounded pinned staging for pageable host copies; never owns state content."""

import torch


def validate_staging(staging):
    if staging is None:
        return
    if (
        not isinstance(staging, torch.Tensor)
        or staging.dtype != torch.float32
        or staging.device.type != "cpu"
        or staging.ndim != 1
        or not staging.is_contiguous()
        or not staging.is_pinned()
    ):
        raise ValueError("Host staging must be a pinned contiguous FP32 buffer")
    if staging.numel() < 1:
        raise ValueError("Host staging must hold at least one element")


def copy_through_staging(host_tensor, device_tensor, staging, *, to_host):
    """Copy one host/device tensor pair through a bounded pinned buffer.

    Both directions block until each chunk is complete, so a single shared
    staging buffer can never be reused while a DMA read from it is in flight.
    """
    host_flat, device_flat = host_tensor.reshape(-1), device_tensor.reshape(-1)
    if host_flat.numel() != device_flat.numel():
        raise ValueError("Staged copy requires matching element counts")
    step = staging.numel()
    for start in range(0, host_flat.numel(), step):
        stop = min(start + step, host_flat.numel())
        chunk = stop - start
        if to_host:
            staging[:chunk].copy_(device_flat[start:stop])
            host_flat[start:stop].copy_(staging[:chunk])
        else:
            staging[:chunk].copy_(host_flat[start:stop])
            device_flat[start:stop].copy_(staging[:chunk], non_blocking=False)
