"""Adapt logical state handles to the unchanged memory snapshot format."""

import os

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime import snapshots as snapshot_backend
from memt_stack.inference.runtime.state.errors import raise_storage_error
from memt_stack.inference.runtime.state.safetensors import tensor_fingerprint


def _backend(options):
    options = dict(options)
    backend = options.pop("backend", None)
    if backend is None:
        backend = os.environ.get("MEMT_STATE_BACKEND") or None
    return backend, options


def import_state(registry, handle, snapshot_id, **options):
    with registry._state_lock:
        return _import_state(registry, handle, snapshot_id, **options)


def _import_state(registry, handle, snapshot_id, **options):
    if registry.external_storage:
        raise SessionError("External live-state snapshot import is not supported in R1e")
    backend, options = _backend(options)
    pool, lease = registry.prepare_import(handle)
    operation = None
    owner = object()
    owned = False

    def before_write():
        nonlocal operation, owned
        operation = registry.begin_import(handle)
        pool.acquire_transfer(lease, owner)
        owned = True

    try:
        try:
            result = snapshot_backend.load_snapshot(
                pool,
                lease.slot_id,
                snapshot_id,
                backend=backend,
                before_write=before_write,
                owner=owner,
                **options,
            )
        finally:
            if owned:
                device = next(iter(pool.storage.values())).device
                if device.type == "cuda":
                    torch.cuda.current_stream(device).synchronize()
                pool.release_transfer(lease, owner)
    except BaseException as error:
        if operation is not None:
            registry.fail_write(handle, operation)
            raise_storage_error("State import failed", error)
        raise
    registry.mark_imported(handle, has_memory=result["has_memory"], operation=operation)
    return result


def export_state(registry, handle, snapshot_id, **options):
    with registry._state_lock:
        return _export_state(registry, handle, snapshot_id, **options)


def _export_state(registry, handle, snapshot_id, **options):
    if registry.external_storage:
        raise SessionError("External live-state snapshot export is not supported in R1e")
    backend, options = _backend(options)
    record = registry.resolve(handle)
    if record.destination:
        raise SessionError("A candidate without written content cannot be exported")
    if not record.has_memory and record.gpu_slot is None and record.host_slot is None:
        pool = registry.host_pool if registry.host_pool is not None else registry.pool
        result = snapshot_backend.save_snapshot(
            pool, 0, snapshot_id, has_memory=False, backend=backend, **options
        )
        return {**result, "version": record.content_version}
    if registry.host_pool is not None and record.host_version == record.content_version:
        pool, lease = registry.host_pool, record.host_slot
    else:
        pool, lease = registry.pool, record.physical
    pool.validate_access(lease)
    result = snapshot_backend.save_snapshot(
        pool,
        lease.slot_id,
        snapshot_id,
        has_memory=record.has_memory,
        backend=backend,
        **options,
    )
    return {**result, "version": record.content_version}


def fingerprint_state(registry, handle):
    """Return the payload size and hash on ranks that do not write the file."""
    record = registry.resolve(handle)
    if not record.has_memory:
        return tensor_fingerprint({})
    if registry.host_pool is not None and record.host_version == record.content_version:
        pool, lease = registry.host_pool, record.host_slot
    else:
        pool, lease = registry.pool, record.physical
    pool.validate_access(lease)
    return tensor_fingerprint(
        {
            f"memory.{layer}": pool.read_layer(lease.slot_id, layer)
            for layer in pool.storage
        }
    )
