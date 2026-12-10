# KV 换出、恢复与丢弃：只有已提交前缀保证属于该会话。

"""Session KV swap-out, restore and discard."""

import torch

from memt_stack.inference.runtime.config import kv_retain_max_tokens
from memt_stack.inference.runtime.session.session_kv.cache import (
    _cache_or_none,
    _committed_length,
    _layers,
    _supported,
    capture,
)
from memt_stack.inference.runtime.session.session_kv.files import _read, _write
from memt_stack.inference.runtime.session.session_kv.state import (
    _remember_dropped,
    forget_dropped,
    kv_path,
)


def swap_out(scheduler, session, *, directory, identity, rank):
    """Store this session's KV for a later restore, or drop a stale copy.

    The device-to-host capture runs on the caller (scheduler) thread, which owns
    the session's rows and the forward stream, and the file is written before
    returning so a create that follows cannot observe a half-written copy.
    """
    path = kv_path(directory, session, rank)
    if path is None:
        return None
    cache = _cache_or_none(scheduler)
    committed = _committed_length(cache, session)
    limit = kv_retain_max_tokens()
    if limit > 0 and committed > limit:
        # Above the cap the copy is not worth its host cost, so the session is
        # persisted as memory only. Drop the previous file so it cannot pair an
        # old KV prefix with the new memory snapshot.
        _remember_dropped(session, directory, rank)
        path.unlink(missing_ok=True)
        return None
    captured = capture(cache, session) if cache is not None else None
    # Any non-cap eviction supersedes an older cap skip.
    forget_dropped(session, directory, rank)
    if captured is None:
        # Evicting without a copy must also drop the previous one: the memory
        # snapshot is about to be replaced, so a surviving KV copy would pair
        # with the wrong memory on a restore. A session that did have rows but
        # could not be captured (unsupported pool, allocation failure) is marked
        # like a policy skip, so its restore degrades to memory.
        if committed > 0:
            _remember_dropped(session, directory, rank)
        path.unlink(missing_ok=True)
        return None
    length, layers = captured
    _write(path, length, layers, identity=identity)
    return path


def _install_slot(cache, session, req_pool_idx, length):
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    from sglang.srt.session.streaming_session import SessionSlot, _VirtualNode

    cache.slots[session] = SessionSlot(
        req_pool_idx=req_pool_idx,
        kv_committed_len=length,
        kv=ReqKvInfo(kv_allocated_len=length, swa_evicted_seqlen=0),
        # ``_VirtualNode`` makes inc/dec_lock_ref no-ops, so a slot that never
        # entered the radix tree leaves no lock behind and ``release_session``
        # frees exactly the rows allocated here.
        last_node=_VirtualNode(),
        cache_protected_len=0,
    )


def _rows(kvcache, length, layers):
    """Validate one stored copy against this deployment's KV geometry."""
    for layer in _layers(kvcache):
        key, value = kvcache.get_kv_buffer(layer)
        for name, buffer in (("k", key), ("v", value)):
            tensor = layers.get(f"{name}.{layer}")
            if tensor is None or tensor.dtype != buffer.dtype:
                return False
            if tuple(tensor.shape) != (length, *buffer.shape[1:]):
                return False
    return True


def restore(scheduler, session, *, directory, identity, rank):
    """Rebuild ``session``'s KV slot from storage; ``True`` when it ran.

    A refused restore is not an error: the session simply starts with an empty
    KV, exactly like a session that was never evicted and never ran.
    """
    path = kv_path(directory, session, rank)
    if path is None:
        return False
    cache = _cache_or_none(scheduler)
    if cache is None:
        return False
    # A live slot is always newer than the stored copy; never overwrite it.
    if session in cache.slots:
        return False
    kvcache = cache.token_to_kv_pool_allocator.get_kvcache()
    if not _supported(cache, kvcache):
        return False
    if not path.is_file():
        return False
    try:
        length, layers = _read(path, identity=identity)
    except (OSError, ValueError):
        return False
    if length <= 0 or length > cache.req_to_token_pool.max_context_len:
        return False
    if not _rows(kvcache, length, layers):
        return False

    allocator = cache.token_to_kv_pool_allocator
    indices = allocator.alloc(length)
    if indices is None:
        return False
    pool = cache.req_to_token_pool
    if not pool.free_slots:
        allocator.free(indices)
        return False
    req_pool_idx = pool.free_slots.pop(0)
    try:
        pool.req_generation[req_pool_idx] += 1
        pool.req_to_token[req_pool_idx, :length] = indices
        layer_ids = list(_layers(kvcache))
        # One host-to-device copy for the whole session, then a device-side
        # scatter per layer. Copying each layer with ``.to(device)`` blocks the
        # stream once per tensor, which dominates a restore at long contexts.
        host = torch.stack(
            [layers[f"k.{layer}"] for layer in layer_ids]
            + [layers[f"v.{layer}"] for layer in layer_ids]
        )
        device = kvcache.get_kv_buffer(layer_ids[0])[0].device
        device_rows = host.to(device=device)
        for position, layer in enumerate(layer_ids):
            key_buffer, value_buffer = kvcache.get_kv_buffer(layer)
            key_buffer[indices] = device_rows[position]
            value_buffer[indices] = device_rows[len(layer_ids) + position]
        _install_slot(cache, session, req_pool_idx, length)
    except BaseException:
        allocator.free(indices)
        pool.free_slots.append(req_pool_idx)
        raise
    return True


def discard(session, *, directory, rank):
    """Drop both tiers of a KV copy when the session id may be reused."""
    if not directory:
        return
    path = kv_path(directory, session, rank)
    if path is not None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
