# 从流式会话缓存抓取已提交 KV 行到主机内存。

"""Capture committed KV rows from the streaming session cache."""

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.session.kv import _cache

# Read and write both go through the pool's buffer accessors, which only hand
# back the live tensor for these dtypes. FP8 KV is stored as uint8 and read
# back dequantized into a temporary, so a writeback would be silently lost.
_SAVEABLE = (torch.float16, torch.bfloat16, torch.float32)


def _cache_or_none(scheduler):
    """The streaming session cache, or ``None`` when KV is not retained.

    Memory-only deployments (no ``--enable-streaming-session``) still evict, so
    a missing cache is a normal state rather than an error here.
    """
    try:
        return _cache(scheduler)
    except SessionError:
        return None


def _supported(cache, kvcache):
    """Whether this deployment's KV rows can round-trip through host memory."""
    # A paged allocator addresses whole pages; the session contract here is one
    # index per token. Hybrid GDN pools (Qwen3.5 dense/MoE) keep full-attention
    # and mamba storage separately and have no flat ``layer_num``, so this
    # tile-level copy cannot address them; those sessions restore memory only.
    return (
        cache.page_size == 1
        and kvcache is not None
        and kvcache.dtype in _SAVEABLE
        and getattr(kvcache, "layer_num", 0) > 0
    )


def _layers(kvcache):
    """Global ids of the layers this pool holds."""
    return range(kvcache.start_layer, kvcache.start_layer + kvcache.layer_num)


def _committed_length(cache, session):
    """Committed prefix length this session would capture, or ``0``."""
    if cache is None:
        return 0
    slot = cache.slots.get(session)
    if slot is None or not slot.is_holding_kv:
        return 0
    return min(slot.kv_committed_len, slot.kv.kv_allocated_len)


def _capture(cache, session, start):
    """Copy committed KV rows ``[start, length)`` to host memory."""
    if cache is None:
        return None
    slot = cache.slots.get(session)
    if slot is None or not slot.is_holding_kv:
        return None
    kvcache = cache.token_to_kv_pool_allocator.get_kvcache()
    if not _supported(cache, kvcache):
        return None
    if getattr(slot.kv, "swa_evicted_seqlen", 0) > 0:
        return None
    # Only the committed prefix is guaranteed to hold this session's KV; the
    # allocated tail belongs to decode or speculation that never finished.
    length = min(slot.kv_committed_len, slot.kv.kv_allocated_len)
    if length <= 0 or start < 0 or start >= length:
        return None
    indices = cache.req_to_token_pool.req_to_token[slot.req_pool_idx, start:length].to(
        torch.int64
    )
    layer_ids = list(_layers(kvcache))
    first_key, _ = kvcache.get_kv_buffer(layer_ids[0])
    rows = length - start
    # Gather every layer into one device buffer and copy it to the host once.
    flat = torch.empty(
        (2 * len(layer_ids), rows, *first_key.shape[1:]),
        dtype=first_key.dtype,
        device=first_key.device,
    )
    for position, layer in enumerate(layer_ids):
        key, value = kvcache.get_kv_buffer(layer)
        flat[position].copy_(key[indices])
        flat[len(layer_ids) + position].copy_(value[indices])
    host = flat.detach().to(device="cpu", copy=True)
    layers = {
        **{f"k.{layer}": host[position] for position, layer in enumerate(layer_ids)},
        **{
            f"v.{layer}": host[len(layer_ids) + position]
            for position, layer in enumerate(layer_ids)
        },
    }
    return length, layers


def capture(cache, session):
    """Copy this session's committed KV rows to host memory, or ``None``."""
    return _capture(cache, session, 0)
