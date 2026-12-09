# 把流式会话的原生 KV 行换出到主机文件并在重新创建时恢复。

"""Swap a streaming session's native KV rows out to host storage and back.

A memory snapshot carries MemT's latent state only, so without this module an
eviction would drop the session's KV cache and the next turn would re-prefill
the whole conversation. The committed prefix is captured before ``close_kv``:
freeing a session returns its KV indices to the allocator, and the next
allocation can write into them immediately, so the device-to-host copy is the
last moment the rows still belong to this session.

Storage is one file per rank (``kv/rank-<r>/<session>.kv``). Ranks own different
KV shards, so they cannot share a file, and the name deliberately does not end
in ``.safetensors`` so snapshot listing never reports KV as memory.
"""

import os
import tempfile
from collections import OrderedDict
from pathlib import Path

import torch

from memt_stack.inference.protocol import SessionError
from memt_stack.inference.runtime.config import (
    MAX_SNAPSHOT_NAME_LENGTH,
    kv_retain_max_tokens,
)
from memt_stack.inference.runtime.session.kv import _cache

KV_FORMAT = "memt-session-kv-v1"
# Read and write both go through the pool's buffer accessors, which only hand
# back the live tensor for these dtypes. FP8 KV is stored as uint8 and read
# back dequantized into a temporary, so a writeback would be silently lost.
_SAVEABLE = (torch.float16, torch.bfloat16, torch.float32)
# Sessions whose latest eviction skipped KV by policy or retention cap. Only
# these restores must fall back to memory-only; a session that simply had no KV
# yet (evicted before its first turn) must keep its native session. The set is
# bounded because an id is only needed until its next restore attempt.
_DROPPED = OrderedDict()
_DROPPED_LIMIT = 1024


def _kv_root(directory, rank):
    return Path(directory).resolve() / "kv" / f"rank-{rank}"


def kv_path(directory, session, rank):
    """Absolute path of ``session``'s KV copy, or ``None`` when unusable."""
    if not directory or not isinstance(session, str):
        return None
    if not session or len(session) > MAX_SNAPSHOT_NAME_LENGTH:
        return None
    if any(
        character not in "._-" and not character.isalnum() for character in session
    ):
        return None
    return _kv_root(directory, rank) / f"{session}.kv"


def _marker_path(directory, session, rank):
    """Sidecar recording a policy/cap skip across a process restart."""
    return _kv_root(directory, rank) / f"{session}.dropped"


def _remember_dropped(session, directory=None, rank=None):
    _DROPPED[session] = None
    _DROPPED.move_to_end(session)
    while len(_DROPPED) > _DROPPED_LIMIT:
        _DROPPED.popitem(last=False)
    path = _marker_path(directory, session, rank) if directory else None
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(KV_FORMAT, encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        # Losing the marker only downgrades a restart to a cold KV attempt;
        # the in-process set still drives this run.
        pass


def dropped(session, directory=None, rank=None):
    """Whether the latest eviction of ``session`` skipped KV."""
    if session in _DROPPED:
        return True
    if directory:
        try:
            return _marker_path(directory, session, rank).is_file()
        except OSError:
            return False
    return False


def forget_dropped(session, directory=None, rank=None):
    """Forget a skip once it has been consumed or superseded."""
    _DROPPED.pop(session, None)
    if directory:
        try:
            _marker_path(directory, session, rank).unlink(missing_ok=True)
        except OSError:
            pass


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


def _write(path, length, layers, *, identity):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"format": KV_FORMAT, "identity": identity, "tokens": str(length)}
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".memt-kv-")
    os.close(descriptor)
    try:
        save_file(
            {name: tensor.contiguous() for name, tensor in layers.items()},
            temporary,
            metadata=metadata,
        )
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        # An eviction always owns the id it writes, so this copy replaces the
        # previous generation of the same session instead of colliding with it.
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _read(path, *, identity):
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            names = set(handle.keys())
            if (
                metadata.get("format") != KV_FORMAT
                or metadata.get("identity") != identity
            ):
                raise ValueError("Session KV identity mismatch")
            layers = {name: handle.get_tensor(name) for name in names}
        length = int(metadata.get("tokens", "0"))
    except SafetensorError as error:
        raise ValueError("Invalid session KV") from error
    return length, layers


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


__all__ = [
    "capture",
    "discard",
    "dropped",
    "forget_dropped",
    "kv_path",
    "restore",
    "swap_out",
]
